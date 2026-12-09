# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run IFGym episodes with deterministic and asynchronous judge results."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Mapping
from uuid import uuid4

from ifgym.data.conversation import ConversationInternalRepr, _rule_from_dict
from ifgym.instructions.deterministic_scoring import score_deterministic_turn
from ifgym.instructions.instructions_registry import (
    INSTRUCTION_DICT,
    get_instruction_metadata,
    get_registry_revision,
    history_instruction_kwargs,
)
from ifgym.instructions.non_verifiable import get_approved_phrasing_templates
from ifgym.templates.activation_rules import ThisTurnOnly, UntilRevoked
from ifgym.templates.phrasing import PhrasingsRegistry
from ifgym.templates.single_turn_rules import (
    _capitalize_first_word_if_safe,
    _lowercase_first_word_if_safe,
)
from resources_servers.ifgym.judge import JudgeResult, UnresolvedGradeError, homonym_score_components


EMPTY_ARTIFACT_SHA256 = sha256(b"").hexdigest()


def initial_user_text(params: dict) -> str:
    messages = params["input"]
    if isinstance(messages, str):
        return messages
    for item in reversed(messages):
        if item.get("role") == "user":
            content = item["content"]
            if isinstance(content, str):
                return content
            return "".join(part.get("text", "") for part in content if part.get("type") == "input_text")
    raise ValueError("initial input has no user message")


class Episode:
    def __init__(
        self,
        data: dict,
        *,
        expected_annotations_sha256: str = EMPTY_ARTIFACT_SHA256,
        expected_paraphrases_sha256: str = EMPTY_ARTIFACT_SHA256,
        paraphrases_path: str | None = None,
    ):
        if not isinstance(data, dict):
            raise ValueError("episode must be an IFGym conversation object")
        conversation = ConversationInternalRepr.from_dict(data)
        if not conversation.n_turns:
            raise ValueError("episode must have at least one turn")
        views = conversation.turn_views()
        for given, actual in zip(data["turns"], views):
            if (
                given.get("turn_idx") != actual["turn_idx"]
                or given.get("active_constraints") != actual["active_constraints"]
            ):
                raise ValueError(f"active constraints do not match events on turn {actual['turn_idx']}")
            if not isinstance(actual["rendered_prompt"], str) or not actual["rendered_prompt"].strip():
                raise ValueError("each turn requires a non-empty rendered_prompt")
            for constraint in actual["active_constraints"]:
                cid = constraint["constraint_id"]
                if cid not in INSTRUCTION_DICT:
                    raise ValueError(f"unknown constraint: {cid!r}")
                checker = INSTRUCTION_DICT[cid](cid)
                runtime_keys = history_instruction_kwargs(cid, None, []).keys()
                kwargs = constraint.get("kwargs") or {}
                required = set(checker.get_instruction_args_keys() or ()) - set(runtime_keys)
                missing = sorted(
                    key
                    for key in required
                    if key not in kwargs
                    or kwargs[key] is None
                    or isinstance(kwargs[key], (str, list, dict))
                    and not kwargs[key]
                )
                if missing:
                    raise ValueError(f"constraint {cid!r} needs explicit arguments: {missing}")
        self.instance_id = uuid4().hex
        self.sample_id = conversation.sample_id
        self.metadata = dict(conversation.metadata or {})
        self.expected_annotations_sha256 = expected_annotations_sha256
        self.expected_paraphrases_sha256 = expected_paraphrases_sha256
        self._phrasing_registry = None
        if paraphrases_path is not None:
            raw_phrasings = Path(paraphrases_path).read_bytes()
            actual_hash = sha256(raw_phrasings).hexdigest()
            if actual_hash != expected_paraphrases_sha256:
                raise ValueError("configured paraphrase artifact hash does not match its file")
            self._phrasing_registry = PhrasingsRegistry(paraphrases_path)
        elif expected_paraphrases_sha256 != EMPTY_ARTIFACT_SHA256:
            raise ValueError("non-empty paraphrase provenance requires a configured paraphrases_path")
        self._semantic_by_handle = self._validate_semantic_contract(data)
        self.turns = views
        self.responses: list[str] = []
        self._counting_responses: list[str] = []
        self.rewards: list[float] = []
        self.details: list[dict] = []
        self.index = 0

    def _allowed_introduction_wordings(self, event: dict, *, legacy_oxymoron: bool = False) -> dict[str, set[str]]:
        cid = event["constraint_id"]
        kwargs = dict(event.get("kwargs") or {})
        checker_kwargs = dict(kwargs)
        checker_kwargs.update(history_instruction_kwargs(cid, None, []))
        canonical = INSTRUCTION_DICT[cid](cid).build_description(**checker_kwargs)
        phrasing_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key not in {"prompt_to_repeat", "previous_response", "previous_responses"}
        }
        phrases = {canonical}
        for template in get_approved_phrasing_templates(cid, legacy_oxymoron=legacy_oxymoron):
            try:
                phrases.add(template.format(**phrasing_kwargs))
            except (KeyError, ValueError) as error:
                raise ValueError(f"approved phrasing template for {cid!r} has invalid event arguments") from error
        if self._phrasing_registry is not None:
            entry = self._phrasing_registry.get_entry(cid)
            if entry is not None and entry.strategy != "dynamic" and set(entry.kwargs_schema) == set(phrasing_kwargs):
                phrases.update(template.format(**phrasing_kwargs) for template in entry.phrasings)

        rule = _rule_from_dict(event["rule"])
        if isinstance(rule, (ThisTurnOnly, UntilRevoked)):
            return {phrase: {phrase} for phrase in phrases}
        prefix = rule.describe().strip()
        if not prefix:
            return {phrase: {phrase} for phrase in phrases}
        return {f"{prefix} {_lowercase_first_word_if_safe(phrase)}": {phrase} for phrase in phrases}

    def _validate_semantic_contract(self, episode_data: dict) -> dict[str, dict]:
        has_semantic = any(
            event.get("type") == "introduce"
            and event.get("constraint_id") in INSTRUCTION_DICT
            and get_instruction_metadata(event["constraint_id"]).verifier_type == "llm_judge"
            for turn in episode_data["turns"]
            for event in turn.get("events", [])
        )
        if not has_semantic:
            return {}
        contract = self.metadata.get("non_verifiable")
        if not isinstance(contract, dict) or contract.get("schema_version") != 1:
            raise ValueError("semantic episode requires non_verifiable metadata schema_version 1")
        revision = contract.get("registry_revision")
        legacy_oxymoron = revision == get_registry_revision(legacy_oxymoron=True)
        if not legacy_oxymoron and revision != get_registry_revision():
            raise ValueError("semantic metadata registry_revision does not match trusted runtime provenance")
        expected_provenance = {
            "annotations_sha256": self.expected_annotations_sha256,
            "paraphrases_sha256": self.expected_paraphrases_sha256,
        }
        for key, expected in expected_provenance.items():
            if contract.get(key) != expected:
                raise ValueError(f"semantic metadata {key} does not match trusted runtime provenance")
        rows = contract.get("constraints_by_handle")
        if not isinstance(rows, dict):
            raise ValueError("semantic episode requires constraints_by_handle metadata")
        semantic_introductions = {}
        for turn in episode_data["turns"]:
            for event in turn.get("events", []):
                if event.get("type") != "introduce":
                    continue
                cid = event.get("constraint_id")
                if cid not in INSTRUCTION_DICT or get_instruction_metadata(cid).verifier_type != "llm_judge":
                    continue
                handle = event.get("handle")
                row = rows.get(handle)
                meta = get_instruction_metadata(cid)
                if not isinstance(row, dict) or row.get("constraint_id") != cid:
                    raise ValueError(f"semantic metadata is missing or mismatched for handle {handle!r}")
                if row.get("verifier_type") != "llm_judge" or row.get("rubric_version") != meta.rubric_version:
                    raise ValueError(f"semantic rubric metadata is mismatched for handle {handle!r}")
                expected_hash = meta.rubric_sha256
                if row.get("rubric_sha256") != expected_hash:
                    raise ValueError(f"semantic rubric hash is mismatched for handle {handle!r}")
                shown = row.get("instruction_as_shown")
                allowed_wordings = self._allowed_introduction_wordings(event, legacy_oxymoron=legacy_oxymoron)
                base_phrases = allowed_wordings.get(shown) if isinstance(shown, str) else None
                prompt = turn.get("rendered_prompt", "")
                rendered_constraints = turn.get("rendered_constraints", [])
                if (
                    not isinstance(shown, str)
                    or not shown.strip()
                    or not base_phrases
                    or not any(
                        isinstance(rendered, dict)
                        and rendered.get("constraint_id") == cid
                        and rendered.get("text") in base_phrases
                        for rendered in rendered_constraints
                    )
                    or not any(visible in prompt for visible in {shown, _lowercase_first_word_if_safe(shown), _capitalize_first_word_if_safe(shown), _capitalize_first_word_if_safe(_lowercase_first_word_if_safe(shown))})
                ):
                    raise ValueError(
                        f"semantic introduction wording for handle {handle!r} does not match its rendered registered template"
                    )
                if row.get("introduced_at") != turn.get("turn_idx"):
                    raise ValueError(f"semantic introduction turn is mismatched for handle {handle!r}")
                semantic_introductions[handle] = row
        return semantic_introductions

    @property
    def has_semantic_constraints(self) -> bool:
        return bool(self._semantic_by_handle)

    def step(
        self,
        response: str,
        judge_results: Mapping[str, JudgeResult] | None = None,
    ) -> tuple[str | None, float, bool, dict]:
        return self.commit_turn(self.score_turn(response, judge_results))

    def score_turn(
        self, response: str, judge_results: Mapping[str, JudgeResult] | None = None,
    ) -> dict:
        if self.index >= len(self.turns):
            raise ValueError("episode has already terminated")
        turn = self.turns[self.index]
        constraints = turn["active_constraints"]
        results_by_handle = dict(judge_results or {})
        expected_handles = {
            constraint["handle"]
            for constraint in constraints
            if get_instruction_metadata(constraint["constraint_id"]).verifier_type == "llm_judge"
            and bool(response and response.strip())
        }
        if set(results_by_handle) != expected_handles:
            if expected_handles or results_by_handle:
                raise UnresolvedGradeError(
                    "missing_or_extra_grade",
                    "judge results must match every nonblank active semantic constraint handle",
                )

        deterministic_constraints = [
            constraint for constraint in constraints
            if get_instruction_metadata(constraint["constraint_id"]).verifier_type != "llm_judge"
        ]
        counting_response, deterministic_grades = score_deterministic_turn(
            response, deterministic_constraints,
            self.responses[-1] if self.responses else None, self.responses, self._counting_responses,
        )
        grades = iter(deterministic_grades)
        credit = 0
        results = []
        for constraint in constraints:
            cid = constraint["constraint_id"]
            verifier_type = get_instruction_metadata(cid).verifier_type
            if verifier_type == "llm_judge":
                kwargs = dict(constraint.get("kwargs") or {})
                kwargs.update(history_instruction_kwargs(
                    cid, self.responses[-1] if self.responses else None, self.responses,
                ))
                result = {**constraint, "effective_kwargs": kwargs}
                handle = constraint["handle"]
                if not response or not response.strip():
                    score = 0
                    provenance = {"status": "blank_response"}
                else:
                    grade = results_by_handle[handle]
                    score = grade.score
                    if score not in (0, 1) or grade.verdict != ("pass" if score else "fail"):
                        raise UnresolvedGradeError("invalid_grade", f"judge result for {handle!r} is invalid")
                    provenance = dict(grade.provenance)
                    provenance["status"] = "ok"
                if cid == "nonverifiable:homonym_two_senses":
                    components = homonym_score_components(kwargs, response, distinct_meanings=bool(score))
                    result.update(components)
                    score = sum(components.values())
                result.update(
                    verifier_type="llm_judge",
                    status=provenance["status"],
                    score=score,
                    passed=score == 1,
                    checked=True,
                    provenance=provenance,
                    rubric_version=self._semantic_by_handle[handle]["rubric_version"],
                    rubric_sha256=self._semantic_by_handle[handle]["rubric_sha256"],
                    registry_revision=self.metadata["non_verifiable"]["registry_revision"],
                    instruction_as_shown=self._semantic_by_handle[handle]["instruction_as_shown"],
                )
                credit += score
                results.append(result)
                continue

            grade = next(grades)
            if grade.error is not None:
                raise UnresolvedGradeError(
                    "deterministic_check_failed",
                    f"deterministic constraint {cid!r} did not produce a grade",
                ) from grade.error
            credit += grade.passed
            results.append({
                **constraint, "effective_kwargs": grade.kwargs, "checked": grade.checked, "passed": grade.passed,
            })

        checked = len(constraints)
        return {
            "turn_idx": turn["turn_idx"],
            "events": turn["events"],
            "prompt": turn["rendered_prompt"],
            "response": response,
            "_counting_response": counting_response,
            "active_constraints": constraints,
            "checks": results,
            "checked": checked,
            "passed": credit,
            "reward": credit / checked if checked else 0.0,
        }

    def commit_turn(self, details: dict) -> tuple[str | None, float, bool, dict]:
        committed_details = dict(details)
        counting_response = committed_details.pop("_counting_response")
        response, reward = details["response"], details["reward"]
        self.responses.append(response)
        self._counting_responses.append(counting_response)
        self.rewards.append(reward)
        self.details.append(committed_details)
        self.index += 1
        done = self.index == len(self.turns)
        info = {"sample_id": self.sample_id, "turn_rewards": list(self.rewards), "turn_details": list(self.details)}
        return (None if done else self.turns[self.index]["rendered_prompt"], reward, done, info)

    @property
    def previous_counting_response(self) -> str | None:
        return self._counting_responses[-1] if self._counting_responses else None
