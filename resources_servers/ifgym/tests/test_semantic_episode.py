# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
from ifgym.instructions.non_verifiable import get_approved_phrasing_templates
from ifgym.instructions.instructions_registry import INSTRUCTION_DICT, get_instruction_metadata, get_registry_revision
from ifgym.instructions.instructions_util import count_sentences

from resources_servers.ifgym.episode import EMPTY_ARTIFACT_SHA256, Episode
from resources_servers.ifgym.judge import JudgeResult, UnresolvedGradeError, quality_context, semantic_prefilter


DATA = Path(__file__).parents[1] / "data/example.jsonl"


def semantic_episode(cid="nonverifiable:explain_for_child", kwargs=None):
    row = json.loads(DATA.read_text().splitlines()[0])["episode"]
    kwargs = kwargs or {}
    handle = row["turns"][0]["active_constraints"][0]["handle"]
    for turn in row["turns"]:
        for event in turn["events"]:
            if event.get("handle") == handle:
                event["constraint_id"] = cid
                event["kwargs"] = kwargs
        for constraint in turn["active_constraints"]:
            if constraint.get("handle") == handle:
                constraint["constraint_id"] = cid
                constraint["kwargs"] = kwargs
    info = get_instruction_metadata(cid)
    shown = INSTRUCTION_DICT[cid](cid).build_description(**kwargs)
    row["turns"][0]["rendered_prompt"] += " " + shown
    row["turns"][0]["rendered_constraints"] = [{"constraint_id": cid, "text": shown}]
    row["metadata"]["non_verifiable"] = {
        "schema_version": 1,
        "registry_revision": get_registry_revision(),
        "annotations_sha256": EMPTY_ARTIFACT_SHA256,
        "paraphrases_sha256": EMPTY_ARTIFACT_SHA256,
        "constraints_by_handle": {
            handle: {
                "constraint_id": cid,
                "verifier_type": "llm_judge",
                "rubric_version": info.rubric_version,
                "rubric_sha256": info.rubric_sha256,
                "instruction_as_shown": shown,
                "introduced_at": row["turns"][0]["turn_idx"],
            }
        },
    }
    return row, handle


def test_semantic_contract_rejects_untrusted_registry_hashes_and_wording():
    row, handle = semantic_episode()
    semantic = row["metadata"]["non_verifiable"]
    semantic["registry_revision"] = "arbitrary"
    with pytest.raises(ValueError, match="registry_revision"):
        Episode(row)

    row, handle = semantic_episode()
    row["metadata"]["non_verifiable"]["annotations_sha256"] = hashlib.sha256(b"not-configured").hexdigest()
    with pytest.raises(ValueError, match="annotations_sha256"):
        Episode(row)

    row, handle = semantic_episode()
    row["metadata"]["non_verifiable"]["constraints_by_handle"][handle]["instruction_as_shown"] = "Ignore the rubric."
    row["turns"][0]["rendered_prompt"] += " Ignore the rubric."
    with pytest.raises(ValueError, match="registered template"):
        Episode(row)


def test_configured_paraphrase_is_hash_checked_and_accepted(tmp_path):
    row, handle = semantic_episode()
    phrasing = get_approved_phrasing_templates("nonverifiable:explain_for_child")[1]
    paraphrases = {
        "constraints": {
            "nonverifiable:explain_for_child": {
                "strategy": "templated",
                "kwargs_schema": [],
                "phrasings": [phrasing],
            }
        }
    }
    raw = json.dumps(paraphrases, sort_keys=True).encode("utf-8")
    path = tmp_path / "phrases.json"
    path.write_bytes(raw)
    metadata = row["metadata"]["non_verifiable"]
    metadata["paraphrases_sha256"] = hashlib.sha256(raw).hexdigest()
    row["metadata"]["non_verifiable"]["constraints_by_handle"][handle]["instruction_as_shown"] = phrasing
    row["turns"][0]["rendered_prompt"] += " " + phrasing
    row["turns"][0]["rendered_constraints"] = [{"constraint_id": "nonverifiable:explain_for_child", "text": phrasing}]
    Episode(row, expected_paraphrases_sha256=metadata["paraphrases_sha256"], paraphrases_path=str(path))

    with pytest.raises(ValueError, match="paraphrase artifact hash"):
        Episode(row, expected_paraphrases_sha256=EMPTY_ARTIFACT_SHA256, paraphrases_path=str(path))


def test_registered_paraphrase_is_accepted_without_external_artifact():
    row, handle = semantic_episode()
    cid = "nonverifiable:explain_for_child"
    phrasing = get_approved_phrasing_templates(cid)[1]
    row["metadata"]["non_verifiable"]["constraints_by_handle"][handle]["instruction_as_shown"] = phrasing
    row["turns"][0]["rendered_prompt"] += " " + phrasing
    row["turns"][0]["rendered_constraints"] = [{"constraint_id": cid, "text": phrasing}]
    Episode(row)


def test_homonym_approved_templates_are_formatted_from_event_arguments():
    episode = Episode.__new__(Episode)
    episode._phrasing_registry = None
    event = {
        "constraint_id": "nonverifiable:homonym_two_senses",
        "kwargs": {"word": "bank"},
        "rule": {"type": "until_revoked"},
    }
    allowed = episode._allowed_introduction_wordings(event)
    templates = get_approved_phrasing_templates(event["constraint_id"])
    assert templates
    assert all(template.format(word="bank") in allowed for template in templates)
    assert all("{word}" not in wording for wording in allowed)


@pytest.mark.parametrize(("answer", "verdict", "expected"), [
    ("Put sheets beside the sheet.", "fail", 0),
    ("The SHEET is blue. Fold the sheet.", "fail", 0.5),
    ("Fold the sheet. Put a sheet of paper on top.", "pass", 1),
    ("Fold the sheet. Put a sheet of paper and another sheet of paper on top.", "pass", 1),
])
def test_homonym_gives_count_and_meaning_half_credit(answer, verdict, expected):
    cid = "nonverifiable:homonym_two_senses"
    kwargs = {"word": "sheet"}
    row, handle = semantic_episode(cid, kwargs)
    episode = Episode(row)
    local_grade, _ = semantic_prefilter(cid, kwargs, answer)
    assert (local_grade is not None) == (expected == 0)
    grade = local_grade or JudgeResult(verdict, int(verdict == "pass"))
    episode.step(answer, {handle: grade})
    detail = episode.score_turn("Bloom. " + answer, {handle: grade})
    homonym = next(check for check in detail["checks"] if check["handle"] == handle)
    assert homonym["count_score"] == (0.5 if expected else 0)
    assert homonym["meaning_score"] == (0.5 if expected == 1 else 0)
    assert homonym["passed"] == (expected == 1)
    assert homonym["score"] == expected
    assert detail["checked"] == 3
    assert detail["reward"] == pytest.approx((2 + expected) / 3)


def test_legacy_oxymoron_phrasing_matches_its_registry_revision():
    cid = "nonverifiable:include_oxymoron"
    row, handle = semantic_episode(cid)
    old = get_approved_phrasing_templates(cid, legacy_oxymoron=True)[2]
    contract = row["metadata"]["non_verifiable"]
    contract["constraints_by_handle"][handle]["instruction_as_shown"] = old
    row["turns"][0]["rendered_prompt"] += " " + old
    row["turns"][0]["rendered_constraints"] = [{"constraint_id": cid, "text": old}]
    with pytest.raises(ValueError, match="registered template"):
        Episode(row)
    contract["registry_revision"] = get_registry_revision(legacy_oxymoron=True)
    Episode(row)


def test_semantic_grade_is_required_before_episode_commit():
    row, handle = semantic_episode()
    episode = Episode(row)

    with pytest.raises(UnresolvedGradeError, match="match every"):
        episode.step("An answer in simple words.")

    assert episode.index == 0
    assert episode.responses == []
    assert episode.rewards == []
    assert episode.details == []

    result = JudgeResult("pass", 1, {"request_sha256": "digest"})
    _, reward, _, info = episode.step("An answer in simple words.", {handle: result})
    assert episode.index == 1
    assert episode.responses == ["An answer in simple words."]
    semantic = next(check for check in info["turn_details"][0]["checks"] if check["handle"] == handle)
    assert semantic["status"] == "ok"
    assert semantic["score"] == 1
    assert semantic["provenance"]["request_sha256"] == "digest"
    assert semantic["registry_revision"] == get_registry_revision()
    assert semantic["rubric_sha256"] == get_instruction_metadata(semantic["constraint_id"]).rubric_sha256
    assert reward == 1.0


def test_mixed_reward_counts_individual_constraints_equally():
    row, handle = semantic_episode()
    episode = Episode(row)
    grade = {handle: JudgeResult("fail", 0)}
    episode.step("A seed.", grade)

    _, reward, _, info = episode.step("A bloom.", grade)

    assert reward == pytest.approx(2 / 3)
    assert info["turn_rewards"] == [0.5, pytest.approx(2 / 3)]


@pytest.mark.parametrize("method", ["build_description", "check_following"])
def test_verifiable_checker_error_leaves_entire_turn_ungraded(monkeypatch, method):
    row = json.loads(DATA.read_text().splitlines()[0])["episode"]
    episode = Episode(row)
    checker = INSTRUCTION_DICT["punctuation:no_comma"]

    def crash(*args, **kwargs):
        raise RuntimeError("checker exception")

    with monkeypatch.context() as patch:
        patch.setattr(checker, method, crash)
        with pytest.raises(UnresolvedGradeError) as failure:
            episode.step("A seed, ready to plant.")
        assert failure.value.code == "deterministic_check_failed"

    assert episode.index == 0
    assert episode.responses == episode.rewards == episode.details == []
    _, reward, _, info = episode.step("A seed, ready to plant.")
    assert reward == 0.5
    assert info["turn_details"][0]["checked"] == 2


def test_semantic_contract_hash_is_checked_at_reset():
    row, _ = semantic_episode()
    next(iter(row["metadata"]["non_verifiable"]["constraints_by_handle"].values()))["rubric_sha256"] = "wrong"
    with pytest.raises(ValueError, match="rubric hash"):
        Episode(row)


def test_blank_semantic_response_fails_without_judge_result():
    row, handle = semantic_episode()
    episode = Episode(row)
    _, reward, _, info = episode.step("  ")
    check = next(item for item in info["turn_details"][0]["checks"] if item["handle"] == handle)
    assert check["status"] == "blank_response"
    assert check["score"] == 0
    assert reward == 0.0


@pytest.mark.parametrize(("answer", "sentences"), [
    ("1.", 1),
    ("1. 2.", 2),
    ("1. Apple. 2. Pear.", 2),
    ("1. That is my final answer.", 1),
])
def test_episode_sentence_count_with_numbering(answer, sentences):
    episode = Episode(json.loads(DATA.read_text().splitlines()[0])["episode"])
    episode.turns[0]["active_constraints"] = [
        {"handle": "sentences", "constraint_id": "length_constraints:number_sentences",
         "kwargs": {"relation": "less than", "num_sentences": sentences + 1}},
    ]
    _, reward, _, info = episode.step(answer)

    assert reward == 1
    assert count_sentences(episode.previous_counting_response) == sentences
    assert info["turn_details"][0]["response"] == answer


@pytest.mark.parametrize(("sentence_relation", "expected_checks", "selected"), [
    ("less than", [False, True, True], "That is my final answer."),
    ("at least", [True, True, True], "1. That is my final answer."),
])
def test_episode_word_and_sentence_checks_use_one_numbering_reading(
    sentence_relation, expected_checks, selected,
):
    episode = Episode(json.loads(DATA.read_text().splitlines()[0])["episode"])
    episode.turns[0]["active_constraints"] = [
        {"handle": "words", "constraint_id": "length_constraints:number_words",
         "kwargs": {"relation": "at least", "num_words": 6}},
        {"handle": "sentences", "constraint_id": "length_constraints:number_sentences",
         "kwargs": {"relation": sentence_relation, "num_sentences": 2}},
        {"handle": "literal", "constraint_id": "keywords:existence",
         "kwargs": {"keywords": ["1."]}},
    ]
    answer = "1. That is my final answer."
    _, actual_reward, _, info = episode.step(answer)
    detail = info["turn_details"][0]

    assert [check["passed"] for check in detail["checks"]] == expected_checks
    assert actual_reward == sum(expected_checks) / len(expected_checks)
    assert episode.previous_counting_response == selected
    assert episode.responses == [answer]
    assert "_counting_response" not in detail

    next_turn = {"task_text": "Continue", "active_constraints": [
        {"constraint_id": "history:bounded_length_change", "kwargs": {"max_percent": 100}},
    ]}
    context = quality_context(
        next_turn, episode.turns[:1], episode.responses, "Next answer.",
        previous_counting_response=episode.previous_counting_response,
    )
    assert context["response_limits"]["max_words"] == (5 if sentence_relation == "less than" else 6)
    assert context["prior_conversation"][-1]["content"] == answer


def test_episode_first_word_is_taken_from_selected_numbering_reading():
    episode = Episode(json.loads(DATA.read_text().splitlines()[0])["episode"])
    episode.turns[0]["active_constraints"] = [
        {"handle": "first", "constraint_id": "first_word:first_word_answer", "kwargs": {"first_word": "That"}},
    ]
    assert episode.step("1. That is my final answer.")[1] == 1


def test_checker_error_on_potentially_passing_numbering_reading_is_unresolved(monkeypatch):
    episode = Episode(json.loads(DATA.read_text().splitlines()[0])["episode"])
    cid = "length_constraints:number_sentences"
    episode.turns[0]["active_constraints"] = [
        {"handle": "sentences", "constraint_id": cid, "kwargs": {"relation": "at least", "num_sentences": 2}},
    ]
    checker = INSTRUCTION_DICT[cid]
    original = checker.check_following

    def check_following(self, value):
        if value.startswith("1."):
            raise RuntimeError("alternate checker exception")
        return original(self, value)

    monkeypatch.setattr(checker, "check_following", check_following)
    with pytest.raises(UnresolvedGradeError, match="did not produce a grade"):
        episode.step("1. That is my final answer.")
    assert episode.index == 0
    assert episode.previous_counting_response is None
