# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strict asynchronous judge adapter for semantic IFGym constraints."""

from __future__ import annotations

import asyncio
import json
import random
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from typing import Any, Iterable, Literal, Mapping

from resources_servers.ifgym.judge_prompts import CONSTRAINT_SYSTEM_PROMPT, QUALITY_SYSTEM_PROMPT


JudgeVerdict = Literal["pass", "fail", "uncertain"]
JUDGE_MODEL_SERVER = "ifgym_judge_model"
JUDGE_PROVIDER_ERROR_HEADER = "x-ifgym-judge-provider-error"
MAX_JUDGE_CACHE_ENTRIES = 128
QUALITY_SCORES = {"acceptable": 1.0, "degraded": 0.5, "unacceptable": 0.0, "uncertain": None}


async def _raise_for_status(response: Any) -> None:
    try:
        from nemo_gym.client import raise_for_status
    except ImportError:
        from nemo_gym.server_utils import raise_for_status

    await raise_for_status(response)


async def _get_response_json(response: Any) -> Any:
    try:
        from nemo_gym.client import get_response_json
    except ImportError:
        from nemo_gym.server_utils import get_response_json

    return await get_response_json(response)


JUDGE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "constraint_verdict",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string"},
                "verdict": {"type": "string", "enum": ["pass", "fail", "uncertain"]},
            },
            "required": ["verdict"],
            "additionalProperties": False,
        },
    },
}


class UnresolvedGradeError(RuntimeError):
    """A grade that must not be converted into a numeric reward."""

    def __init__(self, code: str, message: str, *, reason: str | None = None):
        super().__init__(message)
        self.code = code
        self.reason = reason
        self.timings: dict[str, str] = {}


@dataclass(frozen=True)
class JudgeResult:
    verdict: Literal["pass", "fail"]
    score: int
    provenance: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.verdict not in {"pass", "fail"} or self.score != (1 if self.verdict == "pass" else 0):
            raise ValueError("judge score must match a binary verdict")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _parse_chat_object(response: Mapping[str, Any]) -> dict[str, Any]:
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], Mapping):
        raise UnresolvedGradeError("invalid_response", "judge must return exactly one choice")
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    if finish_reason != "stop":
        code = "truncated_or_filtered" if finish_reason in {"length", "content_filter"} else "invalid_finish_reason"
        raise UnresolvedGradeError(code, "judge output did not finish as one complete text choice")
    message = choice.get("message")
    if not isinstance(message, Mapping):
        raise UnresolvedGradeError("invalid_response", "judge choice has no message")
    if message.get("refusal"):
        raise UnresolvedGradeError("refusal", "judge refused to grade")
    if message.get("tool_calls") or message.get("function_call"):
        raise UnresolvedGradeError("tool_call", "judge returned a tool call instead of a verdict")
    content = message.get("content")
    if not isinstance(content, str):
        raise UnresolvedGradeError("invalid_response", "judge content must be a JSON string")
    content = content.strip()
    if content.startswith("```"):
        content = content.partition("\n")[2].lstrip()
    try:
        start = 0 if content.startswith(("{", "[")) else content.index("{")
        parsed, _ = json.JSONDecoder(object_pairs_hook=_reject_duplicate_keys).raw_decode(content, start)
    except ValueError as error:
        raise UnresolvedGradeError("invalid_json", "judge output has no complete JSON object") from error
    if not isinstance(parsed, dict):
        raise UnresolvedGradeError("invalid_schema", "judge output must be a JSON object")
    return parsed


def parse_quality_response(response: Mapping[str, Any]) -> tuple[str, str | None]:
    parsed = _parse_chat_object(response)
    label = parsed.get("quality")
    if parsed.keys() - {"quality", "reason"} or not isinstance(label, str) or label not in QUALITY_SCORES:
        raise UnresolvedGradeError("invalid_schema", "judge output must match the requested quality schema")
    reason = parsed.get("reason")
    return label, (reason.strip() or None) if isinstance(reason, str) else None


def parse_verdict_response(
    response: Mapping[str, Any], *, quality: bool = False
) -> JudgeResult | tuple[str, float]:
    """Validate one complete OpenAI chat completion and exact JSON verdict."""
    if quality:
        label, _ = parse_quality_response(response)
        score = QUALITY_SCORES[label]
        if score is None:
            raise UnresolvedGradeError("uncertain", "judge could not resolve quality")
        return label, score
    parsed = _parse_chat_object(response)
    if "verdict" not in parsed or parsed.keys() - {"verdict", "reason"}:
        raise UnresolvedGradeError("invalid_schema", "judge output must match the requested verdict schema")
    verdict = parsed["verdict"]
    if not isinstance(verdict, str) or verdict not in {"pass", "fail", "uncertain"}:
        raise UnresolvedGradeError("invalid_verdict", "judge verdict is not recognized")
    reason = parsed.get("reason")
    reason = (reason.strip() or None) if isinstance(reason, str) else None
    if verdict == "uncertain":
        raise UnresolvedGradeError("uncertain", "judge could not resolve this grade", reason=reason)
    return JudgeResult(
        verdict=verdict, score=1 if verdict == "pass" else 0, provenance={"reason": reason} if reason else {},
    )


_CANDIDATE_TAG = re.compile(r"<\s*(?:/\s*)?candidate_(?:answer|response)\s*>", re.IGNORECASE)
_TARGET_BOOKKEEPING = {"constraint_id", "handle", "rubric_version", "rubric_sha256", "registry_revision"}


def _tag_candidate(answer: str, tag: str) -> str:
    answer = _CANDIDATE_TAG.sub(lambda match: f"&lt;{match[0][1:-1]}&gt;", answer)
    return f"<{tag}>\n{answer}\n</{tag}>"


def chat_request(context: Mapping[str, Any]) -> dict[str, Any]:
    """Build the fixed production request from application-validated context."""
    if not isinstance(context, Mapping) or not context:
        raise UnresolvedGradeError("missing_context", "judge context is missing")
    target = context.get("target")
    if isinstance(target, Mapping):
        context = {**context, "target": {key: value for key, value in target.items() if key not in _TARGET_BOOKKEEPING}}
    evidence = context.get("evidence")
    if isinstance(evidence, Mapping) and "candidate_response" in evidence:
        answer = evidence["candidate_response"]
        if not isinstance(answer, str):
            raise UnresolvedGradeError("invalid_context", "constraint candidate response must be text")
        context = {**context, "evidence": {**evidence, "candidate_response": _tag_candidate(answer, "candidate_response")}}
    try:
        serialized = json.dumps(context, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise UnresolvedGradeError("invalid_context", "judge context is not valid JSON data") from error
    return {
        "messages": [
            {"role": "system", "content": CONSTRAINT_SYSTEM_PROMPT},
            {"role": "user", "content": serialized},
        ],
        "temperature": 0,
        "max_tokens": 128,
        "stream": False,
        "response_format": JUDGE_RESPONSE_FORMAT,
    }



def quality_chat_request(context: Mapping[str, Any]) -> dict[str, Any]:
    answer = context.get("candidate_answer")
    if not isinstance(answer, str):
        raise UnresolvedGradeError("invalid_context", "quality candidate answer must be text")
    evidence = {key: context[key] for key in ("task", "prior_conversation", "response_limits") if key in context}
    evidence["candidate_answer"] = _tag_candidate(answer, "candidate_answer")
    request = chat_request(evidence)
    request["messages"][0]["content"] = QUALITY_SYSTEM_PROMPT
    properties = {"reason": {"type": "string"}, "quality": {"type": "string", "enum": list(QUALITY_SCORES)}}
    request["response_format"] = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer_quality",
            "strict": True,
            "schema": {"type": "object", "properties": properties,
                       "required": ["quality"], "additionalProperties": False},
        },
    }
    return request


def homonym_count_met(parameters: Mapping[str, Any], answer: str | None) -> bool:
    word = parameters.get("word")
    if not isinstance(word, str) or not re.fullmatch(r"\w+", word) or not isinstance(answer, str):
        raise UnresolvedGradeError("invalid_context", "homonym check requires a word and candidate text")
    matches = re.finditer(rf"(?<!\w){re.escape(word)}(?!\w)", answer, flags=re.IGNORECASE)
    return next(matches, None) is not None and next(matches, None) is not None


def homonym_score_components(
    parameters: Mapping[str, Any], answer: str, distinct_meanings: bool,
) -> dict[str, float]:
    count_met = homonym_count_met(parameters, answer)
    return {
        "count_score": 0.5 * count_met,
        "meaning_score": 0.5 * (count_met and distinct_meanings),
    }


def semantic_prefilter(
    constraint_id: str, parameters: Mapping[str, Any], answer: str | None
) -> tuple[JudgeResult | None, dict[str, Any]]:
    """Return a local rejection or parsed evidence for the semantic judge."""
    if constraint_id != "nonverifiable:homonym_two_senses":
        if not isinstance(answer, str):
            return None, {}
        from ifgym.instructions.emoji_constraints import assess_emoji_structure

        try:
            reason, observations = assess_emoji_structure(constraint_id, parameters, answer)
        except ValueError as error:
            raise UnresolvedGradeError("invalid_context", str(error)) from error
        if reason is None:
            return None, observations
        return JudgeResult(
            verdict="fail", score=0,
            provenance={"method": "emoji_structure_prefilter", "reason": reason},
        ), {}
    if homonym_count_met(parameters, answer):
        return None, {}
    return JudgeResult(
        verdict="fail",
        score=0,
        provenance={
            "method": "whole_word_prefilter",
            "reason": f"The exact word {parameters['word']!r} occurs fewer than twice.",
        },
    ), {}


def effective_quality_task(task: str, constraints: Iterable[Mapping[str, Any]]) -> str:
    """Use the requested copy operation when it replaces answering the task text."""
    for constraint in constraints:
        cid = constraint["constraint_id"]
        if cid not in {"copy:copy", "copy:copying_simple", "copy:copying_multiple", "new:copy_span_idx"}:
            continue
        args = constraint.get("kwargs") or {}
        source = args.get("prompt_to_repeat")
        if not isinstance(source, str) or not source.strip():
            raise UnresolvedGradeError("invalid_context", "copy task is missing its source text")
        if cid == "copy:copying_multiple":
            count = args.get("N")
            if type(count) is not int or count < 1:
                raise UnresolvedGradeError("invalid_context", "copy task is missing its repetition count")
            instruction = f"Copy the supplied text verbatim {count} times. Separate copies with six asterisks (******)."
        elif cid == "new:copy_span_idx":
            start, end = args.get("n_start"), args.get("n_end")
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(source):
                raise UnresolvedGradeError("invalid_context", "copy task is missing valid character indices")
            instruction = f"Copy characters {start} through {end - 1} of the supplied text verbatim, counting from zero."
        else:
            instruction = "Copy the supplied text verbatim."
        return f"{instruction} Use the decoded contents of this JSON string as source text.\n{json.dumps(source, ensure_ascii=False)}"
    return task


def quality_context(
    turn: dict, previous_turns: list[dict], previous_answers: list[str], answer: str,
    *, previous_counting_response: str | None = None,
) -> dict:
    from ifgym.instructions.instructions_util import numbering_interpretations
    from ifgym.instructions.instructions_registry import INSTRUCTION_DICT, history_instruction_kwargs
    from ifgym.instructions.response_limits import (
        resolve_response_limits,
        usable_response_limits,
    )

    previous_answer = previous_answers[-1] if previous_answers else None
    if previous_counting_response is None and previous_answer is not None:
        previous_counting_response = numbering_interpretations(previous_answer)[0]
    constraints = turn["active_constraints"]
    limits = usable_response_limits(
        resolve_response_limits(constraints, previous_counting_response, previous_bullet_answer=previous_answer),
        constraints,
    )
    descriptions = []
    for constraint in constraints:
        cid = constraint["constraint_id"]
        kwargs = dict(constraint.get("kwargs") or {})
        kwargs.update(history_instruction_kwargs(cid, previous_answer, previous_answers))
        descriptions.append(INSTRUCTION_DICT[cid](cid).build_description(**kwargs))
    response_limits = {**limits, "descriptions": descriptions} if descriptions else limits
    history = []
    for previous, response in zip(previous_turns, previous_answers):
        history.extend([{"role": "user", "content": previous.get("task_text") or ""},
                        {"role": "assistant", "content": response}])
    task = turn.get("task_text") or next((t["task_text"] for t in reversed(previous_turns) if t.get("task_text")), "")
    return {"task": effective_quality_task(task, constraints),
            "prior_conversation": history, "response_limits": response_limits,
            "candidate_answer": answer}


def _retry_delay(base_delay: float, retry_after: Any = None) -> float:
    if retry_after is not None:
        try:
            requested = float(retry_after)
        except (TypeError, ValueError):
            try:
                retry_at = parsedate_to_datetime(str(retry_after))
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                requested = (retry_at - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                requested = -1
        if requested >= 0:
            return requested
    return base_delay + random.uniform(0.0, min(0.25 * base_delay, 1.0))


class JudgeAdapter:
    """Call the NeMo Gym model server with bounded retries and successful-grade caching."""

    def __init__(
        self,
        server_client: Any,
        *,
        model_server_name: str = JUDGE_MODEL_SERVER,
        max_concurrency: int = 2,
        timeout_seconds: float = 30.0,
        queue_timeout_seconds: float = 900.0,
        cache_entries: int = 0,
        model_identity: str | None = None,
        max_attempts: int = 2,
        max_tokens: int = 128,
    ) -> None:
        if (
            max_concurrency < 1
            or max_tokens < 1
            or timeout_seconds <= 0
            or queue_timeout_seconds <= 0
            or not 1 <= max_attempts <= 4
            or not 0 <= cache_entries <= MAX_JUDGE_CACHE_ENTRIES
        ):
            raise ValueError("judge concurrency, timeout, and cache size are invalid")
        if cache_entries and not model_identity:
            raise ValueError("judge result caching requires an immutable model identity")
        self.server_client = server_client
        self.model_server_name = model_server_name
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.timeout_seconds = timeout_seconds
        self.queue_timeout_seconds = queue_timeout_seconds
        self.max_attempts = max_attempts
        self.max_tokens = max_tokens
        self.cache_entries = cache_entries
        self.model_identity = model_identity
        self._cache: OrderedDict[str, JudgeResult] = OrderedDict()
        self._cache_lock = asyncio.Lock()

    @staticmethod
    def _with_cache_status(result: JudgeResult, cache_hit: bool) -> JudgeResult:
        return JudgeResult(
            verdict=result.verdict,
            score=result.score,
            provenance={**result.provenance, "cache_hit": str(cache_hit).lower()},
        )

    async def score_quality(self, context: Mapping[str, Any]) -> tuple[str, float, Mapping[str, str]]:
        return await self._score(context, quality=True)

    async def score(self, context: Mapping[str, Any]) -> JudgeResult:
        return await self._score(context)

    async def _score(self, context: Mapping[str, Any], *, quality: bool = False):
        try:
            request = quality_chat_request(context) if quality else chat_request(context)
            request["max_tokens"] = self.max_tokens
            request_hash = sha256(
                json.dumps(
                    {
                        "model_server": self.model_server_name,
                        "model_identity": self.model_identity,
                        "request": request,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            if self.cache_entries and not quality:
                async with self._cache_lock:
                    cached = self._cache.get(request_hash)
                    if cached is not None:
                        self._cache.move_to_end(request_hash)
                        return self._with_cache_status(cached, True)

            result = await self._request(request, request_hash, quality=quality)
            if quality:
                return result

            if self.cache_entries:
                async with self._cache_lock:
                    self._cache[request_hash] = result
                    self._cache.move_to_end(request_hash)
                    while len(self._cache) > self.cache_entries:
                        self._cache.popitem(last=False)
            return self._with_cache_status(result, False)
        except UnresolvedGradeError:
            raise
        except Exception as error:
            raise UnresolvedGradeError("transport_error", "judge request failed") from error

    async def _request(self, request: dict[str, Any], request_hash: str, *, quality: bool = False):
        loop = asyncio.get_running_loop()
        queue_seconds = request_seconds = 0.0
        last_error = None
        for attempt in range(1, self.max_attempts + 1):
            queued_at = loop.time()
            retry_after = None
            try:
                async with asyncio.timeout(self.queue_timeout_seconds):
                    await self.semaphore.acquire()
            except TimeoutError:
                queue_seconds += loop.time() - queued_at
                last_error = UnresolvedGradeError("queue_timeout", "judge request waited too long for a slot")
            else:
                dispatched_at = loop.time()
                queue_seconds += dispatched_at - queued_at
                deadline = dispatched_at + self.timeout_seconds
                try:
                    async with asyncio.timeout_at(deadline):
                        response = await self.server_client.post(
                            server_name=self.model_server_name,
                            url_path="/v1/chat/completions",
                            json=request,
                            headers={JUDGE_PROVIDER_ERROR_HEADER: "1"},
                            _max_attempts=1,
                        )
                        await _raise_for_status(response)
                        payload = await _get_response_json(response)
                        if not isinstance(payload, Mapping):
                            raise UnresolvedGradeError("invalid_response", "judge response must be an object")
                        if quality:
                            label, reason = parse_quality_response(payload)
                            score = QUALITY_SCORES[label]
                            if score is None:
                                raise UnresolvedGradeError("uncertain", "judge could not resolve quality", reason=reason)
                        else:
                            result = parse_verdict_response(payload)
                        if loop.time() >= deadline:
                            raise TimeoutError("judge response parsing exceeded deadline")
                except UnresolvedGradeError as error:
                    last_error = error
                    if error.code not in {
                        "invalid_response", "invalid_finish_reason", "truncated_or_filtered",
                        "tool_call", "invalid_json", "invalid_schema", "invalid_verdict",
                    }:
                        error.timings = {
                            "judge_queue_seconds": f"{queue_seconds:.3f}",
                            "judge_request_seconds": f"{request_seconds + loop.time() - dispatched_at:.3f}",
                            "attempts": str(attempt),
                        }
                        raise
                except TimeoutError:
                    last_error = UnresolvedGradeError("timeout", "judge request exceeded its deadline")
                except Exception as error:
                    status = getattr(error, "status", getattr(error, "status_code", None))
                    if isinstance(status, int) and status not in {408, 429} and status < 500:
                        last_error = UnresolvedGradeError("upstream_rejected", "judge server rejected the request")
                        break
                    last_error = UnresolvedGradeError("transport_error", "judge request failed after bounded recovery")
                    headers = getattr(error, "headers", None)
                    if headers is not None:
                        retry_after = headers.get("Retry-After") or headers.get("retry-after")
                else:
                    provenance = {
                        "model_server": self.model_server_name,
                        "request_sha256": request_hash,
                        "response_model": str(payload.get("model", "")),
                        "system_fingerprint": str(payload.get("system_fingerprint", "")),
                        "model_identity": self.model_identity or "",
                        "attempts": str(attempt),
                        "judge_queue_seconds": f"{queue_seconds:.3f}",
                        "judge_request_seconds": f"{request_seconds + loop.time() - dispatched_at:.3f}",
                        "visible_reply": payload["choices"][0]["message"]["content"],
                    }
                    if quality:
                        if reason is not None:
                            provenance["reason"] = reason
                        return label, score, provenance
                    return JudgeResult(result.verdict, result.score, {**provenance, **result.provenance})
                finally:
                    request_seconds += loop.time() - dispatched_at
                    self.semaphore.release()

            if attempt == self.max_attempts:
                break
            delay = _retry_delay(min(2 ** (attempt - 1), 4), retry_after)
            if retry_after is not None and delay >= self.timeout_seconds:
                last_error = UnresolvedGradeError("timeout", "judge retry would exceed its deadline")
                break
            await asyncio.sleep(delay)

        assert last_error is not None
        last_error.timings = {
            "judge_queue_seconds": f"{queue_seconds:.3f}",
            "attempts": str(attempt),
        }
        if request_seconds:
            last_error.timings["judge_request_seconds"] = f"{request_seconds:.3f}"
        raise last_error
