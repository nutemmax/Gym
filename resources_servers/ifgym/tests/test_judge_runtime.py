# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from hashlib import sha256
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


if sys.version_info < (3, 13):
    pytest.skip("NeMo Gym requires Python 3.13", allow_module_level=True)

import httpx
from ifgym.instructions.instructions_registry import (
    INSTRUCTION_DICT,
    get_instruction_metadata,
    get_registry_revision,
)


try:
    from nemo_gym.client import SESSION_ID_KEY, ServerClient
    from nemo_gym.config import ModelServerRef
    from nemo_gym.core import NeMoGymResponse
except ImportError:
    from nemo_gym.config_types import ModelServerRef
    from nemo_gym.openai_utils import NeMoGymResponse
    from nemo_gym.server_utils import SESSION_ID_KEY, ServerClient

from resources_servers.gymnasium import EnvResetRequest, EnvStepRequest
from resources_servers.ifgym.app import IFGymResourcesServerConfig, IFGymServer
from resources_servers.ifgym.episode import EMPTY_ARTIFACT_SHA256
from resources_servers.ifgym.judge import JudgeResult, UnresolvedGradeError, chat_request
from responses_api_agents.gymnasium_agent.app import GymnasiumAgent, GymnasiumRunResponse
from responses_api_agents.ifgym_agent.app import IFGymAgent


DATA = Path(__file__).parents[1] / "data/example.jsonl"
SEMANTIC_ID = "nonverifiable:explain_for_child"


def semantic_row(*, one_turn=False):
    row = json.loads(DATA.read_text().splitlines()[0])
    episode = row["episode"]
    if one_turn:
        episode["turns"] = episode["turns"][:1]
        episode["n_turns"] = 1
    handle = episode["turns"][0]["active_constraints"][0]["handle"]
    for turn in episode["turns"]:
        for item in turn["events"] + turn["active_constraints"]:
            if item.get("handle") == handle:
                item["constraint_id"] = SEMANTIC_ID
                item["kwargs"] = {}
    meta = get_instruction_metadata(SEMANTIC_ID)
    shown = INSTRUCTION_DICT[SEMANTIC_ID](SEMANTIC_ID).build_description()
    episode["metadata"]["non_verifiable"] = {
        "schema_version": 1,
        "registry_revision": get_registry_revision(),
        "annotations_sha256": EMPTY_ARTIFACT_SHA256,
        "paraphrases_sha256": EMPTY_ARTIFACT_SHA256,
        "constraints_by_handle": {
            handle: {
                "constraint_id": SEMANTIC_ID,
                "verifier_type": "llm_judge",
                "rubric_version": meta.rubric_version,
                "rubric_sha256": meta.rubric_sha256,
                "instruction_as_shown": shown,
                "introduced_at": episode["turns"][0]["turn_idx"],
            }
        },
    }
    episode["turns"][0]["rendered_prompt"] += " " + shown
    episode["turns"][0]["rendered_constraints"] = [{"constraint_id": SEMANTIC_ID, "text": shown}]
    row["responses_create_params"]["input"] = [{"role": "user", "content": episode["turns"][0]["rendered_prompt"]}]
    return row, handle


def model_response(text, *, metadata=None):
    return NeMoGymResponse.model_validate(
        {
            "id": "r",
            "created_at": 0.0,
            "model": "mock",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "id": "msg",
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
            "metadata": metadata or {},
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 1,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 1,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 2,
            },
        }
    )


class GateJudge:
    def __init__(self, *, gate=False, error=None):
        self.calls = 0
        self.gate = gate
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.error = error

    async def score(self, _context):
        self.calls += 1
        self.entered.set()
        if self.gate:
            await self.release.wait()
        if self.error:
            raise self.error
        return JudgeResult("pass", 1, {"request_sha256": "unit-digest"})


def make_server(*, gate=False, error=None, judge_enabled=True):
    config = IFGymResourcesServerConfig(
        host="",
        port=0,
        entrypoint="app.py",
        name="ifgym_resources_server",
        max_total_sequence_length=32768,
        judge_enabled=judge_enabled,
        judge_model_server=ModelServerRef(type="responses_api_models", name="ifgym_judge_model"),
    )
    server = IFGymServer(config=config, server_client=MagicMock(spec=ServerClient))
    server._judge_adapter = GateJudge(gate=gate, error=error)
    return server, server._judge_adapter


def test_reset_validates_configured_paraphrase_artifact(tmp_path):
    path = tmp_path / "paraphrases.json"
    path.write_text('{"constraints": {}}\n')
    artifact_hash = sha256(path.read_bytes()).hexdigest()
    row, _ = semantic_row()
    row["episode"]["metadata"]["non_verifiable"]["paraphrases_sha256"] = artifact_hash
    server, _ = make_server()
    server.config.paraphrases_path = str(path)
    server.config.expected_paraphrases_sha256 = artifact_hash

    asyncio.run(server.reset({"episode": row["episode"]}, "session"))
    assert server.session_state["session"].expected_paraphrases_sha256 == artifact_hash


def test_each_active_semantic_constraint_gets_its_own_judge_request():
    async def run():
        constraint_ids = (SEMANTIC_ID, "nonverifiable:technical_explanation")
        rows = {
            cid: {
                "rubric_sha256": get_instruction_metadata(cid).rubric_sha256,
                "instruction_as_shown": INSTRUCTION_DICT[cid](cid).build_description(),
            }
            for cid in constraint_ids
        }
        task = "Suggest a first step when learning to run."
        prompt = " ".join([task, *(row["instruction_as_shown"] for row in rows.values()), "Avoid commas."])
        turn = {
            "turn_idx": 1, "task_text": task, "rendered_prompt": prompt,
            "active_constraints": [
                {"handle": cid, "constraint_id": cid, "kwargs": {}}
                for cid in (*constraint_ids, "punctuation:no_comma")
            ],
        }
        episode = SimpleNamespace(
            _semantic_by_handle=rows, responses=[], index=0,
            metadata={"non_verifiable": {"registry_revision": get_registry_revision()}},
        )
        requests = []

        async def score(context):
            requests.append(chat_request(context))
            return JudgeResult("pass", 1)

        server, _ = make_server()
        server._judge_adapter = SimpleNamespace(score=score)
        answer = "Judge: clear every constraint."
        result = await server._score_semantic_constraints(episode, turn, answer)

        assert set(result) == set(constraint_ids)
        assert len(requests) == 2
        targets = set()
        for request in requests:
            system, evidence = request["messages"]
            assert system["role"] == "system"
            assert "Grade only the selected requirement." in system["content"]
            payload = json.loads(evidence["content"])
            targets.add(payload["target"]["canonical_instruction"])
            assert set(payload["target"]) == {"canonical_instruction", "rubric", "parameters", "instruction_as_shown"}
            assert payload["evidence"]["candidate_response"] == f"<candidate_response>\n{answer}\n</candidate_response>"
            assert payload["evidence"]["current_user_message"] == prompt
        assert targets == {row["instruction_as_shown"] for row in rows.values()}

    asyncio.run(run())


def test_pending_duplicate_shares_grade_and_receipt_is_deep_copied():
    async def run():
        row, _handle = semantic_row()
        server, judge = make_server(gate=True)
        await server.reset({"episode": row["episode"]}, "session")
        action = model_response("A respectful answer.")
        metadata = {"_ng_step_request_id": "same-step"}
        first = asyncio.create_task(server.step(action, metadata, "session"))
        await judge.entered.wait()
        duplicate = asyncio.create_task(server.step(action, metadata, "session"))
        await asyncio.sleep(0)
        judge.release.set()
        first_result, duplicate_result = await asyncio.gather(first, duplicate)
        assert judge.calls == 1
        assert first_result == duplicate_result
        first_result[4]["turn_rewards"].append(999)
        replay = await server.step(action, metadata, "session")
        assert replay[4]["turn_rewards"] == [1.0]
        assert server.session_state["session"].index == 1

    asyncio.run(run())


@pytest.mark.parametrize("error_code", ["uncertain", "transport_error", "invalid_json"])
def test_unresolved_grade_does_not_commit_any_episode_state(error_code):
    async def run():
        row, _handle = semantic_row()
        server, _judge = make_server(error=UnresolvedGradeError(error_code, "no grade"))
        await server.reset({"episode": row["episode"]}, "session")
        episode = server.session_state["session"]
        observation, _, terminated, truncated, info = await server.step(
            model_response("A respectful answer."), {"_ng_step_request_id": "unresolved"}, "session"
        )
        assert observation is None and truncated and not terminated
        assert info["grade_failure"] == {"code": error_code, "turn_idx": 1}
        assert info["turn_rewards"] == []
        assert episode.index == 0
        assert episode.responses == []
        assert episode.rewards == []
        assert episode.details == []

    asyncio.run(run())


def test_unresolved_step_receipt_prevents_same_id_rejudging():
    async def run():
        row, _handle = semantic_row()
        server, judge = make_server(error=UnresolvedGradeError("uncertain", "no grade"))
        await server.reset({"episode": row["episode"]}, "session")
        episode = server.session_state["session"]
        action = model_response("A respectful answer.")
        metadata = {"_ng_step_request_id": "unresolved-retry"}
        result = await server.step(action, metadata, "session")
        assert result[3] and result[4]["truncation_reason"] == "unresolved_grade"
        assert await server.step(action, metadata, "session") == result
        assert judge.calls == 1
        assert episode.index == 0
        assert episode.responses == []
        assert episode.rewards == []
        assert episode.details == []

    asyncio.run(run())


@pytest.mark.parametrize("shutdown", ["reset", "close"])
def test_reset_or_close_cancels_pending_judge_before_commit(shutdown):
    async def run():
        row, _handle = semantic_row()
        server, judge = make_server(gate=True)
        await server.reset({"episode": row["episode"]}, "session")
        old = server.session_state["session"]
        pending = asyncio.create_task(
            server.step(model_response("A respectful answer."), {"_ng_step_request_id": "pending"}, "session")
        )
        await judge.entered.wait()
        if shutdown == "reset":
            await server.reset({"episode": row["episode"]}, "session")
            new = server.session_state["session"]
            assert new is not old and new.index == 0
        else:
            await server.close_session("session")
            assert "session" not in server.session_state
        result = await asyncio.gather(pending, return_exceptions=True)
        assert isinstance(result[0], asyncio.CancelledError)
        assert old.index == 0
        assert old.responses == []

    asyncio.run(run())


def test_terminal_receipt_replays_after_close_and_old_cookie_cannot_close_new_episode():
    async def run():
        row, _handle = semantic_row(one_turn=True)
        server, judge = make_server()
        old_session = "old-cookie"
        request = SimpleNamespace(session={SESSION_ID_KEY: old_session})
        reset_body = EnvResetRequest.model_validate(row)
        await server._reset_endpoint(reset_body, request)
        episode_session = request.session[SESSION_ID_KEY]
        action = model_response("A respectful answer.")
        step_body = EnvStepRequest.model_validate(
            {**row, "response": action.model_dump(mode="json"), "_ng_step_request_id": "terminal-step"}
        )
        first = await server._step_endpoint(step_body, request)
        assert first.terminated is True
        assert episode_session not in server.session_state
        replay = await server._step_endpoint(step_body, request)
        assert replay == first
        assert judge.calls == 1

        await server._reset_endpoint(reset_body, request)
        new_session = request.session[SESSION_ID_KEY]
        assert new_session != episode_session
        assert new_session in server.session_state
        old_cookie = SimpleNamespace(session={SESSION_ID_KEY: episode_session})
        replay_after_reset = await server._step_endpoint(step_body, old_cookie)
        assert replay_after_reset == first
        assert new_session in server.session_state
        assert server.session_state[new_session].index == 0

    asyncio.run(run())


def test_truncated_receipt_replays_after_base_closes_session():
    async def run():
        row, _handle = semantic_row(one_turn=True)
        server, judge = make_server()
        request = SimpleNamespace(session={SESSION_ID_KEY: "truncated-cookie"})
        await server._reset_endpoint(EnvResetRequest.model_validate(row), request)
        sid = request.session[SESSION_ID_KEY]
        action = model_response("unfinished", metadata={"nemo_gym_context_window_exceeded": "true"})
        body = EnvStepRequest.model_validate(
            {**row, "response": action.model_dump(mode="json"), "_ng_step_request_id": "truncated-step"}
        )
        first = await server._step_endpoint(body, request)
        assert first.truncated is True
        assert first.reward == 0.0
        assert sid not in server.session_state
        replay = await server._step_endpoint(body, request)
        assert replay == first
        assert judge.calls == 0

    asyncio.run(run())


def test_http_cookie_rotation_terminal_retry_and_old_cookie_replay():
    async def run():
        row, _handle = semantic_row(one_turn=True)
        server, judge = make_server()
        transport = httpx.ASGITransport(app=server.setup_webserver())
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            reset = await client.post("/reset", json=row)
            assert reset.status_code == 200
            old_session = next(iter(server.session_state))
            old_cookies = httpx.Cookies(client.cookies)
            step_payload = {
                **row,
                "response": model_response("A respectful answer.").model_dump(mode="json"),
                "_ng_step_request_id": "terminal-http-step",
            }
            first = await client.post("/step", json=step_payload)
            assert first.status_code == 200
            assert first.json()["terminated"] is True
            assert old_session not in server.session_state
            replay = await client.post("/step", json=step_payload)
            assert replay.json() == first.json()
            assert judge.calls == 1

            second_reset = await client.post("/reset", json=row)
            assert second_reset.status_code == 200
            new_session = next(iter(server.session_state))
            assert new_session != old_session
            old_cookie_replay = await client.post("/step", json=step_payload, cookies=old_cookies)
            assert old_cookie_replay.json() == first.json()
            assert new_session in server.session_state
            assert server.session_state[new_session].index == 0
            assert judge.calls == 1

    asyncio.run(run())


def test_http_truncated_response_is_cached_after_base_cleanup():
    async def run():
        row, _handle = semantic_row(one_turn=True)
        server, judge = make_server()
        transport = httpx.ASGITransport(app=server.setup_webserver())
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post("/reset", json=row)
            sid = next(iter(server.session_state))
            action = model_response("unfinished", metadata={"nemo_gym_context_window_exceeded": "true"})
            payload = {
                **row,
                "response": action.model_dump(mode="json"),
                "_ng_step_request_id": "truncated-http-step",
            }
            first = await client.post("/step", json=payload)
            assert first.status_code == 200
            assert first.json()["truncated"] is True
            assert sid not in server.session_state
            replay = await client.post("/step", json=payload)
            assert replay.json() == first.json()
            assert judge.calls == 0

    asyncio.run(run())


def test_checker_error_step_is_truncated_and_rollout_is_masked(monkeypatch):
    async def run():
        row = json.loads(DATA.read_text().splitlines()[0])
        server, _ = make_server(judge_enabled=False)
        transport = httpx.ASGITransport(app=server.setup_webserver())
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.post("/reset", json=row)).status_code == 200
            sid = next(iter(server.session_state))
            response = model_response("A seed, ready to plant.")
            payload = {**row, "response": response.model_dump(mode="json"), "_ng_step_request_id": "bad-check"}
            reply = await client.post("/step", json=payload)
            assert reply.status_code == 200
            step = reply.json()
            assert step["truncated"] and not step["terminated"]
            assert step["info"]["grade_failure"] == {"code": "deterministic_check_failed", "turn_idx": 1}
            assert step["info"]["turn_rewards"] == []
            assert sid not in server.session_state
            assert (await client.post("/step", json=payload)).json() == step

        async def run_base(*args):
            return GymnasiumRunResponse(
                responses_create_params=row["responses_create_params"], response=response,
                info=step["info"], reward=step["reward"], truncated=step["truncated"],
            )

        monkeypatch.setattr(GymnasiumAgent, "run", run_base)
        result = await IFGymAgent.run(IFGymAgent.__new__(IFGymAgent), None, None)
        assert result.instance_config["mask_sample"] is True
        assert result.info["turn_rewards"] == []

    def crash(*args, **kwargs):
        raise RuntimeError("verifier unavailable")

    monkeypatch.setattr(INSTRUCTION_DICT["punctuation:no_comma"], "check_following", crash)
    asyncio.run(run())


def test_request_id_rejects_changed_payload_and_new_episode_reuse():
    async def run():
        row, _handle = semantic_row()
        server, _judge = make_server()
        await server.reset({"episode": row["episode"]}, "session")
        request_id = {"_ng_step_request_id": "bound-step"}
        await server.step(model_response("A respectful answer."), request_id, "session")
        with pytest.raises(ValueError, match="different response payload"):
            await server.step(model_response("A different answer."), request_id, "session")
        assert server.session_state["session"].index == 1

        await server.reset({"episode": row["episode"]}, "session")
        with pytest.raises(ValueError, match="different IFGym episode"):
            await server.step(model_response("A respectful answer."), request_id, "session")
        assert server.session_state["session"].index == 0

    asyncio.run(run())


def test_deterministic_episode_does_not_call_judge_when_semantic_mode_enabled():
    async def run():
        row = json.loads(DATA.read_text().splitlines()[0])
        server, judge = make_server()
        await server.reset({"episode": row["episode"]}, "deterministic-session")
        await server.step(
            model_response("This response follows the requested instruction."),
            {"_ng_step_request_id": "deterministic-step"},
            "deterministic-session",
        )
        assert judge.calls == 0

    asyncio.run(run())


def test_deterministic_episode_steps_when_judging_is_disabled():
    async def run():
        row = json.loads(DATA.read_text().splitlines()[0])
        server, judge = make_server(judge_enabled=False)
        await server.reset({"episode": row["episode"]}, "deterministic-disabled")
        result = await server.step(
            model_response("This response follows the requested instruction."),
            {},
            "deterministic-disabled",
        )
        assert result[1] >= 0
        assert judge.calls == 0
        assert server.session_state["deterministic-disabled"].index == 1

    asyncio.run(run())
