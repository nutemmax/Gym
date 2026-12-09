import asyncio
from unittest.mock import AsyncMock

import pytest

from resources_servers.ifgym.judge import UnresolvedGradeError
from test_judge_runtime import make_server, model_response, semantic_row


@pytest.mark.parametrize(("mode", "expected"), [
    ("interpolate", 0.75), ("product", 0.5),
    ("gate_50_interpolate", 0.75), ("gate_50_product", 0.5),
    ("gate_75_interpolate", 0.0), ("gate_75_product", 0.0),
    ("qbonus", 1.1), ("cpos_qbonus", 1.1), ("c50_qbonus", 1.1),
])
def test_quality_reward_modes(mode, expected, monkeypatch):
    async def run():
        row, _ = semantic_row(one_turn=True)
        server, _ = make_server()
        server.config.reward_mode = mode
        monkeypatch.setattr(type(server), "_score_quality", AsyncMock(return_value={"score": 0.5, "verdict": "degraded", "status": "ok"}))
        await server.reset({"episode": row["episode"]}, "session")
        result = await server.step(model_response("A seed."), {"_ng_step_request_id": "one"}, "session")
        info = result[4]
        assert info["turn_rewards"] == [expected]
        assert info["turn_details"][0]["constraint_score"] == 1.0
        assert info["turn_details"][0]["quality"]["score"] == 0.5
    asyncio.run(run())


@pytest.mark.parametrize("mode", ["interpolate", "c50_qbonus"])
def test_unresolved_quality_does_not_commit_a_turn(mode, monkeypatch):
    async def run():
        row, _ = semantic_row(one_turn=True)
        server, _ = make_server()
        server.config.reward_mode = mode
        monkeypatch.setattr(type(server), "_score_quality", AsyncMock(side_effect=UnresolvedGradeError("uncertain", "no grade")))
        await server.reset({"episode": row["episode"]}, "session")
        result = await server.step(model_response("A seed."), {"_ng_step_request_id": "one"}, "session")
        assert result[3] and result[4]["grade_failure"]["component"] == "quality"
        assert result[4]["turn_rewards"] == []
        assert server.session_state["session"].index == 0
    asyncio.run(run())


@pytest.mark.parametrize("mode", ["cpos_qbonus", "c50_qbonus"])
def test_closed_constraint_gate_skips_quality_and_commits(mode, monkeypatch):
    async def run():
        row, _ = semantic_row(one_turn=True)
        server, _ = make_server()
        server.config.reward_mode = mode
        quality_judge = AsyncMock(side_effect=UnresolvedGradeError("uncertain", "no grade"))
        monkeypatch.setattr(type(server), "_score_quality", quality_judge)
        await server.reset({"episode": row["episode"]}, "session")
        result = await server.step(model_response(""), {"_ng_step_request_id": "one"}, "session")
        quality_judge.assert_not_called()
        assert result[4]["turn_rewards"] == [0.0]
        assert result[4]["turn_details"][0]["quality_gate_open"] is False
        assert server.session_state["session"].index == 1
    asyncio.run(run())
