# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from types import SimpleNamespace

import pytest

from ifgym.instructions.instructions import NumberOfWords
from ifgym.instructions.response_limits import resolve_response_limits
from resources_servers.ifgym.app import IFGymServer
from resources_servers.ifgym.judge import JudgeResult, chat_request, quality_chat_request, quality_context, semantic_prefilter


HOMONYM = "nonverifiable:homonym_two_senses"


def test_homonym_prefilter_skips_model_for_one_exact_occurrence():
    class LocalOnly:
        def _get_judge_adapter(self):
            raise AssertionError("A failed lexical check should bypass the judge")

    row = {"constraint_id": HOMONYM, "handle": "h1", "kwargs": {"word": "bank"}}
    results = asyncio.run(
        IFGymServer._score_semantic_constraints(
            LocalOnly(), SimpleNamespace(), {"active_constraints": [row]}, "A bank near the banking district."
        )
    )
    assert results["h1"].verdict == "fail"
    assert results["h1"].score == 0
    assert results["h1"].provenance["method"] == "whole_word_prefilter"
    assert semantic_prefilter(HOMONYM, {"word": "bank"}, "River BANK, a 'bank' loan.") == (None, {})
    rejection, _ = semantic_prefilter(HOMONYM, {"word": "bank"}, "Banking, banks, bank_name.")
    assert rejection.verdict == "fail"


@pytest.mark.parametrize(
    ("name", "parameters", "answer"),
    [
        ("contextual_emoji", {"n": 2}, "Tend the trees. 🌳 🌳"),
        ("emoji_summary", {}, "Talk about solar energy. ☀️ 🔋 🚗 End."),
        ("emoji_sentence_match", {}, "Water the plants. 💧 Protect them from sunlight."),
        ("emoji_replace_word", {}, "The tree takes in carbon dioxide. 🌳"),
    ],
)
def test_impossible_emoji_structure_skips_the_semantic_judge(name, parameters, answer):
    class LocalOnly:
        def _get_judge_adapter(self):
            raise AssertionError("A failed structural check should bypass the judge")

    row = {"constraint_id": f"nonverifiable:{name}", "handle": "h1", "kwargs": parameters}
    results = asyncio.run(
        IFGymServer._score_semantic_constraints(LocalOnly(), SimpleNamespace(), {"active_constraints": [row]}, answer)
    )
    assert results["h1"].verdict == "fail"
    assert results["h1"].score == 0
    assert results["h1"].provenance["method"] == "emoji_structure_prefilter"


def test_valid_emoji_structure_sends_pairs_to_judge_for_semantic_decision():
    captured = []

    class Judge:
        async def score(self, context):
            captured.append(json.loads(chat_request(context)["messages"][1]["content"]))
            return JudgeResult(verdict="fail", score=0)

    server = SimpleNamespace(_get_judge_adapter=Judge)
    episode = SimpleNamespace(
        responses=[],
        metadata={"non_verifiable": {"registry_revision": "fixture"}},
        _semantic_by_handle={"h1": {"rubric_sha256": "fixture", "instruction_as_shown": "Use a matching emoji."}},
    )
    row = {"constraint_id": "nonverifiable:emoji_sentence_match", "handle": "h1", "kwargs": {}}
    turn = {
        "active_constraints": [row],
        "task_text": "Explain how to care for plants.",
        "rendered_prompt": "Explain how to care for plants. Use a matching emoji.",
        "turn_idx": 1,
    }
    answer = "Water the plants. 🎸 Protect them from sunlight. ☀️"
    results = asyncio.run(IFGymServer._score_semantic_constraints(server, episode, turn, answer))
    assert results["h1"].verdict == "fail"
    assert len(captured) == 1
    assert captured[0]["evidence"]["emoji_structure"]["sentence_emoji_pairs"] == [
        {"sentence": "Water the plants.", "emoji": "🎸"},
        {"sentence": "Protect them from sunlight.", "emoji": "☀️"},
    ]


def test_relative_limits_use_actual_rollout_and_checker_word_count():
    constraints = [
        {"constraint_id": "history:bounded_length_change", "kwargs": {"max_percent": 75}},
        {"constraint_id": "count:counting_composition", "kwargs": {"n_sent": 3, "n_words": 2}},
    ]
    assert resolve_response_limits(constraints, "One two-three, four.") == {
        "max_words": 3,
        "paragraph_count": 3,
        "sentences_per_paragraph": 3,
        "words_per_sentence": 2,
    }
    context = quality_context({"task_text": "Continue", "active_constraints": constraints}, [],
                              ["Older short reply", "One two-three, four."], "Finished.")
    assert context["response_limits"]["max_words"] == 3


def test_quality_sends_full_answer_without_compliance_signals():
    answer = "Earth rotates, changing the direction from which sunlight reaches the ground."
    bounds = {"num_words": 9, "relation": "less than"}
    checker = NumberOfWords("length_constraints:number_words")
    checker.build_description(**bounds)
    assert not checker.check_following(answer)
    turn = {
        "task_text": "Explain why shadows move.",
        "active_constraints": [{"constraint_id": "length_constraints:number_words", "kwargs": bounds}],
    }
    context = quality_context(turn, [], [], answer) | {
        "active_constraints": ["Keep the word count below nine."], "constraint_score": 0,
    }
    evidence = json.loads(quality_chat_request(context)["messages"][1]["content"])
    assert evidence == {
        "task": "Explain why shadows move.",
        "prior_conversation": [],
        "response_limits": {"max_words": 8, "descriptions": ["At most 8 words are available for the deliverable."]},
        "candidate_answer": f"<candidate_answer>\n{answer}\n</candidate_answer>",
    }
