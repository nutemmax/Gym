# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Combine a turn's constraint and quality scores."""

from typing import Literal

RewardMode = Literal[
    "c", "interpolate", "product", "gate_50_interpolate", "gate_50_product",
    "gate_75_interpolate", "gate_75_product", "qbonus", "cpos_qbonus", "c50_qbonus",
    "cgt50_qfull", "cgt50_qhalf", "cgt50_constbonus", "cgt80_qfull",
]

BONUS_MODES = {"qbonus", "cpos_qbonus", "c50_qbonus"}
DEFAULT_QUALITY_BONUS = 0.2
_C_TOLERANCE = 1e-9


def quality_gate(c: float, mode: RewardMode) -> bool:
    if mode == "cgt80_qfull":
        return c > 0.8
    if mode in {"cgt50_qfull", "cgt50_qhalf"}:
        return c > 0.5 + _C_TOLERANCE
    if mode == "c50_qbonus":
        return c >= 0.5 - _C_TOLERANCE
    if mode == "cpos_qbonus":
        return c > _C_TOLERANCE
    return mode not in {"c", "cgt50_constbonus"}


def adequacy_gate(q: float | None, mode: RewardMode) -> float | None:
    if q is None:
        return None
    if mode.startswith("gate_50_"):
        return float(q >= 0.5)
    if mode.startswith("gate_75_"):
        return float(q >= 0.75)
    return None


def combine_reward(c: float, q: float | None, mode: RewardMode, lam: float = DEFAULT_QUALITY_BONUS) -> float:
    if mode == "cgt50_constbonus":
        return c + 0.5 * (c > 0.5 + _C_TOLERANCE)
    if not quality_gate(c, mode):
        return c
    if q is None:
        raise ValueError("this reward requires a resolved quality score")
    if mode in {"cgt50_qfull", "cgt80_qfull"}:
        return c + q
    if mode == "cgt50_qhalf":
        return c + 0.5 * q
    if mode in BONUS_MODES:
        return c + lam * q
    adequacy = adequacy_gate(q, mode)
    combined = c * q if mode.endswith("product") else (c + q) / 2
    return combined if adequacy is None else adequacy * combined
