import pytest

from resources_servers.ifgym.reward import BONUS_MODES, combine_reward, quality_gate


@pytest.mark.parametrize("q", [0, 0.5, 1])
def test_strict_eighty_percent_quality_bonus(q):
    for c in (0, 0.75, 0.8):
        assert not quality_gate(c, "cgt80_qfull")
        assert combine_reward(c, None, "cgt80_qfull") == c
    for c in (5 / 6, 1):
        assert quality_gate(c, "cgt80_qfull")
        assert combine_reward(c, q, "cgt80_qfull") == pytest.approx(c + q)
    with pytest.raises(ValueError, match="resolved quality"):
        combine_reward(1, None, "cgt80_qfull")


@pytest.mark.parametrize("mode", sorted(BONUS_MODES))
@pytest.mark.parametrize("q", [0, 0.25, 0.5, 0.75, 1])
def test_quality_bonus_never_reverses_constraint_progress(mode, q):
    for count in range(1, 6):
        rewards = [combine_reward(passed / count, q, mode) for passed in range(count + 1)]
        assert rewards == sorted(rewards)
    for c in (0, 0.5, 1):
        expected = mode == "qbonus" or (mode == "cpos_qbonus" and c > 0) or c >= 0.5
        assert quality_gate(c, mode) is expected
        assert combine_reward(c, q, mode) == pytest.approx(c + 0.2 * q if expected else c)


@pytest.mark.parametrize(("c", "mode"), [(0, "cpos_qbonus"), (0.25, "c50_qbonus"), (0.5, "c")])
def test_closed_gate_does_not_require_quality(c, mode):
    assert combine_reward(c, None, mode) == c


def test_half_gate_tolerates_rounding_and_requires_resolved_q():
    c = 0.5 - 1e-10
    assert quality_gate(c, "c50_qbonus")
    assert combine_reward(c, 0.5, "c50_qbonus", lam=0.1) == pytest.approx(c + 0.05)
    with pytest.raises(ValueError, match="resolved quality"):
        combine_reward(c, None, "c50_qbonus")


@pytest.mark.parametrize("c", [0, 0.49, 0.5, 0.51, 1])
def test_strict_half_bonus_modes(c):
    open_gate = c > 0.5
    assert quality_gate(c, "cgt50_qfull") is open_gate
    assert combine_reward(c, 1, "cgt50_qfull", lam=0.2) == pytest.approx(c + open_gate)
    assert combine_reward(c, None, "cgt50_constbonus") == pytest.approx(c + 0.5 * open_gate)
    assert not quality_gate(c, "cgt50_constbonus")
    if open_gate:
        with pytest.raises(ValueError, match="resolved quality"):
            combine_reward(c, None, "cgt50_qfull")
    else:
        assert combine_reward(c, None, "cgt50_qfull") == c


@pytest.mark.parametrize("c", [0, 0.5, 0.51, 1])
@pytest.mark.parametrize("q", [0, 0.5, 1])
def test_half_weight_strict_quality_bonus(c, q):
    assert quality_gate(c, "cgt50_qhalf") is (c > 0.5)
    assert combine_reward(c, q, "cgt50_qhalf") == pytest.approx(c + 0.5 * q * (c > 0.5))
    if c <= 0.5:
        assert combine_reward(c, None, "cgt50_qhalf") == c
    else:
        with pytest.raises(ValueError, match="resolved quality"):
            combine_reward(c, None, "cgt50_qhalf")
