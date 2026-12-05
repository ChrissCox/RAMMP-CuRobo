"""Held-preset geometry and goal-configuration choice (CPU, no cuRobo)."""

import math

import numpy as np
import pytest
from rammp_curobo.held_preset import (
    arm_distance_deg,
    choose_goal_config,
    level_target_quat,
)
from scipy.spatial.transform import Rotation as Rot

CONT = np.array([True, False, True, True, True, True, True])


def _rz(deg):
    return Rot.from_euler("z", deg, degrees=True)


def _grasp(yaw_deg, tilt_deg=80.0, roll_deg=0.0):
    """Tool z pointing tilt-from-down at the given heading, rolled about it."""
    yaw, tilt = math.radians(yaw_deg), math.radians(tilt_deg)
    a = np.array(
        [
            math.sin(tilt) * math.cos(yaw),
            math.sin(tilt) * math.sin(yaw),
            -math.cos(tilt),
        ]
    )
    s0 = np.array([0, 0, 1.0]) - a[2] * a
    s0 /= np.linalg.norm(s0)
    s = math.cos(math.radians(roll_deg)) * s0 + math.sin(
        math.radians(roll_deg)
    ) * np.cross(a, s0)
    return Rot.from_matrix(np.column_stack([np.cross(s, a), s, a]))


def _approach_heading_deg(q_xyzw):
    a = Rot.from_quat(q_xyzw).as_matrix()[:, 2]
    return math.degrees(math.atan2(a[1], a[0]))


def test_tilt_is_kept_exactly():
    rng = np.random.default_rng(0)
    preset = _grasp(-31).as_quat()
    for _ in range(50):
        start = Rot.random(random_state=int(rng.integers(1 << 30)))
        if np.linalg.norm(start.as_matrix()[:2, 2]) < 0.3:
            continue
        target = Rot.from_quat(level_target_quat(start.as_quat(), preset))
        # target = Rz(psi) start: the relative rotation is a pure turn about world Z
        turn = (target * start.inv()).as_rotvec()
        assert np.allclose(turn[:2], 0, atol=1e-9)
        assert abs(target.as_matrix()[2, 2] - start.as_matrix()[2, 2]) < 1e-9
        a_s, a_t = start.as_matrix()[:, 2], target.as_matrix()[:, 2]
        assert abs(a_s[2] - a_t[2]) < 1e-9


def test_approach_heading_matches_the_preset():
    start = _grasp(40).as_quat()
    preset = _grasp(-31).as_quat()
    assert _approach_heading_deg(level_target_quat(start, preset)) == pytest.approx(
        -31, abs=1e-6
    )


def test_rolled_grasp_still_aligns_the_approach():
    preset = _grasp(10)
    # preset rolled 90 deg about its own tool axis, then yawed 50 deg
    start = (_rz(50) * preset * Rot.from_euler("z", 90, degrees=True)).as_quat()
    target = level_target_quat(start, preset.as_quat())
    assert _approach_heading_deg(target) == pytest.approx(10, abs=1e-6)


def test_vertical_approach_falls_back_without_nan():
    start = Rot.from_euler("x", 180, degrees=True) * _rz(25)  # tool z straight down
    preset = _grasp(-31)
    q = level_target_quat(start.as_quat(), preset.as_quat())
    assert np.all(np.isfinite(q))
    assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-12)
    assert Rot.from_quat(q).as_matrix()[2, 2] == pytest.approx(
        start.as_matrix()[2, 2], abs=1e-9
    )


def test_vertical_fallback_picks_closest_orientation():
    # start differs from the preset only by a yaw: the fallback must undo it
    preset = Rot.from_euler("x", 180, degrees=True) * _rz(-20)
    start = _rz(70) * preset
    q = level_target_quat(start.as_quat(), preset.as_quat())
    assert (Rot.from_quat(q) * preset.inv()).magnitude() == pytest.approx(0, abs=1e-6)


def test_choice_is_nearest_on_the_arm_joints():
    preset = np.zeros(7)
    near = np.array([0.1, 0.1, 0.1, 0.1, 0.5, 0.5, 0.5])
    far = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    q, d = choose_goal_config(np.stack([far, near]), preset, CONT)
    assert np.array_equal(q, near)
    assert d == pytest.approx(math.degrees(0.1))


def test_wrist_flip_tie_goes_to_nearest_overall():
    preset = np.array([0.2, 0.3, 0.1, 0.4, 0.0, 0.0, 0.0])
    plain = preset.copy()
    flip = preset.copy()
    flip[4:] = [math.pi, -0.3, math.pi]
    for cands in (np.stack([flip, plain]), np.stack([plain, flip])):
        q, d = choose_goal_config(cands, preset, CONT)
        assert np.array_equal(q, plain)
        assert d == pytest.approx(0)
    # a flip that is nearer overall wins the tie
    preset2 = preset.copy()
    preset2[4:] = [math.pi, 0.0, math.pi]
    q, _ = choose_goal_config(np.stack([plain, flip]), preset2, CONT)
    assert np.array_equal(q, flip)


def test_tie_break_keeps_an_answer_within_the_limit():
    preset = np.zeros(7)
    inside = preset.copy()
    inside[1], inside[4] = math.radians(19.6), math.radians(90.0)
    outside = preset.copy()
    outside[1] = math.radians(20.4)  # nearer overall, but past the limit
    cands = np.stack([inside, outside])
    q, _ = choose_goal_config(cands, preset, CONT)
    assert np.array_equal(q, outside)
    q, d = choose_goal_config(cands, preset, CONT, max_deg=20.0)
    assert np.array_equal(q, inside)
    assert d == pytest.approx(19.6)


def test_past_the_limit_reports_the_nearest_answer():
    preset = np.zeros(7)
    a = preset.copy()
    a[1], a[4] = math.radians(20.4), math.radians(90.0)
    b = preset.copy()
    b[1] = math.radians(21.0)  # nearer overall, but farther on the arm
    q, d = choose_goal_config(np.stack([a, b]), preset, CONT, max_deg=20.0)
    assert np.array_equal(q, a)
    assert d == pytest.approx(20.4)


def test_winding_is_ignored():
    preset = np.zeros(7)
    preset[0] = math.radians(29)
    q = preset.copy()
    q[0] = math.radians(-331)
    assert arm_distance_deg(q, preset, CONT) == pytest.approx(0, abs=1e-9)


def test_non_continuous_joint_is_not_wrapped():
    q = np.zeros(7)
    q[1] = math.radians(200)
    assert arm_distance_deg(q, np.zeros(7), CONT) == pytest.approx(200)


def test_empty_candidates_raise():
    with pytest.raises(ValueError):
        choose_goal_config(np.zeros((0, 7)), np.zeros(7), CONT)
