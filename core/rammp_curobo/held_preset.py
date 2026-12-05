"""Held-preset geometry (numpy only, no cuRobo).

GoToPreset HOLD_LEVEL carries a held container to a preset's arm shape without
changing its tilt. level_target_quat builds the goal orientation (the start's,
turned about world Z), choose_goal_config picks which IK answer to plan to.
"""

import numpy as np

from . import geometry


def _rot(xyzw):
    x, y, z, w = (float(v) for v in xyzw)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def level_target_quat(start_xyzw, preset_xyzw, min_horizontal=0.3):
    """The start orientation turned about world Z to the preset's heading (xyzw).

    A turn about world Z leaves the tilt untouched. The heading is the tool's
    approach (z) axis seen from above; once either approach is nearly vertical
    it has none, so fall back to the turn that brings the whole orientation
    closest to the preset's.
    """
    a_s = np.asarray(geometry.tool_axis(geometry.xyzw_to_wxyz(start_xyzw)))
    a_p = np.asarray(geometry.tool_axis(geometry.xyzw_to_wxyz(preset_xyzw)))
    if min(np.hypot(*a_s[:2]), np.hypot(*a_p[:2])) >= min_horizontal:
        psi = np.arctan2(a_p[1], a_p[0]) - np.arctan2(a_s[1], a_s[0])
    else:
        m = _rot(start_xyzw) @ _rot(preset_xyzw).T
        psi = np.arctan2(m[0, 1] - m[1, 0], m[0, 0] + m[1, 1])
    q = geometry.yaw_about_world_z(start_xyzw, float(psi))
    return tuple(float(v) for v in np.asarray(q) / np.linalg.norm(q))


def _wrapped_diff_deg(q, ref, continuous):
    d = np.asarray(q, float) - np.asarray(ref, float)
    d = np.where(continuous, (d + np.pi) % (2 * np.pi) - np.pi, d)
    return np.degrees(np.abs(d))


def arm_distance_deg(q, ref, continuous, arm_joints=4):
    """Largest difference over the first `arm_joints` joints, in degrees.

    Continuous joints compare modulo 2*pi, so winding does not count."""
    d = _wrapped_diff_deg(q, ref, np.asarray(continuous, bool))
    return float(d[:arm_joints].max())


def choose_goal_config(
    candidates, preset, continuous, arm_joints=4, tie_deg=1.0, max_deg=None
):
    """The IK answer nearest the preset's arm shape, and its distance (deg).

    Nearest on joints 1-4 (the arm); answers within `tie_deg` of that go to the
    one nearest on all joints. A wrist flip (j5+pi, j6 negated, j7+pi) shares
    joints 1-4 with the plain answer, so the tie-break picks the real wrist.
    With `max_deg`, the tie-break never trades an answer within it for one
    past it."""
    candidates = np.asarray(candidates, float)
    if len(candidates) == 0:
        raise ValueError("no candidate configurations")
    arm = np.array(
        [arm_distance_deg(q, preset, continuous, arm_joints) for q in candidates]
    )
    near = np.flatnonzero(arm <= arm.min() + tie_deg)
    if max_deg is not None:
        # never trade an answer within max_deg for one past it; with none
        # within, keep the nearest so its distance is the best there is
        near = near[arm[near] <= max(max_deg, arm.min())]
    cont = np.asarray(continuous, bool)
    best = min(near, key=lambda i: _wrapped_diff_deg(candidates[i], preset, cont).max())
    return candidates[best], float(arm[best])
