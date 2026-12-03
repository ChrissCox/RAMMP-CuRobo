"""PlanToPose's optional preferred_joints (#81) — no ROS runtime, no GPU.

Empty is no preference, so an older client's goal plans as before; anything
else is a full, finite configuration, passed to the planner, logged with the
request, and the result says how far the end landed from it. The node's
pose callback runs on a stand-in for the node, as in test_plan_log.py.
"""

import json
import math
import threading
import types

import numpy as np
import pytest

try:
    from rammp_curobo_interfaces.action import PlanToPose
    from rammp_curobo_ros.planner_node import RammpCuroboNode, check_preferred_joints
except ImportError:  # pragma: no cover
    pytest.skip(
        "ROS message packages not on PYTHONPATH (source ROS 2 first)",
        allow_module_level=True,
    )

from rammp_curobo.types import PlanResult, Trajectory

JOINTS = ["arm_joint_%d" % i for i in range(1, 8)]
HOME = [0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, -0.2923]


def test_empty_means_no_preference():
    assert check_preferred_joints([], JOINTS) is None
    assert check_preferred_joints(HOME, JOINTS) is None


def test_wrong_length_reports_the_length():
    why = check_preferred_joints(HOME[:6], JOINTS)
    assert "preferred_joints has 6 values, expected 0 or 7" in why


def test_non_finite_rejected():
    assert "non-finite" in check_preferred_joints([math.nan] + HOME[1:], JOINTS)
    assert "non-finite" in check_preferred_joints([math.inf] + HOME[1:], JOINTS)


class _Planner:
    joint_names = JOINTS
    world_boxes = []

    def __init__(self, mismatch):
        self.calls = []
        self.mismatch = mismatch

    def plan_to_pose(self, pos, quat, start, constraint=None, via=None, preferred=None):
        self.calls.append(preferred)
        traj = Trajectory(JOINTS, np.zeros((3, 7)), None, None, 0.02)
        return PlanResult(
            success=True,
            joint_traj=traj,
            timing=0.1,
            error=None,
            status="OK",
            preferred_mismatch_rad=self.mismatch if preferred else None,
        )


class _Handle:
    def __init__(self, preferred):
        self.request = PlanToPose.Goal(start_joints=[0.0] * 7)
        self.request.target.orientation.w = 1.0
        self.request.preferred_joints = preferred
        self.outcome = None

    def succeed(self):
        self.outcome = "succeeded"

    def abort(self):
        self.outcome = "aborted"


def _node(tmp_path, mismatch=math.radians(2.94)):
    logger = types.SimpleNamespace(
        warning=lambda _: None, info=lambda _: None, error=lambda _: None
    )
    node = types.SimpleNamespace(
        plan_log=str(tmp_path / "plan_log.jsonl"),
        planner=_Planner(mismatch),
        get_logger=lambda: logger,
        example_mode=False,
        _plan_lock=threading.Lock(),
    )
    for name in ("_plan", "_finish_plan", "_tag", "_log_result", "_log_plan"):
        method = getattr(RammpCuroboNode, name)
        setattr(node, name, lambda *a, m=method, **k: m(node, *a, **k))
    return node


def _logged_goal(tmp_path):
    (line,) = (tmp_path / "plan_log.jsonl").read_text().splitlines()
    return json.loads(line)["goal"]


def test_preferred_joints_reach_the_planner_the_log_and_the_message(tmp_path):
    node = _node(tmp_path)
    handle = _Handle(HOME)
    res = RammpCuroboNode._plan_to_pose_cb(node, handle)
    assert handle.outcome == "succeeded" and res.success
    assert node.planner.calls == [pytest.approx(HOME)]
    assert _logged_goal(tmp_path)["preferred_joints"] == pytest.approx(HOME)
    assert "ending 2.9 deg from preferred_joints" in res.message


def test_no_preferred_joints_plans_as_before(tmp_path):
    node = _node(tmp_path)
    handle = _Handle([])
    res = RammpCuroboNode._plan_to_pose_cb(node, handle)
    assert handle.outcome == "succeeded" and res.success
    assert node.planner.calls == [None]
    assert _logged_goal(tmp_path)["preferred_joints"] is None
    assert "preferred" not in res.message


def test_a_bad_preferred_joints_fails_the_goal_before_planning(tmp_path):
    node = _node(tmp_path)
    handle = _Handle(HOME[:6])
    res = RammpCuroboNode._plan_to_pose_cb(node, handle)
    assert handle.outcome == "aborted" and not res.success
    assert "preferred_joints has 6 values" in res.message
    assert node.planner.calls == []
