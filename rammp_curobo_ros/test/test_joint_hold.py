"""PlanToJoints.hold reaches the planner — no ROS runtime, no GPU.

HOLD_LEVEL is forwarded as hold=1; HOLD_NONE plans exactly as before (no hold
kwarg). PlanToJoints has no HOLD_FIXED, so 2 and any unknown value abort before
planning. The node's joint callback runs on a stand-in, as in
test_preferred_joints.py.
"""

import json
import threading
import types

import numpy as np
import pytest

try:
    from rammp_curobo_interfaces.action import PlanToJoints
    from rammp_curobo_ros.planner_node import RammpCuroboNode
except ImportError:  # pragma: no cover
    pytest.skip(
        "ROS message packages not on PYTHONPATH (source ROS 2 first)",
        allow_module_level=True,
    )

from rammp_curobo.types import PlanResult, Trajectory

JOINTS = ["arm_joint_%d" % i for i in range(1, 8)]
TARGET = [0.1 * i for i in range(7)]


class _Planner:
    joint_names = JOINTS
    world_boxes = []

    def __init__(self, note=None, mismatch=None):
        self.calls = []
        self.note = note
        self.mismatch = mismatch

    def plan_to_joints(self, target, **kwargs):
        self.calls.append(kwargs)
        traj = Trajectory(JOINTS, np.zeros((3, 7)), None, None, 0.02)
        return PlanResult(
            success=True,
            joint_traj=traj,
            timing=0.1,
            error=None,
            status="OK",
            note=self.note,
            goal_mismatch_rad=self.mismatch,
        )


class _Handle:
    def __init__(self, hold=None):
        self.request = PlanToJoints.Goal(start_joints=[0.0] * 7, target_joints=TARGET)
        if hold is not None:
            self.request.hold = hold
        self.outcome = None

    def succeed(self):
        self.outcome = "succeeded"

    def abort(self):
        self.outcome = "aborted"


def _node(tmp_path, note=None, mismatch=None):
    logger = types.SimpleNamespace(
        warning=lambda _: None, info=lambda _: None, error=lambda _: None
    )
    node = types.SimpleNamespace(
        plan_log=str(tmp_path / "plan_log.jsonl"),
        planner=_Planner(note, mismatch),
        get_logger=lambda: logger,
        example_mode=False,
        _plan_lock=threading.Lock(),
    )
    for name in ("_plan", "_finish_plan", "_tag", "_log_result", "_log_plan"):
        method = getattr(RammpCuroboNode, name)
        setattr(node, name, lambda *a, m=method, **k: m(node, *a, **k))
    return node


def test_hold_reaches_the_planner(tmp_path):
    node = _node(tmp_path)
    handle = _Handle(PlanToJoints.Goal.HOLD_LEVEL)
    res = RammpCuroboNode._plan_to_joints_cb(node, handle)
    assert handle.outcome == "succeeded" and res.success
    assert node.planner.calls == [{"start": [0.0] * 7, "hold": 1}]


def test_absent_hold_is_none(tmp_path):
    node = _node(tmp_path)
    handle = _Handle()
    res = RammpCuroboNode._plan_to_joints_cb(node, handle)
    assert handle.outcome == "succeeded" and res.success
    assert node.planner.calls == [{"start": [0.0] * 7}]


@pytest.mark.parametrize("hold", [2, 3, 255])
def test_fixed_and_unknown_abort_before_planning(tmp_path, hold):
    node = _node(tmp_path)
    handle = _Handle(hold)
    res = RammpCuroboNode._plan_to_joints_cb(node, handle)
    assert handle.outcome == "aborted" and not res.success
    assert res.message.startswith("invalid constraint")
    assert node.planner.calls == []


def test_plan_log_records_hold(tmp_path):
    node = _node(tmp_path)
    RammpCuroboNode._plan_to_joints_cb(node, _Handle(PlanToJoints.Goal.HOLD_LEVEL))
    (line,) = (tmp_path / "plan_log.jsonl").read_text().splitlines()
    goal = json.loads(line)["goal"]
    assert goal["joints"] == pytest.approx(TARGET) and goal["hold"] == 1


def test_note_is_appended_to_the_message(tmp_path):
    node = _node(tmp_path, note="arm 3.0 deg, wrist 12.0 deg from the preset")
    res = RammpCuroboNode._plan_to_joints_cb(
        node, _Handle(PlanToJoints.Goal.HOLD_LEVEL)
    )
    assert "arm 3.0 deg, wrist 12.0 deg from the preset" in res.message


def test_held_mismatch_reaches_the_result(tmp_path):
    # a held plan's gap to the configuration the planner chose, passed through
    node = _node(tmp_path, mismatch=0.01)
    handle = _Handle(PlanToJoints.Goal.HOLD_LEVEL)
    res = RammpCuroboNode._plan_to_joints_cb(node, handle)
    assert res.success and res.goal_mismatch_rad == pytest.approx(0.01)
