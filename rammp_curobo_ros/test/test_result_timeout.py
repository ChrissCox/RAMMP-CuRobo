"""A plan request costs the same however many goals came before it (#78).

rclpy's action servers keep a finished goal for `result_timeout`, 900 s by
default, and every request slows with the goals kept: a node that had served
a few hundred plans answered each one several times slower. ROS runtime, no
GPU: the planner is stubbed, and real goals go through a real action client.
"""

import statistics
import threading
import time

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy", reason="ROS 2 not sourced")

from rclpy.action import ActionClient  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402

import rammp_curobo  # noqa: E402
from rammp_curobo.types import PlanResult, Trajectory  # noqa: E402
from rammp_curobo_interfaces.action import PlanToJoints  # noqa: E402

from rammp_curobo_ros import planner_node  # noqa: E402

JOINTS = ["arm_joint_%d" % i for i in range(1, 8)]


class _FakePlanner:
    def __init__(self, cfg, cfg_dir, *, urdf_path=None):
        self.base_frame = "arm_mount"
        self.ee_link = "arm_tool_frame"
        self.joint_names = JOINTS
        self.world_name = cfg["world"]
        self._config_dir = cfg_dir

    def world_summary(self):
        return "0 boxes"

    def plan_to_joints(self, target, start):
        zeros = np.zeros((50, 7))
        traj = Trajectory(JOINTS, zeros, zeros, None, 0.02, frame_id="arm_mount")
        return PlanResult(True, traj, 0.0, None)


@pytest.fixture
def served(monkeypatch, domain_id):
    """(node, call): the planner node spinning, and `call()` plans once
    through an action client and returns the request's time in ms."""
    monkeypatch.setattr(rammp_curobo, "CuRoboPlanner", _FakePlanner)
    rclpy.init(args=[], domain_id=domain_id)
    node = planner_node.RammpCuroboNode()
    node.get_logger().set_level(rclpy.logging.LoggingSeverity.WARN)
    client_node = rclpy.create_node("result_timeout_client")
    executor = MultiThreadedExecutor(4)
    executor.add_node(node)
    executor.add_node(client_node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    client = ActionClient(client_node, PlanToJoints, "/rammp_curobo/plan_to_joints")
    assert client.wait_for_server(10)
    goal = PlanToJoints.Goal(target_joints=[0.0] * 7, start_joints=[0.0] * 7)

    def call():
        results = []
        done = threading.Event()

        def accepted(future):
            result = future.result().get_result_async()
            result.add_done_callback(lambda f: (results.append(f.result()), done.set()))

        t0 = time.perf_counter()
        client.send_goal_async(goal).add_done_callback(accepted)
        assert done.wait(30), "no result"
        assert results[0].result.success, results[0].result.message
        return 1e3 * (time.perf_counter() - t0)

    yield node, call
    executor.shutdown()
    spin.join(5)
    client_node.destroy_node()
    node.destroy_node()
    rclpy.shutdown()


def test_every_action_server_is_built_with_the_result_timeout(monkeypatch, domain_id):
    built = {}

    class Recorder(planner_node.ActionServer):
        def __init__(self, node, action_type, name, *args, **kwargs):
            built[name] = kwargs.get("result_timeout")
            super().__init__(node, action_type, name, *args, **kwargs)

    monkeypatch.setattr(planner_node, "ActionServer", Recorder)
    monkeypatch.setattr(rammp_curobo, "CuRoboPlanner", _FakePlanner)
    rclpy.init(args=[], domain_id=domain_id)
    node = planner_node.RammpCuroboNode()
    try:
        # 10 s: long after any client has asked, and few enough goals kept
        assert planner_node.RESULT_TIMEOUT_S == 10
        assert built == {
            "~/plan_to_pose": 10,
            "~/plan_to_joints": 10,
            "~/blend": 10,
        }
    finally:
        node.destroy_node()
        rclpy.shutdown()


@pytest.fixture
def short_timeout(monkeypatch):
    # the shipped 10 s, shortened so that the test does not wait it out
    monkeypatch.setattr(planner_node, "RESULT_TIMEOUT_S", 1)


def test_a_request_is_no_slower_after_hundreds_of_goals(short_timeout, served):
    _node, call = served
    for _ in range(20):
        call()  # the first requests pay for discovery and imports
    early = statistics.median(call() for _ in range(40))
    for _ in range(600):
        call()
    time.sleep(2.0)  # past the timeout: nothing of the 600 is kept
    late = statistics.median(call() for _ in range(40))
    # kept for rclpy's 900 s, 600 goals more than double a request here
    # (3.4 -> 13 ms, measured); 1.5 leaves room for a busy machine
    assert late < 1.5 * early, "%.2f ms early, %.2f ms after 600 goals" % (early, late)
