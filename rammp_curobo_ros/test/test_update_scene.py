"""UpdateScene — one client's own boxes set, moved and removed over ROS.

ROS runtime, no GPU: the planner is stubbed as in test_add_obstacles.py, so
these pin the node's side (frame check, message -> obstacle dicts, the
reply); test_planner_cpu.py pins what the planner does with them.
"""

import math

import pytest

rclpy = pytest.importorskip("rclpy", reason="ROS 2 not sourced")

from geometry_msgs.msg import Point, Pose, Quaternion, Vector3  # noqa: E402

import rammp_curobo  # noqa: E402
from rammp_curobo_interfaces.msg import SceneBox  # noqa: E402
from rammp_curobo_interfaces.srv import UpdateScene  # noqa: E402

from rammp_curobo_ros import planner_node  # noqa: E402


class _FakePlanner:
    collision_cache_obb = 60

    def __init__(self, cfg, cfg_dir, *, urdf_path=None):
        self.base_frame = "arm_mount"
        self.ee_link = "arm_tool_frame"
        self.joint_names = list(cfg.get("joint_names", []))
        self.world_name = cfg["world"]
        self._config_dir = cfg_dir
        self.calls = []
        self.world_boxes = [{}] * 7

    def world_summary(self):
        return "7 boxes: scene 5 | owners: fridge 2 (rev 4)"

    def update_scene(self, owner, boxes, remove, replace):
        self.calls.append((owner, boxes, remove, replace))
        return 4


@pytest.fixture
def node(monkeypatch, domain_id):
    # no config: example mode, the example's own model, no model wait
    monkeypatch.setattr(rammp_curobo, "CuRoboPlanner", _FakePlanner)
    rclpy.init(args=[], domain_id=domain_id)
    n = planner_node.RammpCuroboNode()
    yield n
    n.destroy_node()
    rclpy.shutdown()


def _box(name, xyz=(0.5, 0.0, 0.3), q=(0.0, 0.0, 0.0, 1.0), dims=(0.1, 0.2, 0.3)):
    return SceneBox(
        name=name,
        pose=Pose(
            position=Point(x=xyz[0], y=xyz[1], z=xyz[2]),
            orientation=Quaternion(x=q[0], y=q[1], z=q[2], w=q[3]),
        ),
        dims=Vector3(x=dims[0], y=dims[1], z=dims[2]),
    )


def _call(node, **request):
    request.setdefault("owner", "fridge")
    request.setdefault("frame_id", "arm_mount")
    return node._update_scene_cb(UpdateScene.Request(**request), UpdateScene.Response())


def test_the_service_is_advertised(node):
    services = dict(node.get_service_names_and_types())
    assert services["/rammp_curobo/update_scene"] == [
        "rammp_curobo_interfaces/srv/UpdateScene"
    ]


def test_a_request_reaches_the_planner_whole_and_the_reply_says_what_it_made(node):
    s = math.sqrt(0.5)
    resp = _call(
        node,
        replace=True,
        boxes=[_box("body"), _box("door", q=(0.0, 0.0, s, s))],
    )
    assert resp.success, resp.message
    assert (resp.revision, resp.world_boxes, resp.world_capacity) == (4, 7, 60)
    assert resp.message == (
        "fridge at revision 4 (7 boxes: scene 5 | owners: fridge 2 (rev 4); "
        "7 of 60) (example robot)"
    )
    ((owner, boxes, remove, replace),) = node.planner.calls
    assert (owner, remove, replace) == ("fridge", [], True)
    body, door = boxes
    assert body["name"] == "body"
    assert body["position"] == pytest.approx([0.5, 0.0, 0.3])
    assert body["dims"] == pytest.approx([0.1, 0.2, 0.3])
    assert door["rpy_deg"] == pytest.approx([0, 0, 90])


def test_a_move_and_a_remove_are_one_call_to_the_planner(node):
    resp = _call(node, boxes=[_box("door", xyz=(0.6, 0.1, 0.3))], remove=["handle"])
    assert resp.success, resp.message
    ((owner, boxes, remove, replace),) = node.planner.calls
    assert (owner, remove, replace) == ("fridge", ["handle"], False)
    assert boxes[0]["position"] == pytest.approx([0.6, 0.1, 0.3])


def test_another_frame_is_refused_before_the_planner(node):
    resp = _call(node, frame_id="base_link", replace=True, boxes=[_box("door")])
    assert not resp.success
    assert "base_link" in resp.message and "arm_mount" in resp.message
    assert not node.planner.calls
    assert (resp.revision, resp.world_boxes, resp.world_capacity) == (0, 0, 0)


def test_a_zero_quaternion_is_refused_whole(node):
    resp = _call(
        node, replace=True, boxes=[_box("a"), _box("bad", q=(0.0, 0.0, 0.0, 0.0))]
    )
    assert not resp.success and "unit quaternion" in resp.message
    assert not node.planner.calls


def test_a_planner_refusal_is_the_reply(node):
    def refuse(owner, boxes, remove, replace):
        raise ValueError("owner 'fridge' has no box named 'door'")

    node.planner.update_scene = refuse
    resp = _call(node, boxes=[_box("door")])
    assert not resp.success and "no box named 'door'" in resp.message


def test_it_waits_for_a_plan_in_flight(node):
    # under the plan lock, as set_world is: never a world swapped under a plan
    assert node._plan_lock.acquire(blocking=False)
    try:
        import threading

        done = []
        t = threading.Thread(
            target=lambda: done.append(_call(node, replace=True, boxes=[_box("a")]))
        )
        t.start()
        t.join(0.2)
        assert t.is_alive() and not node.planner.calls
    finally:
        node._plan_lock.release()
    t.join(5)
    assert done and done[0].success
