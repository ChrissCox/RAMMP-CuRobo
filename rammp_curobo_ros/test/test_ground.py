"""The node's ground check before a plan — no ROS graph, no GPU.

With the planner config's `ground`, every plan first looks up arm_mount <-
the ground frame and moves the floor there; a missing transform or a tilted
ground refuses the plan instead of planning against a floor in the wrong
place.
"""

import math
import types

import pytest

try:
    from rammp_curobo_ros.planner_node import RammpCuroboNode
except ImportError:  # pragma: no cover
    pytest.skip(
        "ROS message packages not on PYTHONPATH (source ROS 2 first)",
        allow_module_level=True,
    )


class _Planner:
    base_frame = "arm_mount"

    def __init__(self, frame="base_footprint"):
        self.ground_frame = frame
        self.grounds = []

    def set_ground(self, z):
        self.grounds.append(z)
        return True


def _node(planner, lookup):
    tf = types.SimpleNamespace(lookup_transform=lookup)
    log = types.SimpleNamespace(info=lambda msg: None)
    return types.SimpleNamespace(planner=planner, _tf_buffer=tf, get_logger=lambda: log)


def _transform(z, pitch_deg=0.0):
    h = math.radians(pitch_deg) / 2
    return types.SimpleNamespace(
        transform=types.SimpleNamespace(
            translation=types.SimpleNamespace(x=0.6, y=-0.28, z=z),
            rotation=types.SimpleNamespace(x=0.0, y=math.sin(h), z=0.0, w=math.cos(h)),
        )
    )


def test_without_a_ground_nothing_is_looked_up():
    def lookup(*_):
        raise AssertionError("looked up TF without a ground")

    assert RammpCuroboNode._follow_ground(_node(_Planner(frame=None), lookup)) is None


def test_the_floor_goes_where_tf_puts_the_ground():
    planner = _Planner()
    seen = []

    def lookup(target, source, _time):
        seen.append((target, source))
        return _transform(-0.62)

    assert RammpCuroboNode._follow_ground(_node(planner, lookup)) is None
    assert seen == [("arm_mount", "base_footprint")]
    assert planner.grounds == [pytest.approx(-0.62)]


def test_no_transform_refuses_the_plan():
    def lookup(*_):
        raise RuntimeError('"base_footprint" passed to lookupTransform does not exist')

    planner = _Planner()
    why = RammpCuroboNode._follow_ground(_node(planner, lookup))
    assert "no ground" in why and "base_footprint" in why
    assert planner.grounds == []


def test_a_tilted_ground_refuses_the_plan():
    planner = _Planner()
    why = RammpCuroboNode._follow_ground(
        _node(planner, lambda *_: _transform(-0.62, pitch_deg=5.0))
    )
    assert "tilted 5.0 deg" in why
    assert planner.grounds == []


def test_a_ground_the_planner_refuses_refuses_the_plan():
    planner = _Planner()

    def refuse(z):
        raise ValueError("layer box floor/floor intrudes 12.0 mm")

    planner.set_ground = refuse
    why = RammpCuroboNode._follow_ground(_node(planner, lambda *_: _transform(0.0)))
    assert "refused" in why and "intrudes" in why
