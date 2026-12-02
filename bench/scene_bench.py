"""What a scene costs to send: a world file through update_world (what
~/set_world does) against the same boxes through update_scene (what
~/update_scene does), and whether the two worlds plan alike.

    python3 bench/scene_bench.py --config <robot>/curobo/planner.yaml \
        --urdf <robot>.urdf --world <scene>.yaml --start 0.47 -2.0 3.12 -2.18 0.06 -1.18 1.28

`--world` is a scene file the planner would be pushed (its obstacles become
the owner's boxes; its layers must be the boot world's, so that both worlds
hold the same boxes). Library calls only: a service call adds its transport
and the client's own work on top of both. Needs a GPU; not shipped.
"""

import argparse
import statistics
import tempfile
import time

import numpy as np
import yaml

from rammp_curobo import CuRoboPlanner
from rammp_curobo.robot_config import load_robot_spec
from rammp_curobo.urdf_model import prepare_urdf, write_urdf


def _ms(fn, sync, reps):
    out = []
    for i in range(reps):
        sync()
        t0 = time.perf_counter()
        fn(i)
        sync()
        out.append(1e3 * (time.perf_counter() - t0))
    return "%8.3f ms median  %8.3f p95  %8.3f max" % (
        statistics.median(out),
        float(np.percentile(out, 95)),
        max(out),
    )


def _geometry(planner, owner):
    """The world's boxes without their names' owner: {name: (dims, pose)}."""
    return {
        b["name"].removeprefix(owner + "/"): (b["dims"], b["pose"])
        for b in planner.world_boxes
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--world", required=True)
    ap.add_argument("--start", type=float, nargs="+", required=True)
    ap.add_argument("--move", default="door", help="the box a pose update moves")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--plans", type=int, default=5, help="goals")
    ap.add_argument("--plan-reps", type=int, default=5)
    ap.add_argument("--states", type=int, default=4000)
    args = ap.parse_args()

    import torch

    cfg = yaml.safe_load(open(args.config))
    spec = load_robot_spec(args.config.rsplit("/", 1)[0] + "/" + cfg["robot"])
    with tempfile.TemporaryDirectory() as tmp:
        urdf = write_urdf(prepare_urdf(open(args.urdf).read(), spec), tmp)
        p = CuRoboPlanner.from_config(args.config, urdf_path=urdf)
    sync = torch.cuda.synchronize
    scene = yaml.safe_load(open(args.world))
    boxes = scene["obstacles"]
    door = next(b for b in boxes if b["name"] == args.move)

    def swung(i):  # the door a little further round each call
        rpy = list(door.get("rpy_deg", [0, 0, 0]))
        return dict(door, rpy_deg=[rpy[0], rpy[1], rpy[2] + 0.5 * (i % 40)])

    print("boot world:   ", p.world_summary())
    p.update_world(args.world)
    print("file world:   ", p.world_summary())
    by_file = _geometry(p, "bench")
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        print(
            "client: write the YAML        ",
            _ms(lambda i: (f.seek(0), yaml.safe_dump(scene, f), f.flush()), sync, 50),
        )
    print(
        "update_world(file)            ",
        _ms(lambda i: p.update_world(args.world), sync, args.reps),
    )
    p.reset()
    p.update_scene("bench", boxes, replace=True)
    print("owned world:  ", p.world_summary())
    same = _geometry(p, "bench") == by_file
    print("same boxes, dims and poses as the file world:", same)
    print(
        "update_scene replace, %2d boxes" % len(boxes),
        _ms(lambda i: p.update_scene("bench", boxes, replace=True), sync, args.reps),
    )
    print(
        "update_scene move 1 box       ",
        _ms(lambda i: p.update_scene("bench", [swung(i)]), sync, args.reps),
    )
    other = next(b for b in boxes if b["name"] != args.move)

    def move_and_remove(i):
        p.update_scene("bench", [swung(i)], remove=[other["name"]])
        p.update_scene("bench", boxes, replace=True)

    print("  move 1 + remove 1, + replace", _ms(move_and_remove, sync, args.reps))
    print("GPU memory, peak: %d MiB" % (torch.cuda.max_memory_allocated() // 2**20))

    # 1. cuRobo's own verdict on the same random states in both worlds
    lo, hi = p.joint_limits()["position"]
    qs = np.random.default_rng(0).uniform(lo, hi, size=(args.states, len(lo)))
    start = list(args.start)
    pos, quat = p.fk(start)
    goals = [("joints", [start[0] + 0.4] + start[1:])]
    for k in range(args.plans - 1):
        goals.append(("pose", [pos[0] + 0.05 * k, pos[1] - 0.08, pos[2] + 0.04 * k]))

    def plan_all():
        """Each goal's trajectory on 200 steps of its own duration, or None."""
        out = []
        for kind, goal in goals:
            if kind == "joints":
                res = p.plan_to_joints(goal, start)
            else:
                res = p.plan_to_pose(goal, quat, start)
            if not res.success:
                out.append(None)
                continue
            q = res.joint_traj.positions
            at = np.linspace(0, len(q) - 1, 200)
            out.append(
                np.stack(
                    [
                        np.interp(at, np.arange(len(q)), q[:, k])
                        for k in range(q.shape[1])
                    ]
                )
            )
        return out

    def differ(a, b):
        return [
            float("nan") if x is None or y is None else float(np.abs(x - y).max())
            for x, y in zip(a, b)
        ]

    def in_file_world():
        p.update_scene("bench", replace=True)
        p.update_world(args.world)

    def in_owned_world():
        p.reset()
        p.update_scene("bench", boxes, replace=True)

    in_file_world()
    assert p.check_state_valid(start)[0], "start is not valid in the file world"
    feasible_file = p._feasible(qs)
    file_plans = [plan_all() for _ in range(args.plan_reps)]
    in_owned_world()
    feasible_owned = p._feasible(qs)
    owned_plans = [plan_all() for _ in range(args.plan_reps)]
    print(
        "collision check of %d random states: %d feasible in the file world, "
        "%d in the owned world, %d states judged differently"
        % (
            len(qs),
            feasible_file.sum(),
            feasible_owned.sum(),
            (feasible_file != feasible_owned).sum(),
        )
    )
    # 2. the same requests planned in both: a GPU solve is not bit-for-bit
    # repeatable, so the measure is the spread between worlds against the
    # spread of one world planned again
    n = len(goals)
    print(
        "plans succeeding, of %d goals x %d reps: file world %d, owned world %d"
        % (
            n,
            args.plan_reps,
            sum(t is not None for run in file_plans for t in run),
            sum(t is not None for run in owned_plans for t in run),
        )
    )
    again = np.array(
        [differ(a, b) for i, a in enumerate(file_plans) for b in file_plans[i + 1 :]]
    )
    across = np.array([differ(a, b) for a in file_plans for b in owned_plans])
    print(
        "max |dq| per goal, file world vs itself (rad):  ",
        np.round(again.max(axis=0), 4).tolist(),
    )
    print(
        "max |dq| per goal, file world vs owned (rad):   ",
        np.round(across.max(axis=0), 4).tolist(),
    )
    print(
        "median |dq| per goal, file vs itself (rad):     ",
        np.round(np.median(again, axis=0), 4).tolist(),
    )
    print(
        "median |dq| per goal, file vs owned (rad):      ",
        np.round(np.median(across, axis=0), 4).tolist(),
    )


if __name__ == "__main__":
    main()
