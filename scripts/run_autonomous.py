"""Autonomous mode: the robots sort the boxes coming down the belt.

    python scripts/run_autonomous.py --view                                   two coordinated robots
    python scripts/run_autonomous.py --mode single --view                     Robot 1 alone
    python scripts/run_autonomous.py --mode fixed --speed 0.15 --seed 3 --view
    python scripts/run_autonomous.py --scene clear-and-sort --view            a gray box blocks a red one
    python scripts/run_autonomous.py --scene covered --duration 120 --view    red / green / blue boxes, 30 % under a cover (#177)
    python scripts/run_autonomous.py --covered 0.5 --speed 0.05 --view        half the colored boxes under a cover
    python scripts/run_autonomous.py --detector yolo --duration 40 --video autonomous.mp4     (headless: xvfb-run -a ...)
    python scripts/run_autonomous.py --camera low --view                      belt-level view of the grasps
    python scripts/run_autonomous.py --friction 0.1 --camera grid --video slip.mp4    low friction: the boxes slip

Modes: single (Robot 1 sorts red / green / blue into regions A / B / C, gray boxes leave the belt), fixed (Robot 2
also removes gray boxes into the bin), coordinated (both may sort green, one robot at a time in the shared
area, clear-and-sort for a wanted box blocked by a gray one).

--camera: the viewpoint of --view and --video (sim/views.py; default side1, top is what perception sees).
"""
import argparse
import time

from conveyor_sort.coordination.covers import Uncovering
from conveyor_sort.interfaces import BoxColor
from conveyor_sort.metrics import MODES
from conveyor_sort.perception.covers import get_cover_detector
from conveyor_sort.perception.detectors import DETECTORS, get_detector
from conveyor_sort.sim.conveyor import ConveyorConfig
from conveyor_sort.sim.covers import CoverConfig, CoveredConveyor
from conveyor_sort.sim.views import CHOICES, Video, show
from conveyor_sort.sim.world import World
from conveyor_sort.sorting import run_robots

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=list(MODES), default="coordinated")
parser.add_argument("--detector", choices=DETECTORS, default="gt", help="ground truth, HSV, YOLO, YOLO + (Mobile)SAM")
parser.add_argument("--speed", type=float, default=0.1, help="belt speed [m/s]")
parser.add_argument("--spacing", type=float, default=0.6, help="distance between boxes [m]")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--duration", type=float, default=60.0, help="simulation time [s]")
parser.add_argument("--blocked-pairs", type=float, default=0.0, help="share of spawns that are a gray box right in front of a colored one")
parser.add_argument("--scene", choices=["stream", "clear-and-sort", "covered"], default="stream",
                    help="clear-and-sort: only a red box with a gray box 8 cm in front of it, belt at 0.05 m/s; "
                         "covered: a stream of red / green / blue boxes, --covered of them (default 0.3) under a cover, "
                         "belt at 0.05 m/s")
parser.add_argument("--covered", type=float, default=0.0,
                    help="covered boxes mode (#177): share of colored boxes that come under a cover (0: off)")
parser.add_argument("--friction", type=float, default=None,
                    help="PhysX friction of every contact (default 1.0); 0.05 to 0.15: boxes slip out of the fingers, "
                         "since only friction holds them")
parser.add_argument("--view", action="store_true", help="show the RAI viewer")
parser.add_argument("--video", metavar="PATH", help="save the view of --camera as an mp4")
parser.add_argument("--camera", choices=CHOICES, default="side1",
                    help="viewer / video camera beside the belt (side1: Robot 1's side, side2: Robot 2's side, end: past the "
                         "belt end, low: belt level), top (what perception sees) or grid (the four side views in one video, "
                         "slower)")
args = parser.parse_args()
if (args.covered or args.scene == "covered") and args.mode == "single":
    parser.error("covered boxes need both robots (Robot 2 lifts the covers): --mode fixed or coordinated")

if args.scene == "clear-and-sort":
    world = World(ConveyorConfig(speed=0.05, max_boxes=0), physics=True, friction=args.friction)
    world.conveyor.spawn_box(BoxColor.RED, x=-0.9, y=0.0)
    world.conveyor.spawn_box(BoxColor.GRAY, x=-0.82, y=0.0)
    args.duration = min(args.duration, 45.0)
elif args.scene == "covered":            # Robot 2 lifts the covers off, Robot 1 sorts every colored box (#177)
    colored = {color: 1.0 for color in (BoxColor.RED, BoxColor.GREEN, BoxColor.BLUE)}
    world = World(ConveyorConfig(speed=0.05, spacing=args.spacing, seed=args.seed, color_weights=colored),
                  physics=True, friction=args.friction, covers=CoverConfig(share=args.covered or 0.3))
else:
    world = World(ConveyorConfig(speed=args.speed, spacing=args.spacing, seed=args.seed, blocked_pairs=args.blocked_pairs),
                  physics=True, friction=args.friction, covers=CoverConfig(share=args.covered) if args.covered else None)
detect = get_detector(args.detector, world)   # on BotOp images
label = args.mode + (f", friction {args.friction}" if args.friction is not None else "")
video = Video(world, args.video, args.camera, label) if args.video else None
if args.view:
    show(world.C, args.camera)


def on_step(world: World) -> None:
    if args.view:
        world.C.view(False, f"{args.mode}, t = {world.time:.2f} s")
    if video:
        video.write(world.time)


roles, clear_and_sort = MODES[args.mode]
uncovering = None
if isinstance(world.conveyor, CoveredConveyor):   # covered boxes mode (#177): Robot 2 lifts the covers
    uncovering = Uncovering(world, get_cover_detector(args.detector, world))
wall = time.perf_counter()
stats = run_robots(world, detect, args.duration, roles, on_step, clear_and_sort, covers=uncovering)
wall = time.perf_counter() - wall
if video:
    video.close()
    print(f"saved {args.video}")
for e in stats.events:
    outcome = "ok" if e.correct else f"FAILED at {e.failed_stage}"
    print(f"t = {e.time:6.1f} s  robot {e.robot_id}  {e.color.value:5s} -> {e.region}: {outcome}  (planning {e.planning_time:.2f} s)")
print(f"sorted correctly: {stats.sorted_correctly}, failed: {stats.failed}, left the belt: {stats.missed}")
if len(roles) == 2:
    print(f"shared area: {stats.conflicts} conflicts, {stats.waiting_time:.1f} s waiting")
if stats.clear_and_sort:
    print(f"clear-and-sort: {sum(stats.clear_and_sort)} of {len(stats.clear_and_sort)} succeeded")
if uncovering:
    s = uncovering.stats
    print(f"covers: {s.lifted} lifted, {s.put_aside} put aside, {s.handed_over} boxes handed over to robot 1, "
          f"{s.infeasible} too late, {s.lost} lost, failures {dict(s.failures)}, "
          f"{len(s.cover_contacts)} contacts of robot 1 with a cover; real-time factor {world.time / wall:.2f}")
print(f"arms: closest approach {stats.min_arm_distance * 100:.1f} cm, {len(stats.arm_contacts)} contacts")
world.close()
