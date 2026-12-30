"""Command mode: execute user instructions on the running conveyor.

    python scripts/run_command.py "pick a blue box and place it at B" "put a gray box into the bin" --view
    python scripts/run_command.py --view                    type commands interactively, empty line to quit
    xvfb-run -a python scripts/run_command.py "pick a red box and place it at A" --camera grid --video command.mp4
"""
import argparse

from conveyor_sort.command.mode import CommandMode
from conveyor_sort.command.parser import parse_command
from conveyor_sort.perception.detectors import DETECTORS, get_detector
from conveyor_sort.sim.conveyor import ConveyorConfig
from conveyor_sort.sim.views import CHOICES, Video, show
from conveyor_sort.sim.world import World

parser = argparse.ArgumentParser()
parser.add_argument("commands", nargs="*", help='e.g. "pick a blue box and place it at B"; none: read from the keyboard')
parser.add_argument("--detector", choices=DETECTORS, default="gt", help="ground truth, HSV, YOLO, YOLO + (Mobile)SAM")
parser.add_argument("--speed", type=float, default=0.1, help="belt speed [m/s]")
parser.add_argument("--spacing", type=float, default=0.4, help="distance between boxes [m]")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--timeout", type=float, default=60.0, help="how long to wait for a feasible box [s]")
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

world = World(ConveyorConfig(speed=args.speed, spacing=args.spacing, seed=args.seed), physics=True,
              friction=args.friction)
detect = get_detector(args.detector, world)   # on BotOp images
label = f"friction {args.friction}" if args.friction is not None else ""
video = Video(world, args.video, args.camera, label) if args.video else None
if args.view:
    show(world.C, args.camera)


def on_step(world: World) -> None:
    if args.view:
        world.C.view(False, f"t = {world.time:.2f} s")
    if video:
        video.write(world.time)


def typed_commands():
    while text := input("command> ").strip():
        yield text


mode = CommandMode(world, detect, on_step)
for text in args.commands or typed_commands():
    try:
        command = parse_command(text)
    except ValueError as error:
        print(f"rejected: {error}")
        continue
    result = mode.execute(command, args.timeout)
    outcome = "done" if result.correct else f"FAILED ({result.failed_stage})"
    print(f"'{text}': {outcome}, robot {result.robot_id}, {result.time:.1f} s")
if video:
    video.close()
    print(f"saved {args.video}")
world.close()
