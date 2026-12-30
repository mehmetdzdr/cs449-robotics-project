"""Run the conveyor without robots: boxes spawn, travel along the belt and fall off the end.

Examples:
    python scripts/run_conveyor.py --view
    xvfb-run -a python scripts/run_conveyor.py --duration 20 --video conveyor.mp4   (headless)
"""
import argparse

from conveyor_sort.sim.conveyor import ConveyorConfig
from conveyor_sort.sim.views import CHOICES, Video, show
from conveyor_sort.sim.world import World

parser = argparse.ArgumentParser()
parser.add_argument("--duration", type=float, default=30.0, help="simulation time [s]")
parser.add_argument("--speed", type=float, default=0.1, help="belt speed [m/s]")
parser.add_argument("--spacing", type=float, default=0.3, help="distance between boxes [m]")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--view", action="store_true", help="show the RAI viewer")
parser.add_argument("--video", metavar="PATH", help="save the view of --camera as an mp4")
parser.add_argument("--camera", choices=CHOICES, default="side1",
                    help="viewer / video camera beside the belt (side1: Robot 1's side, side2: Robot 2's side, end: past the "
                         "belt end, low: belt level), top (what perception sees) or grid (the four side views in one video, "
                         "slower)")
args = parser.parse_args()

world = World(ConveyorConfig(speed=args.speed, spacing=args.spacing, seed=args.seed), physics=True)
video = Video(world, args.video, args.camera) if args.video else None
if args.view:
    show(world.C, args.camera)

def on_step(world: World) -> None:
    if args.view:
        world.C.view(False, f"t = {world.time:.2f} s")
    if video:
        video.write(world.time)


world.run(args.duration, on_step)
if video:
    video.close()
    print(f"saved {args.video}")
print(f"t = {world.time:.1f} s, boxes on belt: {len(world.conveyor.on_belt())}, missed: {world.conveyor.missed}")
world.close()
