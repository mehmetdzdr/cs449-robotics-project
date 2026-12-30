"""Show the scene in the RAI viewer, or save a camera image with --save PATH (works headless).

    python scripts/view_scene.py --camera side1
    xvfb-run -a python scripts/view_scene.py --camera grid --save views.png
"""
import argparse

import cv2

from conveyor_sort.sim.scene import load_scene
from conveyor_sort.sim.views import CHOICES, Renderer, show

parser = argparse.ArgumentParser()
parser.add_argument("--camera", choices=CHOICES, default="top", help="see sim/views.py")
parser.add_argument("--save", metavar="PATH", help="write the camera image instead of opening the viewer")
args = parser.parse_args()

C = load_scene()
if args.save:
    cv2.imwrite(args.save, Renderer(C, args.camera).render())
    print(f"saved {args.save}")
else:
    show(C, args.camera)
    C.view(True)
