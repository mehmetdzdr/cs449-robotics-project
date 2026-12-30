"""Demo cameras beside the belt (sim/views.py): they see a box on the belt and lifted above it, and do not appear in
the images perception uses."""
import numpy as np
import pytest
import robotic as ry

from conveyor_sort.interfaces import BoxColor
from conveyor_sort.sim.scene import TOP_CAMERA, load_scene
from conveyor_sort.sim.views import CHOICES, SIZE, VIEWS, Renderer
from conveyor_sort.sim.world import World

LIFT = 0.10   # the lift after a grasp [m]


def _pixels(C: ry.Config, camera: str, frame: str) -> int:
    view = ry.CameraView(C)
    view.setCamera(C.getFrame(camera))
    view.computeImageAndDepth(C)
    return int((view.computeSegmentationID() == C.getFrame(frame).ID).sum())


# pick positions along the belt (centre line) of the robots each view is meant for (allocation.PICK_X: Robot 1
# x <= 0.15, Robot 2 x >= -0.15)
@pytest.mark.parametrize("view, x", [("side1", -0.55), ("side1", 0.1), ("side2", -0.1), ("side2", 0.55),
                                     ("end", -0.5), ("end", 0.5), ("low", -0.55), ("low", 0.0)])
def test_view_sees_box_on_belt_and_lifted(view, x):
    world = World()
    box = world.conveyor.spawn_box(BoxColor.RED, x=x, y=0.0)
    on_belt = _pixels(world.C, VIEWS[view], box)
    frame = world.C.getFrame(box)
    frame.setPosition(frame.getPosition() + np.array([0.0, 0.0, LIFT]))
    lifted = _pixels(world.C, VIEWS[view], box)
    assert on_belt > 300 and lifted > 300, (on_belt, lifted)   # a 6 cm box is about 25 to 35 px wide in these views


def test_demo_cameras_are_not_in_the_top_camera_image():
    C = load_scene()
    view = ry.CameraView(C)
    view.setCamera(C.getFrame(TOP_CAMERA))
    view.computeImageAndDepth(C)
    ids = set(np.unique(view.computeSegmentationID()))
    assert not ids & {C.getFrame(name).ID for name in VIEWS.values() if name != TOP_CAMERA}


@pytest.mark.parametrize("view", CHOICES)
def test_renderer_image_size(view):
    image = Renderer(load_scene(), view).render("t = 0.0 s")
    assert image.shape == (SIZE[1], SIZE[0], 3)
