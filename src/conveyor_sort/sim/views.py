"""Demo views (`--camera` of the run_*.py scripts): the RAI viewer and the mp4 from cameras beside the belt.

The top camera is what perception uses, but from above a friction grasp cannot be told from an attachment. From the
side cameras of assets/scene.g the fingers closing on the box and the box rising with them (or slipping out, with a
low `--friction`) are visible.
"""
import cv2
import numpy as np
import robotic as ry

from conveyor_sort.sim.scene import TOP_CAMERA

VIEWS = {"side1": "cameraSide1", "side2": "cameraSide2", "end": "cameraEnd", "low": "cameraLow", "top": TOP_CAMERA}
GRID = ("side1", "side2", "end", "low")   # --camera grid: these four in a 2 x 2 grid
CHOICES = [*VIEWS, "grid"]
SIZE = (1280, 720)   # image (width, height); every camera renders this size


def show(C: ry.Config, view: str) -> None:
    """Open the RAI viewer looking through the camera of `view` (grid: side1); the mouse still moves it."""
    C.view(False)
    C.get_viewer().setCamera(C.getFrame(VIEWS[GRID[0] if view == "grid" else view]))


class Renderer:
    """BGR images of the current state of C as seen by `view`: one camera, or the grid with each view's name."""

    def __init__(self, C: ry.Config, view: str):
        self.C = C
        self.names = GRID if view == "grid" else (view,)
        self._views: list[ry.CameraView] = []
        self._frame_names: list[str] = []

    def render(self, text: str = "") -> np.ndarray:
        names = self.C.getFrameNames()
        if names != self._frame_names:   # CameraView renders stale colors after frames were added or removed
            self._views = []
            for name in self.names:
                view = ry.CameraView(self.C)
                view.setCamera(self.C.getFrame(VIEWS[name]))
                self._views.append(view)
            self._frame_names = names
        images = [cv2.cvtColor(view.computeImageAndDepth(self.C)[0], cv2.COLOR_RGB2BGR) for view in self._views]
        if len(images) == 1:
            image = images[0]
        else:
            half = (SIZE[0] // 2, SIZE[1] // 2)
            tiles = [cv2.resize(image, half, interpolation=cv2.INTER_AREA) for image in images]
            for tile, name in zip(tiles, self.names):
                cv2.putText(tile, name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            image = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        if text:
            cv2.putText(image, text, (10, SIZE[1] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        return image


class Video:
    """mp4 of the synced state as seen by `view`, one frame per `world.dt` of simulation time."""

    def __init__(self, world, path: str, view: str, label: str = ""):
        self.dt = world.dt
        self.label = label
        self.renderer = Renderer(world.C, view)
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), round(1 / world.dt), SIZE)
        self.frames = 0                 # video frames written so far

    def write(self, time: float) -> None:
        frame = self.renderer.render(f"t = {time:.1f} s  {self.label}")
        due = round(time / self.dt)          # physics steps are longer than dt: repeat the frame so
        for _ in range(due - self.frames):    # that the video plays in real time
            self.writer.write(frame)
        self.frames = max(self.frames, due)

    def close(self) -> None:
        self.writer.release()
