"""The demo entry points run from the command line."""
import re
import subprocess
import sys
from pathlib import Path

import cv2
import pytest

pytestmark = pytest.mark.slow   # physics scenarios in real time: nightly / on demand in CI (#97)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def run(script: str, *args: str) -> str:
    result = subprocess.run([sys.executable, str(SCRIPTS / script), *args], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout


@pytest.mark.parametrize("mode", ["single", "fixed", "coordinated"])
def test_run_autonomous(mode):
    out = run("run_autonomous.py", "--mode", mode, "--duration", "14", "--speed", "0.1", "--seed", "0", "--detector", "gt")
    # 1 box sorted within the 14 s, and the one in the arm when the run ends is finished too (#105): 1 or 2 (#146)
    sorted_boxes = int(re.search(r"sorted correctly: (\d+), failed: 0,", out).group(1))
    assert sorted_boxes in (1, 2)
    assert ("shared area" in out) == (mode != "single")


def test_run_autonomous_clear_and_sort_scene_and_video(tmp_path):
    out = run("run_autonomous.py", "--scene", "clear-and-sort")
    print(out)   # shown when the test fails: on CI "0 of 1 succeeded" came 3 times in 39 nights, never in 11 local runs
    # the demos run on physics (#96): the red box is grasped across the belt (the gray one is only in front), #101
    assert "clear-and-sort: 1 of 1 succeeded" in out and "0 contacts" in out
    video = tmp_path / "demo.mp4"
    assert f"saved {video}" in run("run_autonomous.py", "--mode", "single", "--duration", "3", "--video", str(video))
    assert video.stat().st_size > 10_000
    capture = cv2.VideoCapture(str(video))           # plays in real time: physics steps are longer than dt (the
    length = capture.get(cv2.CAP_PROP_FRAME_COUNT) / capture.get(cv2.CAP_PROP_FPS)   # frame render alone takes
    # 0.13 s), one frame per step gave a 3x too fast video. The run ends with the first step past 3 s, which on the
    # CI runner can be 0.5 s long (videos of 3.35 to 3.55 s failed a fixed 3.0 +- 0.3)
    assert 2.9 <= length <= 4.0


def test_run_command():
    out = run("run_command.py", "pick a blue box and place it at B", "pick a box", "--speed", "0.1", "--seed", "0")
    assert "'pick a blue box and place it at B': done, robot 1" in out
    assert "rejected: no box color in 'pick a box'" in out


def test_invalid_option_is_rejected():
    result = subprocess.run([sys.executable, str(SCRIPTS / "run_autonomous.py"), "--detector", "magic"], capture_output=True, text=True)
    assert result.returncode != 0 and "invalid choice" in result.stderr
