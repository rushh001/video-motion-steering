"""Reading VBench output and mapping videos back to sweep keys. CPU only; VBench itself is not needed."""
from pathlib import Path

import pytest

from steer.vbench_eval import key_of, per_video


def test_key_round_trips_the_sweep_file_name():
    key = "eval_speed_10|s0|add|per_step|b15-19|w0.10-0.30|a+2.00"
    assert key_of(Path(key.replace("|", "__") + ".mp4")) == key


def test_per_video_scores_and_unexpected_format():
    res = [0.9, [{"video_path": "/tmp/b/x__y.mp4", "video_results": 0.8}, {"video_path": "z.mp4", "video_results": 1}]]
    assert per_video(res) == {"x__y.mp4": 0.8, "z.mp4": 1.0}
    with pytest.raises(ValueError):
        per_video(0.9)
