"""Offline unit tests for Module 4 (demo_reader.py) & Module 5 (memory_tool.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

POLICY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_ROOT))

from core.demo_reader import EphemeralDemoReader
from core.memory_tool import EpisodeMemory


def test_demo_reader_ephemeral_and_sampling() -> None:
    reader = EphemeralDemoReader(official_data_root=None)
    frames = [np.full((64, 64, 3), i * 20, dtype=np.uint8) for i in range(10)]
    kfs = reader.load_keyframes_from_frames(frames, max_keyframes=4)
    assert len(kfs) == 4
    assert kfs[0].frame_index == 0 and kfs[-1].frame_index == 9
    assert kfs[0].progress_frac == 0.0 and kfs[-1].progress_frac == 1.0
    assert reader.loaded_count == 4

    # Strict reset wipes everything
    reader.reset()
    assert reader.loaded_count == 0
    assert reader.get_keyframes() == []


def test_episode_memory_isolation() -> None:
    mem = EpisodeMemory(max_events=3)
    mem.tool_dispatch("set", "stage", 1)
    mem.tool_dispatch("append_event", "obs", "saw red item first")
    mem.tool_dispatch("append_event", "obs", "saw blue item second")
    mem.tool_dispatch("append_event", "act", "picked red item")
    mem.tool_dispatch("append_event", "act", "placed red item")
    snap = mem.tool_dispatch("list")
    assert snap["kv"]["stage"] == 1
    assert len(snap["events"]) == 3  # bounded ring buffer

    # Strict reset wipes everything
    mem.tool_dispatch("set_plan", value=["grasp", "transport", "place"])
    mem.tool_dispatch("mark_step", value={"step": 0, "status": "done", "note": "grasped cleanly"})
    assert mem.snapshot()["plan"][0]["status"] == "done"
    mem.reset()
    snap2 = mem.tool_dispatch("list")
    assert snap2["plan"] == [] and snap2["kv"] == {} and snap2["events"] == []


if __name__ == "__main__":
    test_demo_reader_ephemeral_and_sampling()
    test_episode_memory_isolation()
    print("[PASS] test_demo_and_memory: all 2 test groups passed!")
