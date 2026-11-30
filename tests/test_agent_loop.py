"""Offline end-to-end unit test for Module 6: core/agent_loop.py (mock VLM + mock sim)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

POLICY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY_ROOT))

from core.agent_loop import KeyposeAgentLoop
from core.demo_reader import EphemeralDemoReader
from core.memory_tool import EpisodeMemory
from core.motion_executor import KeyposeMotionExecutor
from core.vision_tools import VisionToolkit
from tests.test_motion_executor import MockPlanner, MockSim


def test_agent_loop_end_to_end_and_reset_isolation() -> None:
    sim = MockSim()
    executor = KeyposeMotionExecutor(MockPlanner())
    vision = VisionToolkit(vlm_point_fn=lambda im, pr: '{"point": [500, 500]}')
    demo_reader = EphemeralDemoReader()
    memory = EpisodeMemory()

    # Deterministic scripted mock VLM exercising memory -> locate_3d -> execute_keyposes
    turn_idx = [0]

    def mock_chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        turn_idx[0] += 1
        t = turn_idx[0]
        if t == 1:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_1",
                        "type": "function",
                        "function": {
                            "name": "episode_memory",
                            "arguments": json.dumps({"op": "set", "key": "phase", "value": "approach"}),
                        },
                    },
                    {
                        "id": "tc_2",
                        "type": "function",
                        "function": {
                            "name": "locate_3d",
                            "arguments": json.dumps({"query": "target item"}),
                        },
                    },
                ],
            }
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc_3",
                    "type": "function",
                    "function": {
                        "name": "execute_keyposes",
                        "arguments": json.dumps({
                            "keyposes": [
                                {"left": {"x": -0.15, "y": -0.15, "z": 0.85, "yaw_deg": 30.0}, "mode": "joint"},
                                {"left": {"z": 0.80}, "left_gripper": 0.0, "mode": "cartesian", "speed": "slow", "gripper_dwell_steps": 4},
                            ]
                        }),
                    },
                }
            ],
        }

    obs0 = sim.obs()
    obs0["vision"] = {"cam_head": {"color": np.zeros((120, 160, 3), dtype=np.uint8)}}
    obs0["extra_info"] = {"detailed_instruction": "Pick up the target item."}

    done_flag = [False]

    def step_fn(act: dict[str, Any]) -> dict[str, Any]:
        o = sim.step(act)
        o["vision"] = obs0["vision"]
        if sim.steps >= 12:
            done_flag[0] = True
        return o

    loop = KeyposeAgentLoop(executor, vision, demo_reader, memory, chat_fn=mock_chat)
    res = loop.run_episode(obs0, step_fn, lambda: done_flag[0], max_agent_turns=5)
    assert res["turns"] == 2
    assert res["tool_calls"] == 3
    assert res["total_env_steps"] >= 12
    assert memory.get("phase")["value"] == "approach"

    # Mandatory reset isolation check
    loop.reset()
    assert memory.snapshot() == {"plan": [], "kv": {}, "events": []}
    assert demo_reader.loaded_count == 0


def test_state_centric_context_compiler_and_visual_overlay() -> None:
    """Verifies locate_3d overlay attachment, older-turn compression, stale-coord tag, and bounded image count."""
    sim = MockSim()
    executor = KeyposeMotionExecutor(MockPlanner())
    vision = VisionToolkit(vlm_point_fn=lambda im, pr: '{"point": [500, 500]}')
    demo_reader = EphemeralDemoReader()
    memory = EpisodeMemory()

    seen_payloads: list[list[dict[str, Any]]] = []
    turn_idx = [0]

    def mock_chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        seen_payloads.append(messages)
        turn_idx[0] += 1
        t = turn_idx[0]
        if t == 1:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "tc_1", "type": "function", "function": {"name": "locate_3d", "arguments": '{"query": "cup"}'}},
                ],
            }
        if t == 2:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_2",
                        "type": "function",
                        "function": {
                            "name": "execute_keyposes",
                            "arguments": json.dumps({"keyposes": [{"left": {"x": -0.15, "y": -0.15, "z": 0.85}}]}),
                        },
                    }
                ],
            }
        if t == 3:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "tc_3", "type": "function", "function": {"name": "observe", "arguments": "{}"}},
                ],
            }
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "tc_4", "type": "function", "function": {"name": "observe", "arguments": "{}"}},
            ],
        }

    obs0 = sim.obs()
    obs0["vision"] = {"cam_head": {"color": np.zeros((120, 160, 3), dtype=np.uint8)}}
    obs0["extra_info"] = {"detailed_instruction": "Move the cup."}

    def step_fn(act: dict[str, Any]) -> dict[str, Any]:
        o = sim.step(act)
        o["vision"] = obs0["vision"]
        return o

    loop = KeyposeAgentLoop(executor, vision, demo_reader, memory, chat_fn=mock_chat)
    res = loop.run_episode(obs0, step_fn, lambda: False, max_agent_turns=4)
    assert res["turns"] == 4
    # Turn 2 must receive the MOKA locate_3d_overlay image
    turn2_texts = [
        b.get("text", "")
        for m in seen_payloads[1]
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if b.get("type") == "text"
    ]
    assert any("locate_3d_overlay" in txt for txt in turn2_texts), turn2_texts

    # Turn 3 (right after execute_keyposes) must receive 1 prev_cam_head before/after frame
    turn3_texts = [
        b.get("text", "")
        for m in seen_payloads[2]
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if b.get("type") == "text"
    ]
    assert any("prev_cam_head" in txt for txt in turn3_texts), turn3_texts

    # Turn 4 (after keep_recent_turns=2) must compress Turn 1 and mark its locate_3d STALE after Turn 2 motion
    turn4_anchor = str(seen_payloads[3][1]["content"][0]["text"])
    assert "Compressed Earlier Turns" in turn4_anchor and "STALE after later motion" in turn4_anchor, turn4_anchor
    # Image count on Turn 4 must stay tightly bounded (<= 2 images for 1-camera mock)
    turn4_img_count = sum(
        1
        for m in seen_payloads[3]
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if b.get("type") == "image_url"
    )
    assert turn4_img_count <= 2, turn4_img_count


if __name__ == "__main__":
    test_agent_loop_end_to_end_and_reset_isolation()
    test_state_centric_context_compiler_and_visual_overlay()
    print("[PASS] test_agent_loop: end-to-end, context compiler & visual overlay passed!")
