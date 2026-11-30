"""XPolicyLab ModelTemplate server stub for Keypose Agent.

Keypose Agent executes its VLM tool-calling loop with local robot-only CuRobo
planning in `deploy.py`, keeping this ModelTemplate compliant with XPolicyLab's
WebSocket server harness and `EVAL_ENV_TYPE=debug` checks.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from XPolicyLab.model_template import ModelTemplate


class Model(ModelTemplate):
    def __init__(self, deploy_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.deploy_cfg = deploy_cfg
        self._last_obs: dict[str, Any] | None = None

    def reset(self) -> None:
        self._last_obs = None

    def update_obs(self, obs: dict[str, Any]) -> None:
        self._last_obs = obs

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        if obs_list:
            self._last_obs = obs_list[0]

    def get_action(self) -> list[dict[str, Any]]:
        if self._last_obs is None:
            return []
        st = self._last_obs.get("state", {})
        return [
            {
                "left_arm_joint_state": np.asarray(st.get("left_arm_joint_state", [0.0] * 6), dtype=np.float32).tolist(),
                "right_arm_joint_state": np.asarray(st.get("right_arm_joint_state", [0.0] * 6), dtype=np.float32).tolist(),
                "left_ee_joint_state": np.asarray(st.get("left_ee_joint_state", [1.0]), dtype=np.float32).tolist(),
                "right_ee_joint_state": np.asarray(st.get("right_ee_joint_state", [1.0]), dtype=np.float32).tolist(),
            }
        ]

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[list[dict[str, Any]]]:
        n = len(env_idx_list) if env_idx_list else 1
        return [self.get_action() for _ in range(n)]
