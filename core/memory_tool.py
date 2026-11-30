"""Module 5: Ephemeral Per-Episode Working Memory (Scratchpad).

Strictly complies with RoboDojo Agent Track Rules (Denylist E):
  - Holds structured key-value state and an ordered event log ONLY for the current episode.
  - Never persists to disk; `reset()` wipes all state to an identical blank slate.
"""
from __future__ import annotations

from typing import Any


class EpisodeMemory:
    """In-memory-only working scratchpad for long-horizon progress and memory tasks."""

    def __init__(self, max_events: int = 64) -> None:
        self._max_events = int(max_events)
        self._kv: dict[str, Any] = {}
        self._events: list[dict[str, Any]] = []
        self._plan: list[dict[str, Any]] = []

    def reset(self) -> None:
        """Mandatory per-episode cleanup: completely clears all memory."""
        self._kv.clear()
        self._events.clear()
        self._plan.clear()

    def set_plan(self, subgoals: list[str]) -> dict[str, Any]:
        """Sets an ordered subgoal checklist for the current episode."""
        self._plan = [{"step": i, "desc": str(s), "status": "pending", "note": ""} for i, s in enumerate(subgoals)]
        return {"ok": True, "plan": list(self._plan)}

    def mark_step(self, step_idx: int, status: str, note: str = "") -> dict[str, Any]:
        """Marks a subgoal step as 'in_progress', 'done', or 'failed'."""
        if not (0 <= int(step_idx) < len(self._plan)):
            return {"ok": False, "error": f"step_idx {step_idx} out of range (len={len(self._plan)})"}
        self._plan[int(step_idx)]["status"] = str(status)
        self._plan[int(step_idx)]["note"] = str(note)
        return {"ok": True, "updated": dict(self._plan[int(step_idx)])}

    def set(self, key: str, value: Any) -> dict[str, Any]:
        self._kv[str(key)] = value
        return {"ok": True, "key": str(key), "value": value}

    def get(self, key: str, default: Any = None) -> dict[str, Any]:
        k = str(key)
        return {"ok": k in self._kv, "key": k, "value": self._kv.get(k, default)}

    def append_event(self, tag: str, detail: Any) -> dict[str, Any]:
        entry = {"idx": len(self._events), "tag": str(tag), "detail": detail}
        self._events.append(entry)
        if len(self._events) > self._max_events:
            self._events = self._events[-self._max_events :]
        return {"ok": True, "event_count": len(self._events)}

    def snapshot(self) -> dict[str, Any]:
        return {
            "plan": list(self._plan),
            "kv": dict(self._kv),
            "events": list(self._events),
        }

    def tool_dispatch(self, op: str, key: str = "", value: Any = None) -> dict[str, Any]:
        """Unified tool-calling interface for System 2."""
        if op == "set":
            return self.set(key, value)
        if op == "get":
            return self.get(key)
        if op == "append_event":
            return self.append_event(key or "note", value)
        if op == "set_plan" and isinstance(value, list):
            return self.set_plan([str(x) for x in value])
        if op == "mark_step" and isinstance(value, dict):
            return self.mark_step(int(value.get("step", 0)), str(value.get("status", "done")), str(value.get("note", "")))
        if op == "list":
            return self.snapshot()
        return {"ok": False, "error": f"Unknown memory op: {op!r}"}
