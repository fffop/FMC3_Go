"""Automated RoboDojo Agent Track Compliance Gate.

Runs static checks across the entire keypose_agent directory to prevent accidental
rule violations (task-specific routing, task names in code/prompts, recipe/guide
files, manual cv2.imdecode, or hidden checker thresholds).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

POLICY_ROOT = Path(__file__).resolve().parents[1]
TASK_CONFIG_DIR = Path("/home/fmc3-1/workspace/RoboDojo/task/RoboDojo/config")

FORBIDDEN_DIRS = {"guides", "recipes", "task_briefs", "programs", "icl_bundle"}
FORBIDDEN_PATTERNS = [
    (r"cv2\.imdecode", "Forbidden manual cv2.imdecode; must use XPolicyLab decode_image_bit"),
    (r"COLOR_BGR2RGB|COLOR_RGB2BGR", "Forbidden manual RGB/BGR channel flip"),
    (r"enabled_tools\.txt", "Forbidden per-task tool allowlist"),
    (r"priors\.json", "Forbidden precomputed task priors"),
    (r"if\s+task_name\s*==", "Forbidden task_name routing branch"),
    (r"if\s+task_id\s*==", "Forbidden task_id routing branch"),
    (r"\benv\.scene\b", "Forbidden privileged simulator scene access"),
    (r"\broot_pos_w\b|\bbody_pos_w\b", "Forbidden privileged object mesh/body ground-truth access"),
    (r"\breward_manager\b|\brun_reward\b", "Forbidden checker/reward access inside policy"),
    (r'\[["\']depth["\']\]|\.get\(["\']depth["\']', "Forbidden simulator ground-truth depth channel access (PR #151 ruling)"),
    (r"\barx_x5_rgbd\b", "Forbidden RGB-D simulator env config (must use stock RGB arx_x5)"),
    (r"\bcamera_manager\b", "Forbidden internal TASK_ENV.camera_manager access (use public ARX X5 constants + FK)"),
]


def load_all_task_names() -> list[str]:
    if not TASK_CONFIG_DIR.exists():
        return []
    return sorted(p.stem for p in TASK_CONFIG_DIR.glob("*.yml"))


def run_compliance_gate() -> None:
    errors: list[str] = []
    task_names = load_all_task_names()

    # 1. Check forbidden directory names
    for p in POLICY_ROOT.rglob("*"):
        if p.is_dir() and p.name in FORBIDDEN_DIRS:
            errors.append(f"Forbidden directory found: {p}")

    # 2. Scan all source / prompt / config files (excluding this test file & OPEN_LOGS.md)
    for p in POLICY_ROOT.rglob("*"):
        if not p.is_file():
            continue
        if p.name in ("test_compliance.py", "OPEN_LOGS.md") or "__pycache__" in p.parts:
            continue
        if p.suffix not in (".py", ".md", ".yml", ".yaml", ".txt", ".json"):
            continue
        text = p.read_text(errors="ignore")
        rel = p.relative_to(POLICY_ROOT)

        for pat, reason in FORBIDDEN_PATTERNS:
            if re.search(pat, text):
                errors.append(f"{rel}: {reason} (matched /{pat}/)")

        for tname in task_names:
            if re.search(rf"\b{re.escape(tname)}\b", text):
                errors.append(f"{rel}: Forbidden task-specific reference '{tname}'")

    if errors:
        print("[FAIL] Compliance gate violations detected:")
        for e in errors:
            print("  -", e)
        sys.exit(1)

    print(f"[PASS] Compliance gate passed (scanned against {len(task_names)} RoboDojo task names, 0 violations)!")


if __name__ == "__main__":
    run_compliance_gate()
