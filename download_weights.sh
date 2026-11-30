#!/usr/bin/env bash
set -euo pipefail
# Reproducible weight download script (Rule 7 compliant) with pinned HuggingFace revisions.
# Downloads optional pure-RGB vision weights into `weights/` next to this script.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEIGHTS_DIR="${SCRIPT_DIR}/weights"
mkdir -p "${WEIGHTS_DIR}"

python3 - "${WEIGHTS_DIR}" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

weights_dir = Path(sys.argv[1])
MODELS = [
    (
        "facebook/sam2.1-hiera-tiny",
        "de431c4043854a71d8101e17995dfe596bf101a5",
        weights_dir / "sam2.1-hiera-tiny",
        None,
    ),
    (
        "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        "8078d68a9c75a972131914f6afd0c1723be0da7f",
        weights_dir / "depth-anything-v2-metric-indoor-small-hf",
        None,
    ),
    (
        "facebook/VGGT-1B",
        "860abec7937da0a4c03c41d3c269c366e82abdf9",
        weights_dir / "vggt-1b",
        ["config.json", "model.safetensors"],
    ),
]

for repo_id, rev, target_dir, allow_patterns in MODELS:
    print(f"[download_weights] Downloading {repo_id}@{rev} -> {target_dir}", flush=True)
    kwargs = {"repo_id": repo_id, "revision": rev, "local_dir": str(target_dir)}
    if allow_patterns is not None:
        kwargs["allow_patterns"] = allow_patterns
    snapshot_download(**kwargs)
print("[download_weights] All pinned vision weights ready.", flush=True)
PY
