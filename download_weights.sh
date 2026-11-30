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
    ),
    (
        "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        "8078d68a9c75a972131914f6afd0c1723be0da7f",
        weights_dir / "depth-anything-v2-metric-indoor-small-hf",
    ),
]

for repo_id, rev, target_dir in MODELS:
    print(f"[download_weights] Downloading {repo_id}@{rev} -> {target_dir}", flush=True)
    snapshot_download(
        repo_id=repo_id,
        revision=rev,
        local_dir=str(target_dir),
    )
print("[download_weights] All pinned vision weights ready.", flush=True)
PY
