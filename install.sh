#!/usr/bin/env bash
set -euo pipefail
# FMC3-Go dependency & weight check (Rule 7 reproducible setup):
#   - Core runtime (eval client): RoboDojo evaluator env (Python 3.11, numpy, Pillow, scipy, cv2, CuRobo)
#   - WS server stub: policy env with websockets>=13 (websockets.asyncio)
#   - Optional pure-RGB vision plugins (SAM2.1-Tiny + Depth-Anything-V2-Metric-Indoor-Small-hf):
#       requires torch, transformers>=4.55, huggingface_hub
#       run `bash download_weights.sh` to fetch pinned HF revisions into `weights/`
#       (or disable with KEYPOSE_ENABLE_SAM2=0 / KEYPOSE_ENABLE_MONO_DEPTH=0).

python3 - <<'PY'
import importlib
for pkg in ("numpy", "PIL", "scipy", "cv2"):
    importlib.import_module(pkg)
print("[FMC3-Go] Core dependencies OK (numpy, PIL, scipy, cv2).")
for opt in ("torch", "transformers", "huggingface_hub", "vggt", "safetensors"):
    try:
        importlib.import_module(opt)
        print(f"[FMC3-Go] Vision plugin dependency OK: {opt}")
    except Exception:
        print(f"[FMC3-Go] Optional vision dependency missing: {opt}")
print("[FMC3-Go] Run `bash download_weights.sh` to download pinned SAM2.1, Depth-Anything-V2 & VGGT-1B weights.")
PY
