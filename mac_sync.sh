#!/usr/bin/env bash
set -euo pipefail

# Runs on an internet-connected Mac or jumpbox to stage data + Qwen2.5-Omni-7B
# before rsyncing to offline 8x80GB GPU nodes.
STAGING_DIR="${1:-./staging_dt}"
HF_REPO_DATA="${HF_REPO_DATA:-USTB-AVEngine/dt-icml27-train-pack}"
HF_MODEL_ID="${HF_MODEL_ID:-Qwen/Qwen2.5-Omni-7B}"
DOWNLOAD_WHEELS="${DOWNLOAD_WHEELS:-0}"

export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0

mkdir -p "${STAGING_DIR}/shards" "${STAGING_DIR}/pretrained/Qwen2.5-Omni-7B" "${STAGING_DIR}/wheels"

PY_BIN="${PYTHON_BIN:-python3}"
echo "[1/3] Downloading training shards from ${HF_REPO_DATA} -> ${STAGING_DIR}/shards"
"${PY_BIN}" - "${HF_REPO_DATA}" "${STAGING_DIR}/shards" << 'PY'
import os, sys
from huggingface_hub import snapshot_download

repo_id, out_dir = sys.argv[1], sys.argv[2]
token = os.environ.get("HF_TOKEN") or None
snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    local_dir=out_dir,
    token=token,
    resume_download=True,
    max_workers=4,
)
print("OK: downloaded dataset shards to", out_dir)
PY

echo "[2/3] Downloading base model ${HF_MODEL_ID} -> ${STAGING_DIR}/pretrained/Qwen2.5-Omni-7B"
"${PY_BIN}" - "${HF_MODEL_ID}" "${STAGING_DIR}/pretrained/Qwen2.5-Omni-7B" << 'PY'
import os, sys
from huggingface_hub import snapshot_download

model_id, out_dir = sys.argv[1], sys.argv[2]
snapshot_download(
    repo_id=model_id,
    local_dir=out_dir,
    resume_download=True,
    max_workers=4,
    ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
)
print("OK: downloaded model to", out_dir)
PY

if [ "${DOWNLOAD_WHEELS}" = "1" ]; then
  echo "[3/3] Downloading Python wheels (set DOWNLOAD_WHEELS=1 only if target env lacks packages)"
  "${PY_BIN}" -m pip download -d "${STAGING_DIR}/wheels" -r "$(dirname "${BASH_SOURCE[0]}")/requirements.txt"
else
  echo "[3/3] Skipping wheels download (set DOWNLOAD_WHEELS=1 if offline server needs pip wheels)"
fi

echo ""
echo "Staging complete: ${STAGING_DIR}"
echo "Next, rsync BOTH this runner directory and ${STAGING_DIR} to each offline 8-GPU node:"
echo "  rsync -avP ./delta-track-icml27-collab/ user@node1:/data/delta-track-icml27-collab/"
echo "  rsync -avP ${STAGING_DIR}/ user@node1:/data/delta-track-icml27-collab/"
echo "  (Repeat for node2, then run 'bash prepare.sh --offline' on each node.)"
