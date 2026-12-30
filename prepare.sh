#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON_BIN:-python3}"
SHARDS_DIR="${DT_SHARDS_DIR:-${REPO_ROOT}/shards}"
DATA_DIR="${DT_DATA_DIR:-${REPO_ROOT}/data}"
MODEL_DIR="${DT_MODEL_DIR:-${REPO_ROOT}/pretrained/Qwen2.5-Omni-7B}"
OFFLINE_FLAG="${1:-}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "[1/4] Checking model directory: ${MODEL_DIR}"
if [ ! -f "${MODEL_DIR}/config.json" ]; then
  echo "ERROR: missing ${MODEL_DIR}/config.json. Sync Qwen2.5-Omni-7B first."
  exit 1
fi

echo "[2/4] Unpacking private metadata and training shards into ${DATA_DIR}"
mkdir -p "${DATA_DIR}/rb2k" "${DATA_DIR}/s1"
PRIVATE_META_TAR="${REPO_ROOT}/private_meta/private_meta.tar.gz"
if [ -f "${PRIVATE_META_TAR}" ] && [ ! -f "${DATA_DIR}/.unpacked_private_meta.ok" ]; then
  "${PY}" - "${PRIVATE_META_TAR}" "${DATA_DIR}" << 'PY'
import sys, tarfile
from pathlib import Path

meta_tar = Path(sys.argv[1])
data_dir = Path(sys.argv[2])
print(f"  extracting {meta_tar.name} ({meta_tar.stat().st_size/1e6:.2f} MB)...", flush=True)
with tarfile.open(meta_tar, "r:gz") as tf:
    for member in tf.getmembers():
        nm = member.name.lower()
        for bad in ("fold4", "pack_test", "real-starss-eval-01", "rocketbox_2k/test"):
            if bad in nm:
                raise RuntimeError(f"Forbidden test entry inside {meta_tar.name}: {member.name}")
        if member.name.startswith("/") or ".." in Path(member.name).parts:
            raise RuntimeError(f"Unsafe archive path in {meta_tar.name}: {member.name}")
    tf.extractall(path=data_dir)
(data_dir / ".unpacked_private_meta.ok").write_text("ok\n", encoding="utf-8")
print("OK: unpacked private_meta.tar.gz")
PY
fi
if [ -f "${SHARDS_DIR}/manifest_sha256.json" ]; then
  "${PY}" - "${SHARDS_DIR}" "${DATA_DIR}" << 'PY'
import hashlib, json, sys, tarfile
from pathlib import Path

shards_dir = Path(sys.argv[1])
data_dir = Path(sys.argv[2])
manifest = json.loads((shards_dir / "manifest_sha256.json").read_text(encoding="utf-8"))
assert manifest.get("strict_zero_test", False) is True, "Manifest must enforce strict_zero_test=true"

for entry in manifest.get("shards", []):
    rel = entry["file"]
    p = shards_dir / rel
    if not p.is_file():
        raise FileNotFoundError(f"Missing shard: {p}")
    got_sz = p.stat().st_size
    if got_sz != int(entry["size_bytes"]):
        raise RuntimeError(f"Size mismatch on {rel}: got={got_sz} want={entry['size_bytes']}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != entry["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch on {rel}")
    marker = data_dir / f".unpacked_{p.name}.ok"
    if not marker.exists():
        print(f"  extracting {rel} ({got_sz/1e9:.2f} GB)...", flush=True)
        with tarfile.open(p, "r:*") as tf:
            for member in tf.getmembers():
                nm = member.name.lower()
                for bad in ("fold4", "pack_test", "real-starss-eval-01", "rocketbox_2k/test"):
                    if bad in nm:
                        raise RuntimeError(f"Forbidden test entry inside shard {rel}: {member.name}")
            tf.extractall(path=data_dir)
        marker.write_text("ok\n", encoding="utf-8")
print(f"OK: verified {len(manifest.get('shards', []))} shard(s).")
PY
else
  echo "WARNING: ${SHARDS_DIR}/manifest_sha256.json not found; verifying existing unpacked data tree under ${DATA_DIR}."
fi
for req in "${DATA_DIR}/rb2k/rb2k_meta.pkl" "${DATA_DIR}/s1/fw02_meta.pkl" "${DATA_DIR}/s1/fw03_meta.pkl"; do
  if [ ! -f "${req}" ]; then
    echo "ERROR: missing ${req}. Ensure private_meta/private_meta.tar.gz is present or pre-extracted under ${DATA_DIR}."
    exit 1
  fi
done

echo "[3/4] Checking Python environment and CUDA 80GB GPUs"
"${PY}" - "${REPO_ROOT}" "${OFFLINE_FLAG}" << 'PY'
import json, sys, torch
sys.path.insert(0, sys.argv[1])
import transformers, peft, numpy
import src.checkpoint_loader, src.memory, src.model, src.unified_train, src.rb2k_train
assert torch.cuda.is_available(), "CUDA is required!"
n = torch.cuda.device_count()
gpus = []
for i in range(n):
    props = torch.cuda.get_device_properties(i)
    gpus.append({"id": i, "name": props.name, "vram_gb": round(props.total_memory / (1024**3), 2)})
print(f"OK: torch={torch.__version__} transformers={transformers.__version__} peft={peft.__version__} n_gpus={n}")
for g in gpus:
    print("  GPU:", g)
ready = {"ok": True, "n_gpus": n, "gpus": gpus, "strict_zero_test": True, "torch": torch.__version__}
out = f"{sys.argv[1]}/PREPARED_READY.json"
import os
tmp = f"{out}.tmp.{os.getpid()}"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(ready, f, indent=2)
os.replace(tmp, out)
PY

echo "[4/4] DONE: PREPARED_READY.json written. You can now run run_tasks.sh."
