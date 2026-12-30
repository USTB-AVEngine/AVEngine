#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNS_DIR="${DT_RUNS_DIR:-${REPO_ROOT}/runs}"
TAG="${1:-$(date +%Y%m%d)}"
OUT="${REPO_ROOT}/packed_results/${TAG}"
mkdir -p "${OUT}"

COUNT=0
for d in "${RUNS_DIR}"/*/; do
  [[ -d "$d" ]] || continue
  name="$(basename "$d")"
  [[ -f "${d}/DONE.json" ]] || continue
  mkdir -p "${OUT}/${name}"
  for f in final_weights.pt telemetry.jsonl eval_history.json DONE.json job.log ckpt_step*.pt; do
    for matched in "${d}"${f}; do
      if [[ -f "${matched}" ]]; then
        cp -Lf "${matched}" "${OUT}/${name}/"
      fi
    done
  done
  COUNT=$((COUNT + 1))
done

python3 - "${OUT}" << 'PY'
import hashlib, json, os, sys
from pathlib import Path
out = Path(sys.argv[1])
files = []
for p in sorted(out.rglob("*")):
    if p.is_file() and p.name != "manifest_sha256.json":
        h = hashlib.sha256()
        with p.open("rb") as f:
            for ch in iter(lambda: f.read(16 * 1024 * 1024), b""):
                h.update(ch)
        files.append({"file": str(p.relative_to(out)), "size_bytes": p.stat().st_size, "sha256": h.hexdigest()})
tmp = out / f"manifest_sha256.json.tmp.{os.getpid()}"
tmp.write_text(json.dumps({"files": files}, indent=2), encoding="utf-8")
os.replace(tmp, out / "manifest_sha256.json")
print(f"OK: hashed {len(files)} files in {out}")
PY

echo "Packed ${COUNT} completed task(s) into ${OUT}"
du -sh "${OUT}" 2>/dev/null || true
