#!/usr/bin/env bash
set -euo pipefail

# Multi-GPU offline queue launcher with atomic task locking, auto-resume,
# and 80GB high-utilization watchdog-safe execution.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON_BIN:-python3}"
TASKS_FILE="${DT_TASKS_FILE:-${REPO_ROOT}/TASKS.json}"
RUNS_DIR="${DT_RUNS_DIR:-${REPO_ROOT}/runs}"
LOGS_DIR="${DT_LOGS_DIR:-${REPO_ROOT}/logs}"
MACHINE="all"
GPUS="0,1,2,3,4,5,6,7"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --machine) MACHINE="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --tasks) TASKS_FILE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

mkdir -p "${RUNS_DIR}" "${LOGS_DIR}"
cd "${REPO_ROOT}"

export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ ! -f "${REPO_ROOT}/PREPARED_READY.json" ]; then
  echo "ERROR: PREPARED_READY.json not found. Run 'bash prepare.sh --offline' first."
  exit 1
fi

run_worker() {
  local GPU_ID="$1"
  local WORKER_TAG="m${MACHINE}_g${GPU_ID}"
  local WLOG="${LOGS_DIR}/worker_${WORKER_TAG}.log"
  echo "[${WORKER_TAG}] STARTED $(date -u)" >> "${WLOG}"

  while true; do
    local PICK="$("${PY}" - "${TASKS_FILE}" "${RUNS_DIR}" "${MACHINE}" "${WORKER_TAG}" << 'PY'
import json, os, sys
tasks_path, runs_dir, machine, owner = sys.argv[1:5]
data = json.load(open(tasks_path, "r", encoding="utf-8"))
tasks = [t for t in data["tasks"] if machine == "all" or str(t.get("machine")) == str(machine)]
tasks.sort(key=lambda t: (int(t.get("priority", 99)), str(t["id"])))

for t in tasks:
    tid = t["id"]
    out_dir = os.path.join(runs_dir, tid)
    if os.path.exists(os.path.join(out_dir, "DONE.json")):
        continue
    lock_dir = os.path.join(out_dir, "claim.lock")
    os.makedirs(out_dir, exist_ok=True)
    claimed = False
    try:
        os.mkdir(lock_dir)
        with open(os.path.join(lock_dir, "owner"), "w", encoding="utf-8") as f:
            f.write(owner + "\n")
        claimed = True
    except FileExistsError:
        try:
            cur = open(os.path.join(lock_dir, "owner"), "r", encoding="utf-8").read().strip()
            if cur == owner:
                claimed = True
        except Exception:
            pass
    if claimed:
        print(json.dumps(t))
        raise SystemExit(0)
print("")
PY
)"
    if [ -z "${PICK}" ]; then
      echo "[${WORKER_TAG}] QUEUE_EMPTY $(date -u)" >> "${WLOG}"
      break
    fi

    local TID CMD
    TID="$("${PY}" -c 'import json,sys; print(json.loads(sys.argv[1])["id"])' "${PICK}")"
    CMD="$("${PY}" - "${PICK}" "${RUNS_DIR}" "${PY}" << 'PY'
import json, os, shlex, sys
t = json.loads(sys.argv[1])
runs_dir, py = sys.argv[2], sys.argv[3]
out_dir = os.path.join(runs_dir, t["id"])
cmd = [py, "-u", t["entry"], "--out", out_dir]
for k, v in t["args"].items():
    cmd.extend([f"--{k}", str(v)])
print(" ".join(shlex.quote(x) for x in cmd))
PY
)"
    local TDIR="${RUNS_DIR}/${TID}"
    echo "[${WORKER_TAG}] LAUNCH ${TID} $(date -u)" | tee -a "${WLOG}"
    echo "[${WORKER_TAG}] CMD: CUDA_VISIBLE_DEVICES=${GPU_ID} ${CMD}" >> "${TDIR}/job.log"

    if CUDA_VISIBLE_DEVICES="${GPU_ID}" bash -c "${CMD}" >> "${TDIR}/job.log" 2>&1; then
      "${PY}" - "${TDIR}" "${TID}" "${GPU_ID}" << 'PY'
import json, os, sys, time
tdir, tid, gid = sys.argv[1:4]
fw = os.path.join(tdir, "final_weights.pt")
assert os.path.exists(fw), f"Missing final_weights.pt for {tid}"
payload = {"id": tid, "gpu": gid, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "final_weights_bytes": os.path.getsize(fw)}
tmp = os.path.join(tdir, f"DONE.json.tmp.{os.getpid()}")
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
os.replace(tmp, os.path.join(tdir, "DONE.json"))
PY
      echo "[${WORKER_TAG}] DONE ${TID} $(date -u)" | tee -a "${WLOG}"
    else
      local RC=$?
      echo "[${WORKER_TAG}] FAILED ${TID} rc=${RC} (releasing lock for resume) $(date -u)" | tee -a "${WLOG}"
      rm -rf "${TDIR}/claim.lock" 2>/dev/null || true
      sleep 5
    fi
  done
}

IFS="," read -r -a GPU_ARR <<< "${GPUS}"
echo "Launching ${#GPU_ARR[@]} GPU worker(s) for machine=${MACHINE}: GPUs=${GPUS}"
PIDS=()
for g in "${GPU_ARR[@]}"; do
  run_worker "${g}" &
  PIDS+=($!)
done
echo "Worker PIDs: ${PIDS[*]}"
wait "${PIDS[@]}"
echo "ALL_WORKERS_FINISHED machine=${MACHINE} $(date -u)"
