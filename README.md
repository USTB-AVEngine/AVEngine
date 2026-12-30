# Delta-Track ICML27 Collaborator Offline Training Pack

Turnkey, offline-first, high-utilization training pack for `2 × 8-GPU A100/A800 (80GB)` servers.

- **Strict train-only (`strict_zero_test=true`)**: Zero sealed or public benchmark test sets included.
- **Private code & metadata / Public numeric shards**: Code and `private_meta/private_meta.tar.gz` (train-only metadata & query index, unpacked automatically by `prepare.sh --offline`) live in this private GitHub repository; `USTB-AVEngine/dt-icml27-train-pack` on HuggingFace holds only anonymous numeric `.npy` feature shards.
- **Anti-idle 80GB profile (mathematically exact)**:
  - `--high_util_80g 1`: sets `--ckpt_layers 0`, `prefetch_factor=4`, `--vram_target_gb 64.0`.
  - `--train_only 1`: skips slow mid-training dev eval stalls, keeping SM utilization high while saving atomic `latest.pt` and `final_weights.pt`.
- **Preemption-safe**: `--auto_resume 1`, atomic writes (`*.tmp.<pid>` + `os.replace`), `SIGTERM`/`SIGINT` flush, and per-task `claim.lock`.

See [START_HERE_zh.md](START_HERE_zh.md) for the 3-step launch guide.
