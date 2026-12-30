# Delta-Track ICML27 协作训练包（离线 8×A100/A800 80GB 高占用版）

> **说明**：本包为纯训练版（`只训不评`，不含任何测试集，也不依赖外网或内网路径）。所有评测和最终验证均在我方完成。
> 代码与 `private_meta/private_meta.tar.gz`（仅含 `train` 划分的元数据与 query 索引）随本 **Private GitHub 仓库** 分发；`USTB-AVEngine/dt-icml27-train-pack`（HF Public）仅存放纯匿名数值 `.npy` 特征分片（不含代码、`.pkl` 或英文 Prompt 文本）。
> 针对贵方集群的低利用率/低显存自动回收检测，默认已开启 `--high_util_80g 1 --vram_target_gb 64.0 --ckpt_layers 0 --train_only 1`：关闭激活重计算、加大 DataLoader 预取、跳过会拉低 GPU SM 利用率的中途单条评测，并安全预留约 `64–68 GB / 80 GB` 显存（与标准训练数学完全等价），同时原生支持断点续训（`--auto_resume 1`）和 `SIGTERM` 自动保存。

## 三步启动

### 第 1 步：在能联网的 Mac / 跳板机拉取数据与模型

```bash
git clone --single-branch --branch collab/dt-icml27-runner https://github.com/USTB-AVEngine/AVEngine.git delta-track-icml27-collab
cd delta-track-icml27-collab
export HF_REPO_DATA=USTB-AVEngine/dt-icml27-train-pack
bash mac_sync.sh ./staging_dt
```

完成后按脚本末尾提示的 `rsync -avP` 命令同步到两台离线 8 卡服务器的同一目录（例如 `/data/delta-track-icml27-collab`）。

### 第 2 步：在两台离线 8 卡服务器校验解压

```bash
cd /data/delta-track-icml27-collab
bash prepare.sh --offline
```

校验通过后会生成 `PREPARED_READY.json`（核对文件大小、SHA-256、CUDA 80GB 显存及 Python 依赖）。

### 第 3 步：双机并行启动训练队列

- **机器 1（8 卡，Unified 联合训练队列）**：
  ```bash
  nohup bash run_tasks.sh --machine 1 --gpus 0,1,2,3,4,5,6,7 > logs/machine1.log 2>&1 &
  ```
- **机器 2（8 卡，`evonly` / 记忆族替换 / RB2K 队列）**：
  ```bash
  nohup bash run_tasks.sh --machine 2 --gpus 0,1,2,3,4,5,6,7 > logs/machine2.log 2>&1 &
  ```

### （可选）中断恢复与打包

- **断点续训**：若任一任务或整机被抢占/重启，直接重跑同一条 `run_tasks.sh` 命令即可，已完成的任务会自动跳过，未完成的任务会自动从 `latest.pt` 续跑。
- **监控**：`tail -f logs/machine1.log` 或 `nvidia-smi`（正常训练显存约 `62–68 GiB / 80 GiB`）。
- **打包权重（如需要）**：`bash pack_results.sh`（仅打包每个已完成任务的 `final_weights.pt`、里程碑权重、`telemetry.jsonl` 与配置，每任务约 `110–180 MB`）。
