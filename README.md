# AVEngine 场景渲染（精简版）

给一个房间、一台固定相机、人物/物体/声源的摆放（写在一个 JSON 里），一条命令渲染出 10 秒 1280×720 的视频，外加 FOA 四声道、单声道、双耳音频，每个声源的单轨，以及逐帧的方位真值和带声音的预览视频。

这个分支只做渲染。出题、判分、数据集导出、选房间、自动摆放和规划、批量生产调度、Studio 界面都已删掉。

## 来源

- 从 AVEngine 提交 `5fbf3dbf` 删减而来，这个提交包含正式版 17z4（`5861add51aaf057d041fbba6d2853389e77f6a4a`）。
- `src/avengine/` 下除 `scene_render/` 以外的代码都是原样保留：只保留渲染入口真正 import 到的模块，没有改算法。
- `src/avengine/scene_render/` 是 2026 年 11 月展示页渲染脚本搬进包里的版本。搬的时候只改了 import 和路径，额外加了场景 JSON 解析和命令行入口。具体包括：
  - Habitat 人物、物体、灯光（`habitat_actors.py`、`habitat_render.py`、`motion.py`）
  - Unreal/SPEAR 渲染（`ue_*.py`）
  - 直达声 FOA 和双耳（`audio.py`）
  - 打包和真值（`package.py`）
  - 站立校正（`standing.py`）：站姿校正、贴地、固定膝盖平面、站立时的细小动作

## 在 48g 上准备环境

```bash
cd /data/jzy/code/AVEngine-render-slim-20261214      # 或者你自己 clone 的目录
export PY=/data/jzy/envs/avledger-audio-20260920-py312/bin/python
export PYTHONPATH=$PWD/src
```

- `PYTHONPATH` 只要设一项，就是本检出的 `src`。Habitat 运行时、magnum、SPEAR SDK、UE 编辑器这些路径由代码从 `src/avengine/scene_render/paths_48g.json` 自己读，不要手动往 `PYTHONPATH` 里加。
- 要换路径，就把 `paths_48g.json` 复制一份改好，再 `export SCENE_RENDER_PATHS=/你的/paths.json`，键名保持不变。
- `$PY` 是一个软链接，实际指向 `/data/jzy/miniconda3/envs/avengine-habitat-runtime/bin/python`，里面已经装好 numpy、scipy、soundfile、quaternion、PIL、pytest。不要在这个环境里 `pip install`。

常见的坑：

- 不要把别的 AVEngine 检出的 `src` 也放进 `PYTHONPATH`，否则导入的是别处的代码。跑测试时根目录的 `conftest.py` 会检查这一点，不对就直接报错。
- 48g 的登录 shell 是 zsh。复制多行命令时，变量不会按空格拆开，要注意。
- Habitat 场景在 CPU 上用 Mesa llvmpipe 软件渲染，不占 GPU。
  - 画面渲染这一步，命令会自动用 `/usr/bin/bwrap` 起一个沙箱：除输出目录（Unreal 还有 `--ue-work`）以外整个文件系统都是只读的，`/tmp` 映射到 `输出目录/.tmp`。
  - Habitat 场景在沙箱里看不到任何 GPU 设备节点，只能用 CPU 软件渲染；Unreal 场景只看得到 `--gpu` 指定的那一张卡。Unreal 不这样隔离的话，会在每张卡上都建图形上下文，自带的检查会报 `own native UE context is on a GPU outside the task scope` 并停下。
  - Habitat 不进沙箱的话，EGL 会去打开 `/dev/dri/card*`，报 `Permission denied` 或 `EGL_NOT_INITIALIZED`。
  - 视频编码、音频、真值这些后续步骤在沙箱外做。
- `ffmpeg` 和 `ffprobe` 用的是系统自带的 `/usr/bin/ffmpeg`。

## 一条命令

```bash
# Habitat（HM3D / MP3D），只用 CPU
nice -n 19 $PY -m avengine.scene_render.render examples/scenes/hm3d_tee_living.json --out /data/<你的目录>/hm3d_tee_living

# Unreal（Kujiale），要一张 GPU，见下面「GPU 规矩」
nvidia-smi
nice -n 19 $PY -m avengine.scene_render.render examples/scenes/kujiale_0030_sofa.json \
    --out /data/<你的目录>/kujiale_0030_sofa --gpu 3 --ue-work /data/<你的目录>/ue_work
```

- `--out` 必须是新目录，或者是空目录，已有内容的目录不会被覆盖。
- `--ue-work` 是 Unreal 的私有工程目录和缓存目录。多次渲染指向同一个目录，就能复用缓存，第二次起会快很多。不给的话默认放在 `--out/ue_work`。
- 程序不会往 `--out` 和 `--ue-work` 以外的地方写东西。共享的 Unreal 工程模板只读，会通过软链接和只读缓存层来用。
- 耗时：2026-12-14 在 48g 负载约 170（112 核）时实测，Habitat 一个场景 9–11 分钟（HM3D 例子 8.6 分钟，MP3D 例子 10.3 分钟），Unreal 用新的 `--ue-work` 第一次启动要先编译着色器、填缓存，2026-12-14 实测光加载地图就用了约 20 分钟；之后 150 帧的采集在原展示流程里约 6 分钟。长任务请放后台，并写日志：

  ```bash
  nohup nice -n 19 $PY -m avengine.scene_render.render 场景.json --out 输出目录 > 日志.log 2>&1 &
  ```

`examples/scenes/` 里有四个例子：

| 文件 | 渲染器 | 房间 | 人物 | 声源（画外） |
|---|---|---|---|---|
| `hm3d_tee_living.json` | habitat | HM3D 00800-TEEsavR23oF 客厅 | 1 人坐着 | 3 个（画外烟雾报警器） |
| `mp3d_green_sofa.json` | habitat | MP3D 1LXtFkjw3qL | 2 人 | 3 个（画外水龙头） |
| `kujiale_0030_sofa.json` | unreal | Kujiale 0030 | 2 人坐着 | 3 个（画外男声） |
| `hm3d_standing_pair.json` | habitat | HM3D 00832-qyAac8rV8Zk | 2 人站着，开了站立校正 | 3 个（画外门铃） |

前三个来自 11 月展示页已经渲染过的场景，可以和当时的成片逐字节对比。第四个演示站立校正，布局来自 11 月重渲的一张测试卡，声音是从声音库里另选的，没有可以直接对比的成片。

`tools/import_showcase_scene.py` 会把展示页的 plan 和 SOUND_PROGRAM 转成场景 JSON，并且自检转回来与原样一致。`tools/compare_outputs.py` 用来比较两次输出的音频和视频。

## 场景 JSON 字段

### 坐标和角度约定

- 世界坐标就是房屋文件自身的坐标，单位米，**+Y 朝上**，即 glTF/Habitat 的约定。
  - HM3D 和 MP3D 用 stage `.glb` 的坐标。
  - Kujiale 用 house recipe 里同一套米制坐标；转到 Unreal 的厘米、Z 朝上坐标由代码完成：UE = (100x, 100z, 100y)。
- 时间单位秒，角度单位度。
- 绕竖直轴的朝向 `yaw_deg`：右手系绕 +Y 旋转，**从上往下看逆时针为正**。
  - 人物在 `yaw_deg = 0` 时面朝 −Z，`yaw_deg = 90` 时面朝 −X。
  - 物体按它自身 glb 的正面旋转。
  - 在 Unreal 里取反传给引擎，代码会处理，不用自己换算。
- 真值里的方位角 `azimuth_left_positive_deg`：
  - 0° 是相机朝向在水平面上的投影，**向左为正**，范围 [−180°, 180°)。
  - 正左是 +90°，正右是 −90°，正后是 −180°。
  - 相机有俯仰时，方位角仍然在水平面里算。
- 真值里的仰角 `elevation_deg`：相对相机坐标系（含俯仰）的仰角，向上为正。
- FOA 声道顺序是 ACN、SN3D 归一化：W、Y（左）、Z（上）、X（前）。
  - 用的坐标系是「相机水平坐标系」：X 是相机朝向在水平面上的投影，Z 是世界的上方，Y 指向左。
  - 所以 FOA 的方位与上面的 `azimuth_left_positive_deg` 一致。

### 顶层

| 字段 | 必填 | 说明 |
|---|---|---|
| `format` | 是 | 固定为 `"avengine_scene_v1"` |
| `name` | 否 | 场景名，会写进输出 |
| `renderer` | 是 | `"habitat"`（HM3D/MP3D）或 `"unreal"`（Kujiale） |
| `duration_s` | 否 | 只能是 10 |
| `fps` | 否 | 只能是 15（150 帧） |
| `camera.eye_m` | 是 | 相机位置 [x, y, z]，单位米。Habitat 有两条硬性要求：相机正下方的地面要在导航网格上（水平偏差不超过 0.18 m），而且相机要高出这块地面 1.6 m（误差不超过 5 cm） |
| `camera.forward` | 是 | 相机朝向向量，不必是单位长度，可以带俯仰（y 分量） |
| `camera.hfov_deg` | 否 | 水平视场，默认 85；画面固定 1280×720 |
| `house` | 是 | 见下 |
| `entities` | 是 | 人物、物体、动物、纯声源点 |
| `sounds` | 是 | 声音事件 |
| `visibility_targets` | 否 | 要逐帧算像素可见和遮挡的实体 id，默认是除 `point` 以外的全部实体 |
| `provenance` | 否 | 只作记录，程序不读 |

相机整段固定不动。

### `house`

Habitat：

- `dataset`：`"hm3d"` 或 `"mp3d"`
- `stage_glb`：房屋网格
- `navmesh`：导航网格，站立和走路的人物要在上面

Unreal：

- `dataset`：`"kujiale"`
- `house_id`：例如 `"kujiale_0030"`
- `recipe`：house recipe JSON，含地图路径、灯光和 UE 配置
- `unreal_options`：原样传给渲染器。可选键有：
  - `daytime_window_boards`：白天窗外的天空板
  - `screen`：电视或屏幕内容
  - `render_profile`、`fixed_ev100`：曝光
  - `capture_indices`

### `entities[]`

每个实体都要有 `id`（唯一）、`kind` 和 `position_m`。

**`kind: "human"`**

| 字段 | 说明 |
|---|---|
| `body` | 人物模型 id，用 `tools/list_assets.py humans` 查 |
| `clothing_color` | 衣服颜色名 |
| `asset_root` | 只用于 Habitat：换好颜色的皮肤目录。不给时用 `skeletal_native/<body>/colors/<clothing_color>` |
| `action` | 只能是 `"idle"`（站着待机，默认）、`"sit"`（坐）或 `"walk"`（走，只用于 Habitat，要给 `end_position_m`） |
| `position_m` | 根位置（脚下），y 取地面高度 |
| `face_target_m` | 人物转向面对的点（嘴朝向这个点） |
| `yaw_deg` | 不给 `face_target_m` 时用的朝向 |
| `seat_center_m` | 坐的时候座位中心 |
| `end_position_m` | 走路的终点，10 秒内匀速走完 |
| `phase_offset_s` | 待机或坐姿动作的起始相位，用来让几个人动作不同步 |
| `options` | 其他键原样传给人物控制器，见下 |

`options` 的常用键：

- 坐姿：
  - `turn_at_s`、`turn_head_deg`：几秒时转头，转多少度
  - `seated_feet_targets_m`：两脚贴到的实测支撑点
  - `seat_raise_m`
- Unreal 人物：
  - `baked_motion`：预烘焙动作
  - `lively`：更明显的待机动作
- 站立校正（只用于 Habitat）：设 `"posture_fix": true` 后，改用 `standing.py` 的 `StandingActor`。它会做站姿校正、贴地、固定膝盖平面、细小待机动作。另外还需要：
  - 必填：`target_mouth_m`（嘴的目标位置）、`original_yaw_deg`
  - 可选：`posture_mode`、`stable_knee_poles`、`motion_amplitude_scale` 等，说明写在 `standing.py` 开头

**`kind: "object"` 或 `"animal"`**

| 字段 | Habitat | Unreal | 说明 |
|---|---|---|---|
| `asset_id` | 记录用 | 必填 | Unreal 按它在资产登记表里找模型，用 `tools/list_assets.py unreal-objects` 查 |
| `glb` | 必填 | — | 模型文件，用 `tools/list_assets.py objects` 或 `animals` 查 |
| `position_m` | ✓ | ✓ | 物体位置，按 `anchor` 对齐 |
| `anchor` | `"bottom_center"` | — | 用模型底面中心对齐 `position_m` |
| `yaw_deg` | ✓ | ✓ | 朝向 |
| `scale` | ✓ | ✓ | 缩放 |
| `emitter_offset_m` | ✓ | 来自登记表 | 发声点相对物体原点的偏移，单位米，在物体自身坐标里 |
| `semantic_id` | 可省 | — | 像素可见性用的语义 id。不给时从 600 起自动分配 |
| `object_type`、`color` | ✓ | ✓ | 类别和颜色名，写进真值 |
| `options` | ✓ | ✓ | 原样传入，例如 `support_measurement` |

**`kind: "point"`**

纯声源点，画面里不画任何东西，只有 `position_m`。在相机视场外时，真值状态是 `out_of_view`。

### `sounds[]`

| 字段 | 说明 |
|---|---|
| `id` | 唯一，也是单轨的文件名 |
| `source_entity` | 挂在哪个实体上。声源跟着实体逐帧移动：人物跟嘴，物体跟发声点 |
| `position_m` | 不挂实体时给一个固定位置，会自动生成一个 `point` 实体。和 `source_entity` 只能二选一 |
| `file` | wav 文件。多声道先平均成单声道，自动重采样到 16 kHz |
| `start_s` | 开始时间 |
| `duration_s` | 时长，要满足 `start_s + duration_s ≤ 10` |
| `offset_s` | 从文件的第几秒开始取，默认 0 |
| `gain` | 默认 0.32。先把这段声音归一到峰值 1，再乘 `gain`。所以 `gain` 是各声源之间的相对响度，整体响度最后统一调到 −16 LUFS |
| `class` | 声音类别名，写进真值，例如 `speech_playback`、`smoke_alarm` |
| `asset_id`、`transcript` | 记录用 |

## 输出文件

| 文件 | 内容 |
|---|---|
| `video.mp4` | 无声视频，1280×720，15 fps，150 帧，H.264 crf 18 |
| `audio_foa.wav` | FOA 四声道，16 kHz，float32，ACN/SN3D（W, Y, Z, X），相机水平坐标系 |
| `audio_mono.wav` | 单声道，就是 FOA 的 W 声道 |
| `binaural.wav` | 双耳，32 kHz，24 bit，用 MIT KEMAR 解码，和 FOA 共用同一个增益 |
| `sources/<sound id>_dry.wav` | 单个声源的干声（单声道，已经按时间排好并乘上共用增益） |
| `sources/<sound id>_foa.wav` | 单个声源的 FOA 四声道。所有 `*_foa.wav` 相加等于 `audio_foa.wav`（浮点舍入以内） |
| `display.mp4` | 预览：视频加双耳声，约 900 kbps。x264 多线程按码率编码，机器很忙时重跑一次字节可能不同，画面差别在 50 dB PSNR 左右，看不出来；要逐字节比对请用 `video.mp4` |
| `poster.png`、`sheet.jpg`、`sheet8.jpg` | 第 60 帧截图；4 帧和 8 帧的缩略拼图 |
| `TRUTH.json` | 逐帧真值，见下 |
| `rows.json` | 逐帧原始读回：发声点位置、人物骨骼、可见性 |
| `native/frames/NNNN.png`、`native/rows/NNNN.json` | 渲染器的原始帧和每帧记录 |
| `audio/audio_receipt.json`、`audio/pre_master_stereo.wav` | 音频的处理记录和母带处理前的双耳声 |
| `scene.json`、`plan.json`、`RENDER_DONE.json` | 输入的副本、内部计划、完成记录（耗时和文件哈希） |

`TRUTH.json` 里有两块：

- `entities.<id>.trajectory[]`：每帧一条，字段有：
  - `frame_index`、`time_s`
  - `position_m`：发声点
  - `root_position_m`
  - `distance_m`：到相机的距离
  - `azimuth_left_positive_deg`、`elevation_deg`、`screen_projected_azimuth_left_positive_deg`
  - `in_camera_fov`：是否在视场内
  - `is_visible`：可见像素是否大于 0
  - `is_occluded`：是否被遮挡
  - `visibility`：状态，取值有 `visible_clear`、`visible_occluded`、`fully_occluded`、`out_of_view`、`no_visible_mesh_in_view`，还带可见像素数、遮挡比例和框
- `sounds[]`：每个声音事件一条，字段有：
  - `sound_id`、`source_id`、`sound_class`
  - `start_s`、`end_s`
  - `active_frames`：逐帧是否在响
  - `file`、`gain`

距离和遮挡只包含现有代码能给出的量。没有房间混响，音频是直达声。

## 能用的资产

```bash
$PY tools/list_assets.py humans          # 人物：Habitat 皮肤目录和颜色、Unreal 人物
$PY tools/list_assets.py objects         # Habitat 物体 glb
$PY tools/list_assets.py animals         # 动物（Habitat glb；Unreal 是否可用）
$PY tools/list_assets.py unreal-objects  # Unreal（Kujiale）里登记过的物体和动物
$PY tools/list_assets.py sounds          # 声音库：类别、asset_id、文件
$PY tools/list_assets.py speech          # 英文人声台词：文件、文本
```

加 `--json` 输出 JSON。资产所在的根目录写在 `paths_48g.json` 里。

## GPU 和 CPU 规矩（48g 是共享机器）

- 用 Unreal 前先 `nvidia-smi`，挑空闲显存 ≥ 20 GB、上面没有别人在跑重计算的卡。
  - 程序会先检查：采样 5 秒，空闲显存不足 20 GB 或平均利用率超过 30% 就拒绝开跑。不要绕过这个检查。
  - Unreal 渲染的峰值约 12 GB。
- CPU 活（Habitat 渲染、测试）一律加 `nice -n 19`。
- 不碰别人的进程和文件，不改名、不删 GPU 旗标和锁文件。
- 渲染结果写到你自己的目录，不要写进共享的数据目录或展示页目录。

## 跑测试

```bash
cd /data/jzy/code/AVEngine-render-slim-20261214
PYTHONPATH=$PWD/src nice -n 19 $PY -m pytest -q -p no:cacheprovider tests
```

保留的是被保留模块的快速单测。有 5 条在源提交上就失败，或者依赖已删掉的文件，已在 `pyproject.toml` 里取消选择，原因写在旁边。

## 常见报错

| 报错 | 原因和办法 |
|---|---|
| `... is not empty; choose a new output directory` | `--out` 换一个新目录 |
| `EGL_NOT_INITIALIZED`、`/dev/dri/card* Permission denied` | 没走沙箱。要用 `python -m avengine.scene_render.render`，不要直接 import 渲染模块来跑 Habitat；检查 `/usr/bin/bwrap` 在不在 |
| `bwrap: ... user namespace` | 机器禁止了非特权 user namespace，找管理员 |
| `Camera eye is not 1.6 m above actual stage floor` / `Camera is outside navigable floor` / `No physical surface below ...` | Habitat 的相机要在导航网格上方，并且正好高出地面 1.6 m，按地面高度改 `camera.eye_m` 的 y |
| `Actor outside navigable floor` / `Walking path leaves the actual source navmesh` | 站立或走路的人物不在导航网格上，挪一下 `position_m` / `end_position_m` |
| `GPU N has only ... MiB free` / `averaged ...% utilisation` | 换一张卡，或者等一会儿 |
| `Unreal scenes need --gpu N` | Unreal 必须指定卡号 |
| `own native UE context is on a GPU outside the task scope` | Unreal 在别的卡上也建了上下文。正常用 `python -m avengine.scene_render.render` 会自动隔离；如果自己改过启动方式，要恢复成只暴露一张卡 |
| `sound ...: need 0 <= start_s and start_s + duration_s <= 10` | 声音超出了 10 秒 |
| `No existing v7 dry sound meets ...` | `file` 没给或文件不存在 |
| `avengine resolves to ..., not to this checkout's src`（pytest） | `PYTHONPATH` 指到了别的检出 |
| Unreal 很久没有出帧 | 第一次用新的 `--ue-work` 要编译着色器、填缓存，可能要 20 分钟左右；之后用同一个 `--ue-work` 会快 |

## 需要找 owner 开的权限

2026-12-14 在 48g 上做了一次只读检查，查的是渲染要读的每一个路径：`paths_48g.json` 里的条目、三个例子引用的文件、Kujiale 房屋 recipe 里引用的文件、Unreal 工程模板的软链接和缓存层。假设学生账号既不是 jzy 本人，也不在 jzy 组里，结果如下。

**现在读不到，要 owner 开：**

1. **`/data/jzy` 本身是 `drwx------`。** 别的账号连进入都不行，下面所有 `/data/jzy/...` 路径都卡在这一层。
   - 只需要「进入」（x）权限，不需要列目录（r）。
   - 机器上已经有一个 `avengine` 组，可以考虑按组开。
2. **Python 环境。**
   - `/data/jzy/envs/avledger-audio-20260920-py312` 是软链接，指向 `/data/jzy/miniconda3/envs/avengine-habitat-runtime`。
   - `/data/jzy/miniconda3` 和 `/data/jzy/miniconda3/envs` 都是 `drwx------`，也要能进入。环境目录本身是 775，进得去就能读。
   - 另一个办法是把环境复制到共享位置。
3. **数据和资产。** 下面这些目录本身是 775，打通第 1、2 条以后大部分能读，但有一部分文件没有「其他人可读」位：
   - `/data/jzy/analysis_20261030/demo_all8_20261030`：人物皮肤 `skeletal_native/`、资产登记表 `evidence/`、MP3D 派生场景 `derived_scenes/`、Unreal 工程模板和展示页资产 `showcase_20261118/`
   - `/data/jzy/tmp/claude_hardbank_20260923/v7_object_variants_20261012/assets`：Habitat 物体。**658 个文件没有其他人读权限**，例子里用到的空调、落地音箱、电话的 glb 也在其中
   - `/data/jzy/tmp/claude_hardbank_20260923/v7_human_roster_20261004`：动物。287 个文件不可读，多数是 git 对象
   - `/data/jzy/tmp/claude_hardbank_20260923/v7_families_20261004/round5_20261004/natural_batch_ready`：英文台词
   - `/data/jzy/tmp/claude_hardbank_20260923/v7_kujiale_20261003`：Unreal 的二进制和只读缓存。其中 `ue_v1/ddc` 没有其他人读权限
   - `/data/jzy/tmp/claude_hardbank_20260923/v7_pilot500_20261016/parents/p213`、`.../v7_batch1_20261003/round6_baseline_calibration_20261004/...`：Kujiale recipe 引用的文件
   - `/data/jzy/code/AVEngine-v7-pilot500-20261016/registrations/v7_kujiale_ue_native_measurements_20261015_v2.json`：Kujiale recipe 引用的文件
   - `/data/jzy/code/baseline-hearyouare-v7half-20261021/assets/foa_binaural_decoder_32k.npy`：双耳解码器
4. **代码。** 学生 clone `render-slim` 分支到自己的目录即可，不需要读本检出。

**已经可以用，不用开：**

- `/data/avengine_external`：Habitat 运行时、magnum、SPEAR SDK、声音库、MP3D 例子。属 `avengine` 组，其他人可读。
- `/data/datasets`：HM3D 网格和导航网格、VCTK。
- `/data/UE_5.5`：Unreal 编辑器。
- GPU 设备 `/dev/nvidia*` 是 `crw-rw-rw-`。
- `/usr/bin/bwrap` 可用，内核允许非特权 user namespace。
- 写入：输出目录和 `--ue-work` 放在学生自己的目录。`/data` 是 777，可以自己建目录。渲染不写任何共享目录。

这次检查没有改任何权限。

## 许可

见 `LICENSE`、`LICENSES/`、`THIRD_PARTY_NOTICES.md` 和 `CITATION.cff`。资产（人物、物体、声音、房屋）不在仓库里，各自的许可见资产目录里的说明。
