# Shirabe

中文 | [English](README.en.md)

**Shirabe** 是一个全曲自动写谱模型与工具链，可直接从音频文件与目标定数生成符合规范、可游玩的 `.aff` 谱面。

当前最新版本为 **Shirabe-1.1**（兼容 **Shirabe-1** 权重），采用「**Rhythm-V3** 采音（含 96-tick 网格融合）→ 持续物件规划 → 全曲排键与约束解码」三阶段架构，在全曲范围内兼顾节奏贴合度、显式小节结构与双通道乐段呼应，以及双手物理可玩性。

## 核心功能

- **端到端全曲生成**：输入常见音频格式（WAV / FLAC / MP3 / OGG）与目标定数（`1.0`–`12.0`），直接输出可直接预览或游玩的 `2.aff` 与对齐音频 `base.ogg`。
- **自动节拍与偏移估计**：默认基于多音轨声学特征自动估计 BPM（支持定速与变速）和 `AudioOffset`，也支持通过 `--bpm`、`--offset` 或 `--timing-aff` 手动指定精确时间轴。
- **全曲结构一致性**：结合全曲音频自相似结构与长上下文解码，使重复乐段与副歌具备自然的呼应与镜像变化。
- **物理约束解码与自动检谱**：生成阶段实时强制语法正确性、双手占用限制、空间防冲突、Arc 轨迹合法性与单手高速拦截，导出后自动执行二次解析与独立检谱并输出报告。
- **灵活的创作控制**：
  - 支持分段试写（`--clip-start-sec` / `--clip-bars`），快速预览指定乐段。
  - 支持音频特征缓存（`--cache-dense-features`），为同一首歌快速生成多个不同定数的谱面。
  - 支持解耦随机种子（`--sustain-plan-seed` / `--placement-seed`）与复用持续物件规划（`--sustain-plan`），在同一套 Arc/Hold 骨架上探索不同排键变化。
  - 支持切换多指模式（`--allow-multifinger`）以适配高难度多指谱面需求。

## 安装

环境要求：

- Python **3.12**
- **FFmpeg**（需加入系统 `PATH`，用于音频解码与 `base.ogg` 导出）
- 与本地硬件匹配的 **PyTorch** 与 **torchaudio**（支持 `2.7` / `2.8`，两者版本需一致；推荐使用 CUDA GPU，也支持 CPU 推理）

安装本项目：

```bash
python -m pip install .
```

> **说明**：首次提取音频特征时，程序会自动下载上游音频编码器 `htdemucs`（Demucs）与 `m-a-p/MERT-v1-95M`（Hugging Face Transformers）。其中 MERT 模型需启用 `trust_remote_code=True`，完成本地缓存后即可离线运行。

## 获取模型权重

模型权重托管于 Hugging Face（收录于 [Shirabe 合集](https://huggingface.co/collections/SuNR1sE364/shirabe-6b349f1340873a463ec14446)，旧版亦见 [SuNR1sE364/Shirabe-1](https://huggingface.co/SuNR1sE364/Shirabe-1)）。可通过 Hugging Face CLI 一键下载 `SuNR1sE364/Shirabe-1.1` 至默认目录，或手动下载并放入 `checkpoints/Shirabe-1.1/`：

```bash
hf download SuNR1sE364/Shirabe-1.1 rhythm.pt planner.pt placement.pt --local-dir checkpoints/Shirabe-1.1
```

（也可通过命令行参数分别指定权重路径）

| 文件 | 作用 | 默认路径 |
| --- | --- | --- |
| `rhythm.pt` | 阶段一：**Rhythm-V3** 采音模型权重 | `checkpoints/Shirabe-1.1/rhythm.pt` |
| `planner.pt` | 阶段二：全曲持续物件（Arc / Hold）规划器 | `checkpoints/Shirabe-1.1/planner.pt` |
| `placement.pt` | 阶段三：全曲排键模型 | `checkpoints/Shirabe-1.1/placement.pt` |

权重均使用 PyTorch 字典格式存储，加载时默认启用 `weights_only=True`。

> **关于 Rhythm-V3**：阶段一采音模型 **Rhythm-V3** 由 [Rosemoe](https://github.com/Rosemoe) 提供。本仓库仅提供 Rhythm-V3 的推理引用入口（`src/shirabe/rhythm/` 与 `src/shirabe/rhythm_plan.py`）；推理与后续阶段均通过 `--rhythm-checkpoint` 将其作为固定前端调用。

## Arcade 插件

请使用较新的 aa

```powershell
shirabe-arcade --install ARCADE_PATH                  # 安装或更新插件
shirabe-arcade --weights ".\checkpoints\Shirabe-1.1"  # 启动推理进程
```

执行后可能需要重启 Arcade。

注意事项：

1. 使用方法：在底部「外置工具」选择 **Shirabe · 全曲生成** 或 **Shirabe · 片段生成** 并填写相关参数
2. 由于插件限制，点击「执行」提交后，需要等待推进进程终端日志出现 `OK` 后再次点击「执行」写入。

## 快速开始

### 1. 生成整首谱面

```bash
shirabe-generate input.wav -c 9.5 --seed 42 -o outputs/demo
```

### 2. 常用使用方式

**手动指定 BPM 与偏移（或复用现有 Timing）**

```bash
# 指定恒定 BPM 与 AudioOffset（毫秒）
shirabe-generate input.flac -c 10.5 --bpm 180 --offset 120 -o outputs/song_105

# 直接继承已有 .aff 文件中的 timing() 事件与 AudioOffset
shirabe-generate input.flac -c 10.5 --timing-aff timing.aff -o outputs/song_105
```

**仅生成歌曲的指定片段（快速试写）**

```bash
# 从第 45 秒附近对齐小节开始，生成 16 小节
shirabe-generate input.wav -c 10.0 --clip-start-sec 45 --clip-bars 16 -o outputs/clip_demo
```

**缓存音频特征以快速生成多个难度**

```bash
# 首次运行提取并保存特征缓存
shirabe-generate input.flac -c 9.0 --cache-dense-features cache/song.npz -o outputs/diff_90

# 后续直接复用缓存，跳过 Demucs 与 MERT 提取
shirabe-generate input.flac -c 10.7 --cache-dense-features cache/song.npz -o outputs/diff_107
```

**复用持续物件规划 / 分别控制采样种子**

```bash
# 固定持续物件规划种子，改变排键种子
shirabe-generate input.wav -c 9.8 --sustain-plan-seed 42 --placement-seed 100 -o outputs/var_a

# 直接复用已生成的 sustain_plan.json（需同一音频与节拍网格）
shirabe-generate input.wav -c 9.8 --sustain-plan outputs/demo/sustain_plan.json --placement-seed 200 -o outputs/var_b
```

**CPU 推理与多指模式**

```bash
# CPU 推理
shirabe-generate input.wav -c 9.0 --device cpu --precision fp32 -o outputs/cpu_demo

# 放宽至最多 4 指同押（默认严格限制双手可玩）
shirabe-generate input.wav -c 11.2 --allow-multifinger -o outputs/byd_demo
```

### 常用参数一览

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `-c, --constant` | 目标谱面定数（范围 `1.0`–`12.0`） | `9.5` |
| `-o, --output-dir` | 输出目录（建议每次生成使用独立目录） | 自动生成 |
| `--bpm` / `--offset` | 手动指定恒定 BPM / `AudioOffset`（ms） | 自动估计 |
| `--timing-aff` | 从已有 `.aff` 读取 Timing 轨与 `AudioOffset` | 无 |
| `--tempo-mode` | 自动测速模式：`auto` / `constant` / `dynamic` | `auto` |
| `--seed` | 规划与排键的默认随机种子 | `42` |
| `--sustain-plan-seed` | 单独指定持续物件规划的随机种子 | 同 `--seed` |
| `--placement-seed` | 单独指定排键阶段的随机种子 | 同 `--seed` |
| `--sustain-plan` | 复用已保存的 `sustain_plan.json` | 无 |
| `--rhythm-density` | 采音密度缩放系数 | `1.0` |
| `--fuse-onsets` / `--no-fuse-onsets` | 高相似小节 96-tick 网格采音融合 | 开启（复用 `--sustain-plan` 时自动关闭） |
| `--allow-multifinger` | 允许最多 4 指同时操作 | 关闭（严格双手） |
| `--clip-start-sec` / `--clip-bars` | 片段生成起始秒数与小节数 | 全曲 |
| `--cache-dense-features` | 保存/读取密集音频特征缓存（`.npz`） | 无 |
| `--device` / `--precision` | 推理设备与精度（`bf16` / `fp16` / `fp32`） | `auto` / `bf16` |
| `--checkpoint` / `--planner-checkpoint` / `--rhythm-checkpoint` | 自定义各阶段权重路径 | `checkpoints/Shirabe-1.1/*.pt` |

完整参数说明可通过 `shirabe-generate --help` 查看。

## 输出文件说明

每次生成会在指定输出目录中产生以下文件：

- `2.aff`：生成的标准 `.aff` 谱面文件。
- `base.ogg`：与谱面对齐的音频文件（片段模式下会自动裁切对齐）。
- `2_report.json`：详细诊断报告，包含权重校验摘要、节拍估计结果、物量与 NPS 统计、起音对齐率及独立检谱结果。
- `plan.json` / `sustain_plan.json`：阶段一采音计划与阶段二持续物件规划结果，可用于后续复用与分析。
- `tokens.json`：阶段三输出的原始谱面 token 序列。

## 自定义数据与训练入口

本仓库同样包含通用的数据处理与训练命令行入口，你可以在自有数据上进行二次开发或微调：

- 数据清单默认位于 `data/charts.csv`，需包含 `song_id,diff_class,chart_constant,chart_path,audio_path`（可选 `bpm_base`、`bpm_str`、`diff_name`），文件路径相对于 CSV 所在目录。
- 可用命令行入口：
  - `shirabe-build-dataset`：解析谱面并构建词表与数据索引
  - `shirabe-extract-features`：提取节拍对齐的音频特征
  - `shirabe-build-sustain`：从谱面结构提取持续物件标注
  - `shirabe-cache-rhythm`：缓存采音网络预测结果
  - `shirabe-train-planner`：训练持续物件规划器
  - `shirabe-cache-plans`：缓存规划器预测计划
  - `shirabe-train`：训练全曲排键模型

模型结构配置位于 [src/shirabe/configs/Shirabe-1.1.yaml](src/shirabe/configs/Shirabe-1.1.yaml) 与 [src/shirabe/configs/Shirabe-1.1-planner.yaml](src/shirabe/configs/Shirabe-1.1-planner.yaml)（同时保留 `Shirabe-1.yaml` 与 `Shirabe-1-planner.yaml` 兼容旧版），可通过复制配置文件并传入 `--config` 及各 CLI 参数自定义训练流程。

## 致谢、测试与许可证

- 感谢 [Rosemoe](https://github.com/Rosemoe) 提供阶段一采音模型 **Rhythm-V3**。

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

本项目代码采用 [MIT 许可证](LICENSE)。**Rhythm-V3**、上游预训练模型、模型权重、音频与谱面数据各自遵循其原有授权条款。
