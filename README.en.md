# Shirabe

[中文](README.md) | English

**Shirabe** is a whole-song neural chart generation model and toolchain, generating playable `.aff` charts directly from an audio file and a target Chart Constant.

The latest public release, **Shirabe-1.1** (backward-compatible with **Shirabe-1** weights), uses a three-stage pipeline (**Rhythm-V3** onset selection with 96-tick grid fusion → whole-song sustain planning → whole-song placement & constrained decoding) that balances rhythm alignment, explicit bar-level structure & dual-channel echo callbacks, and two-hand physical playability across the entire track.

## Key Features

- **End-to-End Whole-Song Generation**: Takes common audio formats (`WAV` / `FLAC` / `MP3` / `OGG`) and a target chart constant (`1.0`–`12.0`), exporting a ready-to-preview `2.aff` chart and aligned `base.ogg` audio.
- **Automatic Tempo & Offset Estimation**: Automatically estimates constant or dynamic BPM and `AudioOffset` from multi-stem audio features, with manual override options via `--bpm`, `--offset`, or `--timing-aff`.
- **Whole-Song Structural Consistency**: Combines whole-song audio self-similarity with long-context decoding so repeated phrases and choruses exhibit natural motif callbacks and mirrored variations.
- **Physically Constrained Decoding & Validation**: Enforces syntax validity, two-hand capacity, spatial collision avoidance, Arc trajectory constraints, and single-hand speed limits during decoding, followed by roundtrip re-parsing and independent validation.
- **Flexible Authoring Controls**:
  - **Clip Generation**: Preview specific sections quickly with `--clip-start-sec` / `--clip-bars`.
  - **Dense Feature Caching**: Reuse extracted audio features across multiple difficulties of the same song with `--cache-dense-features`.
  - **Decoupled Seeds & Plan Reuse**: Independently control sustain planning and placement seeds (`--sustain-plan-seed` / `--placement-seed`) or reuse an existing `sustain_plan.json` (`--sustain-plan`).
  - **Multifinger Mode**: Optionally allow up to 4 simultaneous fingers (`--allow-multifinger`) for high-difficulty charts.

## Installation

Requirements:

- Python **3.12**
- **FFmpeg** available in `PATH` (for audio decoding and `base.ogg` export)
- Matching **PyTorch** and **torchaudio** versions (`2.7` or `2.8`) for your hardware (CUDA GPU recommended; CPU inference is also supported)

Install the package:

```bash
python -m pip install .
```

> **Note**: On first feature extraction, the pipeline downloads upstream audio encoders `htdemucs` (Demucs) and `m-a-p/MERT-v1-95M` (Hugging Face Transformers). MERT requires `trust_remote_code=True`; once cached locally, inference can run offline.

## Model Weights

Model weights are hosted on Hugging Face (see the [Shirabe Collection](https://huggingface.co/collections/SuNR1sE364/shirabe-6b349f1340873a463ec14446) and previous release [SuNR1sE364/Shirabe-1](https://huggingface.co/SuNR1sE364/Shirabe-1)). Download `SuNR1sE364/Shirabe-1.1` directly with the Hugging Face CLI, or place the files manually under `checkpoints/Shirabe-1.1/`:

```bash
hf download SuNR1sE364/Shirabe-1.1 rhythm.pt planner.pt placement.pt --local-dir checkpoints/Shirabe-1.1
```

(Custom paths can also be passed via CLI flags.)

| File | Role | Default Path |
| --- | --- | --- |
| `rhythm.pt` | Stage 1: **Rhythm-V3** onset selection weights | `checkpoints/Shirabe-1.1/rhythm.pt` |
| `planner.pt` | Stage 2: Whole-song sustain (Arc / Hold) planner | `checkpoints/Shirabe-1.1/planner.pt` |
| `placement.pt` | Stage 3: Whole-song placement model | `checkpoints/Shirabe-1.1/placement.pt` |

All checkpoints use PyTorch dictionary format and are loaded with `weights_only=True`.

> **About Rhythm-V3**: Stage 1 onset model **Rhythm-V3** is provided by [Rosemoe](https://github.com/Rosemoe). This repository only provides the inference integration entry point for Rhythm-V3 (`src/shirabe/rhythm/` and `src/shirabe/rhythm_plan.py`); inference and downstream stages load it as a frozen frontend via `--rhythm-checkpoint`.

## Quick Start

### 1. Generate a Full-Song Chart

```bash
shirabe-generate input.wav -c 9.5 --seed 42 -o outputs/demo
```

### 2. Common Usage Examples

**Specify BPM / Offset manually (or reuse an existing Timing track)**

```bash
# Constant BPM and AudioOffset (ms)
shirabe-generate input.flac -c 10.5 --bpm 180 --offset 120 -o outputs/song_105

# Inherit timing() events and AudioOffset from an existing .aff file
shirabe-generate input.flac -c 10.5 --timing-aff timing.aff -o outputs/song_105
```

**Generate a specific clip (fast preview)**

```bash
# Start near 45s (snapped to nearest bar) and generate 16 bars
shirabe-generate input.wav -c 10.0 --clip-start-sec 45 --clip-bars 16 -o outputs/clip_demo
```

**Cache audio features for multi-difficulty generation**

```bash
# First run extracts and saves dense audio features
shirabe-generate input.flac -c 9.0 --cache-dense-features cache/song.npz -o outputs/diff_90

# Subsequent runs reuse the cache, skipping Demucs & MERT extraction
shirabe-generate input.flac -c 10.7 --cache-dense-features cache/song.npz -o outputs/diff_107
```

**Reuse a sustain plan / decouple sampling seeds**

```bash
# Keep sustain plan seed fixed while varying placement seed
shirabe-generate input.wav -c 9.8 --sustain-plan-seed 42 --placement-seed 100 -o outputs/var_a

# Reuse an existing sustain_plan.json (must match the same audio & beat grid)
shirabe-generate input.wav -c 9.8 --sustain-plan outputs/demo/sustain_plan.json --placement-seed 200 -o outputs/var_b
```

**CPU inference & multifinger mode**

```bash
# CPU inference
shirabe-generate input.wav -c 9.0 --device cpu --precision fp32 -o outputs/cpu_demo

# Allow up to 4 simultaneous hands (default enforces strict 2-hand playability)
shirabe-generate input.wav -c 11.2 --allow-multifinger -o outputs/byd_demo
```

### Common CLI Options

| Flag | Description | Default |
| --- | --- | --- |
| `-c, --constant` | Target chart constant (`1.0`–`12.0`) | `9.5` |
| `-o, --output-dir` | Output directory (use a separate folder per run) | Auto |
| `--bpm` / `--offset` | Manual constant BPM / `AudioOffset` (ms) | Auto-estimated |
| `--timing-aff` | Read `timing()` events and `AudioOffset` from an existing `.aff` | None |
| `--tempo-mode` | Auto tempo estimation mode: `auto` / `constant` / `dynamic` | `auto` |
| `--seed` | Default random seed for planning & placement | `42` |
| `--sustain-plan-seed` | Independent seed for sustain planning | Same as `--seed` |
| `--placement-seed` | Independent seed for placement decoding | Same as `--seed` |
| `--sustain-plan` | Load an existing `sustain_plan.json` | None |
| `--rhythm-density` | Onset density scaling factor | `1.0` |
| `--fuse-onsets` / `--no-fuse-onsets` | Fuse high-similarity bars on the 96-tick grid | On (auto-off with `--sustain-plan`) |
| `--allow-multifinger` | Allow up to 4 simultaneous hands | Off (2-hand strict) |
| `--clip-start-sec` / `--clip-bars` | Clip start time (sec) and length (bars) | Full song |
| `--cache-dense-features` | Save/load dense audio feature cache (`.npz`) | None |
| `--device` / `--precision` | Inference device & precision (`bf16` / `fp16` / `fp32`) | `auto` / `bf16` |
| `--checkpoint` / `--planner-checkpoint` / `--rhythm-checkpoint` | Custom checkpoint paths for each stage | `checkpoints/Shirabe-1.1/*.pt` |

Run `shirabe-generate --help` for the full list of options.

## Output Files

Each run writes the following files into the output directory:

- `2.aff`: Standard `.aff` chart file.
- `base.ogg`: Audio file aligned to the exported chart (automatically trimmed in clip mode).
- `2_report.json`: Diagnostic report including checkpoint hashes, tempo estimation, note/NPS statistics, onset alignment, and independent validator results.
- `plan.json` / `sustain_plan.json`: Stage 1 rhythm plan and Stage 2 sustain plan artifacts for inspection or reuse.
- `tokens.json`: Raw chart token sequence produced by Stage 3.

## Custom Data & Training Entry Points

This repository also provides generic data-preparation and training CLI entry points, you can work with your own datasets:

- Default dataset manifest: `data/charts.csv` with columns `song_id,diff_class,chart_constant,chart_path,audio_path` (optional: `bpm_base`, `bpm_str`, `diff_name`), with paths relative to the CSV directory.
- Available CLI entry points:
  - `shirabe-build-dataset`: Parse charts and build vocabulary & dataset index
  - `shirabe-extract-features`: Extract beat-aligned audio features
  - `shirabe-build-sustain`: Extract sustain annotations from chart structure
  - `shirabe-cache-rhythm`: Cache frozen Rhythm-V3 predictions
  - `shirabe-train-planner`: Train the sustain planner model
  - `shirabe-cache-plans`: Cache predicted sustain plans
  - `shirabe-train`: Train the whole-song placement model

Model architecture configs are located at [src/shirabe/configs/Shirabe-1.1.yaml](src/shirabe/configs/Shirabe-1.1.yaml) and [src/shirabe/configs/Shirabe-1.1-planner.yaml](src/shirabe/configs/Shirabe-1.1-planner.yaml) (with `Shirabe-1.yaml` and `Shirabe-1-planner.yaml` retained for backward compatibility). Copy them and pass `--config` along with CLI options to customize training.

## Acknowledgements, Tests & License

- Special thanks to [Rosemoe](https://github.com/Rosemoe) for contributing the Stage 1 onset model **Rhythm-V3**.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

This repository is licensed under the [MIT License](LICENSE). **Rhythm-V3**, upstream pretrained models, weights, audio, and chart files are subject to their respective licenses.
