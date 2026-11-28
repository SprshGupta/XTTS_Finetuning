# XTTS v2 Fine-Tuning

Fine-tune Coqui **XTTS v2** on custom bilingual (English + Hindi) voice data, then serve the fine-tuned voice through a FastAPI text-to-speech endpoint or a standalone inference script.

![Python](https://img.shields.io/badge/python-3.10-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-torchaudio-ee4c2c) ![Coqui TTS](https://img.shields.io/badge/Coqui%20TTS-XTTS%20v2-black) ![FastAPI](https://img.shields.io/badge/FastAPI-service-009688)

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Directory Structure](#directory-structure)
- [File Reference](#file-reference)
- [Getting Started](#getting-started)
- [How to Run](#how-to-run)
- [API Reference](#api-reference)
- [Configuration](#configuration)
- [Troubleshooting / Notes](#troubleshooting--notes)
- [Credits](#credits)

---

## Overview

XTTS v2 is a multilingual, zero-shot voice-cloning TTS model. Zero-shot cloning from a few seconds of reference audio works, but it often misses a speaker's accent, pacing and pronunciation, especially for Hindi.

This project **fine-tunes the XTTS v2 GPT component** on two custom speaker datasets:

| Dataset | Language | Purpose |
|---|---|---|
| `Pinto` | English (`en`) | English voice |
| `Sanyam` | Hindi (`hi`) | Hindi voice |

The result is one bilingual checkpoint. It is then used:

- by a **FastAPI service** (`/synthesize`) that returns WAV audio, with optional silence trimming and fades. It is suited to voice-bot backends.
- by a **one-shot inference script** that writes a WAV file, which is handy for quick listening tests.

## Key Features

- **Bilingual fine-tuning.** Two LJSpeech-format datasets (English + Hindi) are trained together in a single run.
- **Automatic base-model download.** The XTTS v2 `model.pth`, `vocab.json`, `dvae.pth` and `mel_stats.pth` files are fetched on first run if they are missing.
- **16 kHz training audio config** that matches the source recordings.
- **TensorBoard logging** and periodic checkpointing, with test sentences in both languages generated during evaluation.
- **FastAPI inference service:**
  - The model is loaded once, and the speaker latents are computed once at startup.
  - Request-level control over `temperature`, `speed` and `repetition_penalty`.
  - Optional silence trimming with a configurable threshold and fade-in/out, which avoids clicks.
  - Audio is streamed back as `audio/wav`.
- **DeepSpeed-accelerated inference** (`use_deepspeed=True`) on CUDA.

## Tech Stack

| Layer | Technology |
|---|---|
| Model | Coqui XTTS v2 (GPT + DVAE + HiFi-GAN decoder) |
| Training | Coqui `TTS` + `trainer` (`GPTTrainer`), AdamW, MultiStepLR |
| Inference | PyTorch, torchaudio, DeepSpeed, NumPy |
| Serving | FastAPI, Pydantic, Uvicorn |
| Logging | TensorBoard |
| Hardware | NVIDIA GPU (CUDA) |

## Architecture

```mermaid
flowchart LR
    subgraph Training ["Training: train_gpt_xtts.py"]
        A["Pinto dataset<br/>(en, LJSpeech format)"] --> C["load_tts_samples"]
        B["Sanyam dataset<br/>(hi, LJSpeech format)"] --> C
        D["XTTS v2 base files<br/>model.pth · vocab.json<br/>dvae.pth · mel_stats.pth"] --> E["GPTTrainer<br/>(fine-tune GPT)"]
        C --> E
        E --> F["run/training/&lt;run&gt;/<br/>best_model.pth + config.json"]
    end

    subgraph Inference ["Inference"]
        F --> G["Xtts.load_checkpoint<br/>(DeepSpeed, CUDA)"]
        R["Speaker reference WAV"] --> H["get_conditioning_latents"]
        G --> H
        H --> I["app.py<br/>FastAPI POST /synthesize"]
        H --> J["infer_voicebot.py<br/>→ xtts-ft.wav"]
        I --> K["Trim silence + fade<br/>→ audio/wav stream"]
    end
```

1. **Training** loads both datasets, downloads the base XTTS v2 files if needed, and fine-tunes the GPT component. Checkpoints and the run's `config.json` are written to `run/training/<RUN_NAME>-<date>-<hash>/`.
2. **Inference** loads the fine-tuned checkpoint together with the base `vocab.json`. It computes the speaker conditioning latents once from a reference WAV, then synthesizes text in `en` or `hi`.

## Directory Structure

```text
.
├── README.md
├── .gitignore
├── Xtts_V2_Train_Dir/                     # Training workspace
│   ├── train_gpt_xtts.py                  # ▶ Fine-tuning script (Pinto + Sanyam, bilingual)
│   ├── Adjacent111.wav                    # Sample reference / test audio clip
│   └── run/
│       └── training/
│           └── GPT_XTTS_v2_Bilingual_Pinto_Sanyam-June-14-2025_10+41AM-dbf1a08a/
│               └── config.json            # Saved config of the fine-tuning run (no weights)
└── Xtts_v2_pipiline/                      # Inference / serving pipeline
    ├── app.py                             # ▶ FastAPI TTS service (POST /synthesize, port 8001)
    ├── infer_voicebot.py                  # ▶ One-shot inference → writes xtts-ft.wav
    ├── train_gpt_xtts.py                  # Copy of the training script (same as Xtts_V2_Train_Dir/)
    └── xtts-ft_reverb.wav                 # Sample output from the fine-tuned model
```

> Model weights (`*.pth`), datasets, `__pycache__/` and `.ipynb_checkpoints/` are **not** in the repository. See [.gitignore](.gitignore).

## File Reference

| File | Purpose | How / when to run |
|---|---|---|
| ▶ `Xtts_V2_Train_Dir/train_gpt_xtts.py` | Fine-tunes the XTTS v2 GPT on the Pinto (en) and Sanyam (hi) datasets. Downloads the base model files on first run. | `python train_gpt_xtts.py`, run once per training run on a GPU machine |
| `Xtts_V2_Train_Dir/run/training/<run>/config.json` | The exact config saved by a past training run. Inference loads it. | Not run; referenced by `CONFIG_PATH` |
| ▶ `Xtts_v2_pipiline/app.py` | FastAPI service. It loads the fine-tuned model and speaker latents at startup and serves `POST /synthesize`. | `python app.py` (Uvicorn on `0.0.0.0:8001`) |
| ▶ `Xtts_v2_pipiline/infer_voicebot.py` | Minimal script that synthesizes `TEXT_PROMPT` once and saves `xtts-ft.wav`, with no trimming. | `python infer_voicebot.py` for quick listening tests |
| `Xtts_v2_pipiline/train_gpt_xtts.py` | Duplicate of the training script, so it can be copied into the Coqui recipes folder | Same as above |
| `*.wav` | Small sample clips (a reference clip and a fine-tuned output) | Listen or use as `SPEAKER_REFERENCE` |

## Getting Started

### Prerequisites

- Linux with an **NVIDIA GPU** and CUDA. Inference calls `model.cuda()`, and DeepSpeed needs CUDA.
- **Python 3.10.** Coqui `TTS` supports Python < 3.12.
- About 2 GB of free disk space for the XTTS v2 base files, plus room for checkpoints.

### Install

```bash
git clone https://github.com/SprshGupta/XTTS_Finetuning.git
cd XTTS_Finetuning

python3.10 -m venv .venv
source .venv/bin/activate

pip install TTS            # Coqui TTS (includes the `trainer` package); the maintained fork `coqui-tts` also works
pip install deepspeed fastapi uvicorn pydantic tensorboard
```

> The scripts were originally run from inside a Coqui TTS checkout (`TTS/recipes/ljspeech/xtts_v2/`), which is why the absolute paths look like `/home/ubuntu/coqui_tts/TTS/recipes/...`. Running them from this repo works too once the paths are updated (see [Configuration](#configuration)).

### Prepare the datasets

Each speaker dataset uses the **LJSpeech format**:

```text
Dataset/Pinto/
├── metadata.txt        # one line per clip:  file_id|transcript|normalized_transcript
└── wavs/
    ├── M1_chunk00001.wav
    └── ...
```

- The audio is **16 kHz mono WAV**, which matches `XttsAudioConfig(sample_rate=16000)`.
- `Pinto` holds the English transcripts and `Sanyam` holds the Hindi ones.

### Base model files

You don't need to do anything here. On the first run, `train_gpt_xtts.py` downloads `model.pth`, `vocab.json`, `dvae.pth` and `mel_stats.pth` into `run/training/XTTS_v2_files/`.

## How to Run

### 1. Fine-tune (training)

```bash
cd Xtts_V2_Train_Dir
# edit the dataset paths at the top of train_gpt_xtts.py first
python train_gpt_xtts.py
```

**Outputs**, written to `Xtts_V2_Train_Dir/run/training/`:
- `XTTS_v2_files/`: the downloaded base model
- `GPT_XTTS_v2_Bilingual_Pinto_Sanyam-<date>-<hash>/`: `config.json`, `best_model.pth`, checkpoints and TensorBoard logs

**Monitor training:**

```bash
tensorboard --logdir Xtts_V2_Train_Dir/run/training
```

### 2. Serve the fine-tuned voice (FastAPI)

```bash
cd Xtts_v2_pipiline
# set CONFIG_PATH, TOKENIZER_PATH, XTTS_CHECKPOINT and SPEAKER_REFERENCE in app.py
python app.py              # → http://0.0.0.0:8001
```

Interactive docs: `http://localhost:8001/docs`

### 3. One-shot inference

```bash
cd Xtts_v2_pipiline
# set the same paths plus TEXT_PROMPT / LANGUAGE in infer_voicebot.py
python infer_voicebot.py   # → writes xtts-ft.wav
```

## API Reference

### `POST /synthesize`

Synthesizes speech with the fine-tuned voice and returns a **24 kHz WAV** stream.

| Field | Type | Default | Description |
|---|---|---|---|
| `text` | string | *required* | Text to speak |
| `language` | string | `"hi"` | Language code (`hi`, `en`, …) |
| `temperature` | float | `0.2` | Sampling temperature; lower is more stable |
| `speed` | float | `0.8` | `<1.0` is slower, `>1.0` is faster |
| `repetition_penalty` | float | `1.0` | Discourages repeated tokens |
| `trim_silence` | bool | `true` | Trims leading and trailing silence |
| `trim_threshold` | float | `0.02` | Amplitude threshold used for trimming |
| `fade_duration_ms` | int | `10` | Fade-in/out length after trimming |

**Example**

```bash
curl -X POST http://localhost:8001/synthesize \
  -H "Content-Type: application/json" \
  -d '{
        "text": "नमस्ते, मैं आपकी कैसे मदद कर सकता हूँ?",
        "language": "hi",
        "temperature": 0.2,
        "speed": 0.8,
        "trim_silence": true
      }' \
  --output output.wav
```

**Responses**
- `200`: `audio/wav` body
- `500`: `{"detail": "<error message>"}`

## Configuration

All configuration is in constants at the top of each script; there are no environment variables.

**`train_gpt_xtts.py`**

| Constant | Meaning |
|---|---|
| `RUN_NAME`, `PROJECT_NAME` | Run folder name and TensorBoard project |
| `BATCH_SIZE`, `GRAD_ACUMM_STEPS` | Effective batch size = product of the two (default 2 × 2) |
| `pinto` / `sanyam` (`BaseDatasetConfig`) | Dataset `path`, `meta_file_train` and `language` |
| `SPEAKER_REFERENCES` | Reference clips used for the test sentences during evaluation |
| `GPTArgs(...)` | Conditioning and wav length limits, `max_text_length`, audio-token ids |
| `XttsAudioConfig(...)` | 16 kHz sample rates (match your data) |
| `lr`, `lr_scheduler_params` | `5e-6`, with MultiStepLR milestones at 100k and 200k steps |

**`app.py` / `infer_voicebot.py`**

| Constant | Meaning |
|---|---|
| `CONFIG_PATH` | `config.json` of the fine-tuning run |
| `TOKENIZER_PATH` | `vocab.json` from `XTTS_v2_files/` |
| `XTTS_CHECKPOINT` | `best_model.pth` of the fine-tuning run |
| `SPEAKER_REFERENCE` | WAV used to compute the speaker latents (which voice to clone) |
| `TEXT_PROMPT`, `LANGUAGE`, `TEMPERATURE`, `SPEED`, `REPETITION_PENALTY` | Inference settings (`infer_voicebot.py` only) |

## Troubleshooting / Notes

- **Absolute paths.** Every script points at `/home/ubuntu/coqui_tts/...`. Update them to match your machine before running.
- **Port.** `app.py` listens on **8001**. An old comment at the bottom of the file shows a curl example for port 8000; use 8001.
- **GPU required.** Inference calls `model.cuda()` with `use_deepspeed=True`. On a machine without DeepSpeed, set `use_deepspeed=False`.
- **The saved `config.json` differs from the current script.** It records `batch_size: 4`, `max_text_length: 200` and conditioning lengths of 3–6 s. The current `train_gpt_xtts.py` uses `BATCH_SIZE = 2`, `max_text_length = 512` and 4–15 s, so it reflects later experiments.
- **Some code comments are stale.** For example, `max_conditioning_length = 16000*15` is commented as "6 seconds" but is actually 15 s at 16 kHz.
- **Duplicate training script.** `Xtts_v2_pipiline/train_gpt_xtts.py` is identical to the one in `Xtts_V2_Train_Dir/`, apart from trailing blank lines.
- **No `requirements.txt`.** Install the dependencies listed in [Install](#install).

## Credits

- [Coqui TTS / XTTS v2](https://github.com/coqui-ai/TTS): the base model, the `GPTTrainer` and the original XTTS v2 fine-tuning recipe this training script is adapted from. The XTTS v2 weights are released under the [Coqui Public Model License](https://coqui.ai/cpml), which restricts commercial use.
