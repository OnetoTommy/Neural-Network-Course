# Speech-to-Text Recognition with BiLSTM + CTC

A speech-to-text system that converts spoken English into written text, from an uploaded WAV file or live from the microphone. It uses a **Bidirectional Long Short-Term Memory (BiLSTM)** network trained with **Connectionist Temporal Classification (CTC)** loss, and compares it with a basic RNN baseline. As an extension, it fine-tunes the pretrained **wav2vec 2.0** model on the same 10 hours, which reaches **6.7% test WER** with beam search + a language model (section 16). A **Streamlit** web app lets users upload audio or click a microphone button to speak, then see the transcription, much like the voice input in chat apps.

### Quick start

```bash
pip install -r requirements.txt
python -m src.prepare_data                 # download LibriSpeech (~7 GB) and build the 10 h subset
python -m src.train --model bilstm         # train the main model
python -m src.train --model rnn            # train the baseline
python -m src.evaluate --model bilstm      # test-set WER / CER
python -m src.evaluate --model rnn
python -m src.compare                      # comparison table and plots
# optional: beam search + LM (section 12.1) and wav2vec 2.0 fine-tuning on a GPU (section 12.2)
streamlit run app.py                       # web app at http://localhost:8501
```

Training is much faster on a GPU. To train on Google Colab's free GPU, use [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) (see [Training on Google Colab](#training-on-google-colab)).

---

## Table of Contents

1. [Purpose](#1-purpose)
2. [Problem Statement](#2-problem-statement)
3. [Features](#3-features)
4. [System Pipeline](#4-system-pipeline)
5. [Project Structure](#5-project-structure)
6. [Requirements](#6-requirements)
7. [Installation](#7-installation)
8. [Step 1: Download the Dataset](#8-step-1-download-the-dataset)
9. [Step 2: Audio Preprocessing](#9-step-2-audio-preprocessing)
10. [Step 3: Build the Models](#10-step-3-build-the-models)
11. [Step 4: Train the Models](#11-step-4-train-the-models)
12. [Step 5: Evaluate (WER / CER)](#12-step-5-evaluate-wer--cer)
13. [Step 6: Compare the Models](#13-step-6-compare-the-models)
14. [Step 7: Run the Web Application](#14-step-7-run-the-web-application)
15. [Configuration](#15-configuration)
16. [Results](#16-results)
17. [Troubleshooting](#17-troubleshooting)
18. [References](#18-references)

---

## 1. Purpose

This project builds a speech recognition system with Recurrent Neural Networks (RNNs), specifically a BiLSTM model. It applies RNN concepts to a real-world problem and shows how neural networks process sequential audio data.

## 2. Problem Statement

Speech recognition is hard for several reasons:

- People speak at different speeds and with different accents.
- Audio recordings vary in length.
- Audio frames do not line up one-to-one with output characters.

The project handles these problems in two ways:

- A **BiLSTM** learns temporal patterns in the audio features, using both past and future context.
- **CTC loss** trains the model without needing manually aligned audio and text.

## 3. Features

| # | Feature | Description |
|---|---------|-------------|
| 1 | Audio Input | Two ways to give audio: **(a) Upload** short English audio files in WAV format, or **(b) Live voice**: click a microphone button, speak, and get the text |
| 2 | Audio Preprocessing | Resample to 16 kHz mono and extract Log-Mel spectrogram features |
| 3 | Speech Recognition | A BiLSTM processes the features and outputs English text |
| 4 | Model Training | Train on about 10 hours of LibriSpeech, with separate validation and test splits |
| 5 | Model Evaluation | Measure accuracy with Word Error Rate (WER) and Character Error Rate (CER) |
| 6 | Web Application | A Streamlit interface to upload audio or record from the microphone, and view transcriptions |
| 7 | Model Comparison | Compare a basic RNN with a BiLSTM to study recurrent architectures |
| 8 | Better Decoding | Beam search + LibriSpeech 3-gram language model, tuned on dev-clean (optional) |
| 9 | Transfer Learning | Fine-tune the self-supervised wav2vec 2.0 model with CTC on the same 10 hours (optional) |

## 4. System Pipeline

### 4.1 Project Workflow

The full workflow has two phases. In the **offline training phase**, you build and compare the models. In the **online inference phase**, the web app uses the best model to turn speech into text.

```mermaid
flowchart TD
    subgraph P1["Phase 1: Offline Training"]
        A["LibriSpeech dataset"] --> B["Split data<br/>Train: 10h subset of train-clean-100<br/>Valid: dev-clean | Test: test-clean"]
        B --> C["Audio preprocessing<br/>16 kHz mono, 80-bin Log-Mel, normalize"]
        B --> D["Text preprocessing<br/>transcript to character indices"]
        C --> E["SpecAugment<br/>(training only)"]
        E --> F["Batching<br/>pad sequences, keep true lengths"]
        D --> F
        F --> G1["Basic RNN<br/>(baseline)"]
        F --> G2["BiLSTM<br/>(main model)"]
        G1 --> H["Train with CTC loss<br/>AdamW, gradient clipping, early stopping"]
        G2 --> H
        H --> I["Validate each epoch<br/>WER / CER on dev-clean"]
        I -->|"not converged"| H
        I -->|"best checkpoint"| J["Saved models<br/>checkpoints/*.pt"]
        J --> K["Evaluate on test-clean<br/>WER / CER"]
        K --> L["Compare RNN vs. BiLSTM<br/>metrics table and plots"]
    end

    subgraph P2["Phase 2: Online Inference (Streamlit app)"]
        U1["🎤 Live voice<br/>st.audio_input"] --> V["WAV audio bytes"]
        U2["📁 Upload WAV file<br/>st.file_uploader"] --> V
        V --> W["Same preprocessing<br/>16 kHz mono, Log-Mel, normalize"]
        W --> X["Selected model<br/>BiLSTM or RNN"]
        X --> Y["Greedy CTC decoding<br/>merge repeats, remove blanks"]
        Y --> Z["Show transcription<br/>and history"]
    end

    J -.->|"load best model"| X
```

> GitHub renders Mermaid diagrams automatically. To see it in VS Code's Markdown preview, install the **Markdown Preview Mermaid Support** extension. To export it as an image for your report, paste the code block into https://mermaid.live and download a PNG or SVG.

### 4.2 Inference Pipeline (inside the model)

```
 WAV upload  ─┐
              ├──►  audio bytes (WAV)
 Microphone  ─┘
    │
    ▼
┌──────────────────────────┐
│ Preprocessing             │  resample → 16 kHz, convert to mono,
│                           │  80-bin Log-Mel spectrogram, normalize
└──────────────────────────┘
    │  (time × 80 features)
    ▼
┌──────────────────────────┐
│ (Optional) Conv front-end │  downsamples time, extracts local patterns
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│ BiLSTM layers (×3)        │  forward + backward context
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│ Linear + Log-Softmax      │  probability over characters + CTC blank
└──────────────────────────┘
    │
    ▼
┌──────────────────────────┐
│ CTC decoding (greedy)     │  merge repeats, remove blanks
└──────────────────────────┘
    │
    ▼
 "HELLO WORLD"
```

## 5. Project Structure

```
Project/
├── README.md
├── requirements.txt
├── config.yaml                 # Hyperparameters and paths
├── config_wav2vec2.yaml        # Settings for fine-tuning wav2vec 2.0 (section 12.2)
├── app.py                      # Streamlit web application (live voice + WAV upload)
├── data/                       # LibriSpeech, manifests and lm/ (created by prepare_data / prepare_lm, git-ignored)
├── checkpoints/                # <model>_best.pt / <model>_last.pt (created by train, git-ignored)
├── results/                    # Histories, test metrics, predictions, comparison plots
├── notebooks/
│   ├── train_colab.ipynb       # Step-by-step training on Google Colab's free GPU
│   └── exploration.ipynb       # Data exploration and visualization
└── src/
    ├── __init__.py
    ├── config.py               # Config loading, device selection, seeding
    ├── prepare_data.py         # Download LibriSpeech, build manifests and the 10-hour subset
    ├── text.py                 # Character vocabulary, text ↔ index encoding
    ├── features.py             # Audio loading, resampling, Log-Mel extraction, SpecAugment
    ├── dataset.py              # Dataset, length-bucketed batching, collate_fn
    ├── models.py               # RNNModel (baseline), BiLSTMModel and Wav2Vec2CTC (fine-tuned wav2vec 2.0)
    ├── engine.py               # Shared training / evaluation loops
    ├── decode.py               # Greedy CTC decoder and beam search decoder (pyctcdecode)
    ├── lm.py                   # Picks the language model file and alpha / beta for beam search
    ├── prepare_lm.py           # Download the LibriSpeech 3-gram language model
    ├── tune_lm.py              # Tune alpha / beta on dev-clean
    ├── metrics.py              # WER / CER computation
    ├── train.py                # Training with CTC loss, checkpoints, early stopping, resume
    ├── evaluate.py             # Evaluate a checkpoint on the test set
    ├── compare.py              # Compare RNN vs. BiLSTM, make plots
    ├── inference.py            # Load a checkpoint and transcribe audio (used by app and CLI)
    └── transcribe.py           # Transcribe WAV files from the command line
```

## 6. Requirements

- Python 3.10–3.12
- A GPU is recommended for training (NVIDIA CUDA, or MPS on Apple Silicon). CPU works but is slow. The web app runs fine on CPU.
- About 13 GB of free disk space for the dataset

All packages are listed in [requirements.txt](requirements.txt): PyTorch, torchaudio, soundfile (audio I/O), jiwer and rapidfuzz (WER / CER), matplotlib, pandas, tqdm, PyYAML, and Streamlit 1.40+ (needed for `st.audio_input`, the microphone widget).

> **Intel Macs:** the newest PyTorch for Intel Macs is 2.2.2. It needs Python 3.12 or older and numpy < 2. `requirements.txt` pins numpy < 2 on Intel Macs automatically, but you must create the environment with Python ≤ 3.12 (for example `conda create -n speech python=3.10`). PyTorch can't be installed on Python 3.13 on an Intel Mac.

## 7. Installation

```bash
# 1. Go to the project folder
cd Project

# 2. Create and activate a virtual environment (Python 3.10–3.12)
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
#    or with conda (recommended on Intel Macs):
#    conda create -n speech python=3.10 && conda activate speech

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Check that PyTorch can see your hardware
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| MPS:', torch.backends.mps.is_available())"
```

## 8. Step 1: Download the Dataset

The project uses [LibriSpeech](https://www.openslr.org/12), a corpus of read English speech sampled at 16 kHz.

| Split | Source subset | Size used | Purpose |
|-------|---------------|-----------|---------|
| Train | `train-clean-100` | ~10 hours (random subset of ~2,850 utterances) | Training |
| Validation | `dev-clean` | ~5.4 hours | Model selection, early stopping |
| Test | `test-clean` | ~5.4 hours | Final WER / CER |

One command downloads, extracts and indexes everything:

```bash
python -m src.prepare_data                 # downloads ~7 GB from openslr.org
python -m src.prepare_data --mirror cn     # use a mirror if the main site is slow (cn / eu; cn was fastest on Colab)
```

It writes **manifests** (CSV files with `id, path, duration, text`) to `data/manifests/`:

| File | Contents |
|------|----------|
| `train-clean-100.csv`, `dev-clean.csv`, `test-clean.csv` | Every clip in each split |
| `train_10h.csv` | The fixed 10-hour training subset |

**How the 10-hour subset is built:** clips longer than `max_duration` (16 s) are skipped. The rest of `train-clean-100` is shuffled with a fixed seed (`seed: 42`), and clips are kept until the total reaches 10 hours. The same seed always gives the same subset, so results are reproducible.

If you already downloaded the `.tar.gz` files from https://www.openslr.org/12 by hand, extract them into `data/` (giving `data/LibriSpeech/<split>/...`) and run `python -m src.prepare_data --skip-download`.

## 9. Step 2: Audio Preprocessing

All audio (training data, uploaded files, and live microphone recordings) goes through the same steps in `src/features.py`:

1. **Load** the WAV file.
2. **Convert to mono** by averaging the channels if there is more than one.
3. **Resample to 16 kHz** if needed.
4. **Extract an 80-bin Log-Mel spectrogram** (25 ms window, 10 ms hop).
5. **Normalize** each utterance to zero mean and unit variance.
6. **(Training only) SpecAugment**: random time and frequency masking to reduce overfitting.

The core of `FeatureExtractor` in [src/features.py](src/features.py):

```python
def load_audio(self, source):                    # file path, or BytesIO from an upload / mic recording
    data, sr = sf.read(source, dtype="float32", always_2d=True)   # soundfile: WAV and FLAC
    wav = torch.from_numpy(data.mean(axis=1))                     # mono
    if sr != self.sample_rate:
        wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, self.sample_rate).squeeze(0)
    return wav

def features_from_waveform(self, wav):
    feats = torch.log(self.mel(wav) + 1e-6)                       # (n_mels, time)
    feats = (feats - feats.mean()) / (feats.std() + 1e-5)
    return feats.transpose(0, 1)                                  # (time, n_mels)
```

Audio is read with `soundfile` rather than `torchaudio.load`, because newer torchaudio versions have moved audio loading out of the library. torchaudio is still used for the Mel spectrogram, resampling and SpecAugment.

**Text processing** (`src/text.py`): transcripts become sequences of character indices. The vocabulary is:

```
index 0      → <blank>  (CTC blank)
index 1      → ' '      (space)
index 2      → '        (apostrophe)
index 3..28  → A–Z
```

**Batching** (`src/dataset.py`): utterances have different lengths, so `collate_fn` pads features and labels within each batch and keeps the true lengths for CTC loss. `BucketBatchSampler` groups clips of similar length into the same batch, which reduces padding and speeds up training.

## 10. Step 3: Build the Models

Both models in [src/models.py](src/models.py) share the same input (Log-Mel features), the same optional stride-2 conv front-end, and the same output (log-probabilities over 29 classes). Only the recurrent layer differs, which keeps the comparison fair.

| | `RNNModel` (baseline) | `BiLSTMModel` (main model) |
|---|---|---|
| Recurrent layer | `nn.RNN`, tanh, 3 layers, hidden 256 | `nn.LSTM(bidirectional=True)`, 3 layers, hidden 256 per direction |
| Reads the audio | Left to right only | Both directions |
| Parameters (default config) | ~0.38 M | ~3.9 M |

The shared forward pass:

```python
def forward(self, x, lengths):                  # x: (B, T, 80), lengths: (B,)
    if self.frontend is not None:
        x, lengths = self.frontend(x, lengths)  # stride 2: T -> ceil(T / 2), lengths updated to match
    packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
    out, _ = self.rnn(packed)                   # packing keeps padding out of the backward direction
    out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
    return self.fc(out).float().log_softmax(-1), lengths
```

> With the default config the BiLSTM has about 10× more parameters than the RNN. For a comparison at similar size, give the RNN a larger hidden size under `model.rnn` in `config.yaml` (for example `rnn: {hidden_size: 768}` gives about 3 M parameters). Report the parameter count of each model either way.

## 11. Step 4: Train the Models

Train with `nn.CTCLoss(blank=0, zero_infinity=True)`. CTC needs inputs shaped `(time, batch, classes)`:

```python
log_probs, out_lengths = model(feats, feat_lengths)   # (B, T, C)
loss = ctc(log_probs.transpose(0, 1),                 # (T, B, C)
           labels, out_lengths, label_lengths)
```

Training settings (all in `config.yaml`):

| Setting | Value |
|---------|-------|
| Optimizer | AdamW, peak lr = 1e-3 (OneCycle), weight decay = 1e-5 |
| LR schedule | OneCycleLR (warm-up for the first 15% of steps, then cosine decay) |
| Batch size | 16 (lower it if you run out of memory) |
| Epochs | 40, with early stopping |
| Gradient clipping | max norm = 5.0 (important for RNNs) |
| Early stopping | After at least 15 epochs, stop when neither validation WER nor validation loss has improved for 8 epochs |
| Mixed precision | On for CUDA GPUs (`amp: true`), off on CPU / MPS |

Run training:

```bash
python -m src.train --model bilstm        # main model
python -m src.train --model rnn           # baseline

# Quick smoke test (a few minutes on CPU) to check everything runs before a long training run:
python -m src.train --model bilstm --epochs 1 --max-train-utts 64 --max-valid-utts 32 \
    --checkpoint-dir /tmp/smoke_ckpt --results-dir /tmp/smoke_results
```

Each run:

- Saves the best checkpoint (lowest validation WER) to `checkpoints/<model>_best.pt`. Evaluation and the app use this file.
- Saves `checkpoints/<model>_last.pt` after every epoch, including the optimizer state. Add `--resume` to continue from it after an interruption, keeping the same `--epochs`.
- Logs training loss, validation loss, validation WER and CER, learning rate and epoch time to `results/<model>_history.csv`.
- Prints a few example predictions next to the reference text each epoch, so you can check progress.

Command-line options such as `--epochs`, `--batch-size`, `--lr`, `--device`, `--data-root`, `--checkpoint-dir` and `--results-dir` override `config.yaml`. Run `python -m src.train --help` for the full list.

> **Tip:** In the first few epochs the model often outputs only blanks (empty strings). This is normal for CTC. Real words usually start to appear after several epochs.

### Training on Google Colab

On CPU, a full training run can take many hours (roughly 15–30 minutes per BiLSTM epoch on an Intel Mac). A free Colab T4 GPU is much faster.

1. Upload the `Project` folder (without `data/`) to Google Drive as `MyDrive/Project`.
2. Open [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) in Colab, and choose **Runtime → Change runtime type → T4 GPU**.
3. Run the cells from top to bottom. The dataset downloads to Colab's local disk. Checkpoints and results are saved to your Drive, so a disconnect doesn't lose progress: rerun the setup cells and the training cell, and `--resume` picks up from the last finished epoch.
4. Download `checkpoints/` and `results/` from Drive into your local project folder, then run the app locally.

## 12. Step 5: Evaluate (WER / CER)

**Decoding:** greedy CTC decoding takes the most likely class at each frame, merges repeated characters, and removes blanks.

```python
def _collapse(indices):                 # indices = argmax class per frame
    out, prev = [], None
    for i in indices:
        if i != prev and i != BLANK_IDX:
            out.append(IDX2CHAR[i])
        prev = i
    return " ".join("".join(out).split())
```

**Metrics** ([src/metrics.py](src/metrics.py)):

- **WER (Word Error Rate)** = (Substitutions + Deletions + Insertions) / number of reference words
- **CER (Character Error Rate)**: the same formula, counted at character level

Lower is better for both. Both are corpus-level: total edits over all utterances divided by total reference length, the same definition `jiwer` uses.

```bash
python -m src.evaluate --model bilstm     # uses checkpoints/bilstm_best.pt on test-clean
python -m src.evaluate --model rnn
```

Results are saved to `results/<model>_test_metrics.json` (WER, CER, parameter count, best epoch, real-time factor), and per-utterance predictions to `results/<model>_test_predictions.csv`. Use `--checkpoint` or `--split` to evaluate a different file or split.

### 12.1 Optional: beam search + language model

Greedy decoding picks each frame's best character on its own, so it often produces words that sound right but are misspelled, such as `COMFORTABLE` → `COMTILE`. **Beam search** keeps the `beam_width` (50) best partial transcripts. A **word language model** (the official LibriSpeech 3-gram from [OpenSLR 11](https://www.openslr.org/11/), trained on books that exclude the dev / test sets) rescores them:

```
score(text) = log P_acoustic(text) + alpha · log P_LM(text) + beta · (number of words)
```

`alpha` sets how much to trust the LM. `beta` is a bonus per word, so the LM does not favor short outputs. No retraining is needed: the same checkpoints are decoded differently.

```bash
pip install pyctcdecode https://github.com/kpu/kenlm/archive/master.zip   # Python <= 3.12; kenlm compiles from source
# Python 3.13 (e.g. current Colab): the bundled C++ file is too old, so regenerate it with Cython first:
#   pip install --no-deps pyctcdecode pygtrie   # --no-deps: pyctcdecode pins numpy<2 but works with numpy 2
#   pip install "cython>=3" && git clone --depth 1 https://github.com/kpu/kenlm
#   cd kenlm && cython --cplus -3 python/kenlm.pyx -o python/kenlm.cpp && pip install . && cd ..
python -m src.prepare_lm --mirror cn                 # -> data/lm/3-gram.pruned.1e-7.arpa (~35 MB download)
python -m src.tune_lm --model bilstm                 # grid search alpha / beta on 500 dev-clean clips
python -m src.evaluate --model bilstm --decoder beam # test-clean with beam search + LM
python -m src.evaluate --model bilstm --decoder beam --lm none   # beam search without LM (ablation)
python -m src.compare                                # adds test_wer_lm / test_cer_lm columns
```

- `tune_lm` saves the best pair to `results/<model>_lm_params.json`. `evaluate`, `transcribe --decoder beam` and the web app pick it up automatically. `--alpha` / `--beta` override it.
- Tuning is done on **dev-clean**, so test-clean remains an unbiased estimate.
- Beam results are written with a suffix (`<model>_test_metrics_beam_lm.json`, `<model>_test_predictions_beam_lm.csv`), so the greedy results are kept.

### 12.2 Optional: fine-tune a self-supervised model (wav2vec 2.0)

Our models learn everything from 10 hours of transcribed audio. **wav2vec 2.0** first learns speech representations from **960 hours of audio without transcripts** (self-supervised pretraining: it masks parts of the latent speech features and learns to identify the right ones). Fine-tuning it with CTC on the same 10 hours shows how much pretraining helps when labels are scarce.

| | BiLSTM | wav2vec 2.0 (base) |
|---|---|---|
| Input | 80-bin Log-Mel | raw 16 kHz waveform (normalized) |
| Encoder | 3 BiLSTM layers, trained from scratch | frozen CNN feature encoder + 12 Transformer layers, pretrained |
| Output | 29 characters, CTC | the same 29 characters, CTC (new linear head) |
| Parameters | 3.9 M | 94 M (90 M trainable) |
| Labeled data | 10 h | the same 10 h |

Everything else is shared: `src/train.py`, the decoders (greedy and beam search + LM), `src/evaluate.py`, `src/tune_lm.py`, `src/compare.py` and the app. Only [config_wav2vec2.yaml](config_wav2vec2.yaml) differs (features `type: waveform`, peak LR 1e-4, batch 8, gradient clip 1.0, 25 epochs).

```bash
pip install "transformers>=4.40,<5"     # preinstalled on Colab
python -m src.train --model wav2vec2 --config config_wav2vec2.yaml        # GPU needed (Colab T4)
python -m src.evaluate --model wav2vec2                                   # greedy
python -m src.tune_lm --model wav2vec2 && python -m src.evaluate --model wav2vec2 --decoder beam
python -m src.compare                                                     # adds a wav2vec 2.0 row
```

- On Colab, use section **7c** of [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb).
- Checkpoints are large: `wav2vec2_best.pt` is ~360 MB and `wav2vec2_last.pt` ~1.1 GB (it includes the optimizer state for `--resume`).
- Downloading the pretrained weights needs **torch ≥ 2.6** (a `transformers` security rule for `.bin` files), so fine-tune on Colab. Running a fine-tuned `wav2vec2_best.pt` in the app works with older torch, for example 2.2.2 on Intel Macs, because the model is rebuilt from the configuration stored in the checkpoint.
- The app lists **wav2vec 2.0** first in the model menu when `checkpoints/wav2vec2_best.pt` exists.
- Our run (Colab T4, ~200 s per epoch): the CTC blank plateau lasted only 2 epochs, validation WER was 29% at epoch 3 and 9.15% at its best (epoch 22 of 23). Test-clean WER: **9.4% greedy, 6.7% with beam search + LM** (alpha 0.7, beta 2.0). See section 16.

## 13. Step 6: Compare the Models

```bash
python -m src.compare
```

This script reads the saved histories and test metrics and produces:

- `results/comparison.csv`: a table of WER, CER (greedy and, if available, beam search + LM), parameter count, training time per epoch, and inference speed
- `results/loss_curves.png`: training and validation loss for every trained model
- `results/wer_curves.png`: validation WER per epoch for every trained model

The wav2vec 2.0 row and curves are added automatically once `wav2vec2_history.csv` and its test metrics exist.

**For a fair comparison:** use the same data, features, epochs, optimizer, and similar parameter counts. Report the parameter count of each model.

**Points to discuss in the report:**

- Vanishing gradients in the basic RNN compared with LSTM gating
- How bidirectional context (future frames) helps recognize characters
- Training stability and convergence speed
- Common errors, such as similar-sounding words and word boundaries

## 14. Step 7: Run the Web Application

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

The app has two input modes, shown as two tabs:

| Tab | How it works | Streamlit widget |
|-----|--------------|------------------|
| 🎤 **Live Voice** | Click the mic button, speak, click again to stop. The recording is transcribed right away. | `st.audio_input` |
| 📁 **Upload File** | Choose a `.wav` file from your computer. | `st.file_uploader` |

Both tabs produce WAV bytes, which go through the same `transcribe()` function in [src/inference.py](src/inference.py). The app also:

1. Transcribes a recording or upload as soon as it arrives, and plays uploads back with `st.audio`.
2. Lets the user choose a model (wav2vec 2.0, BiLSTM or Basic RNN) from the sidebar. It lists whichever of `checkpoints/wav2vec2_best.pt`, `checkpoints/bilstm_best.pt` and `checkpoints/rnn_best.pt` exist, and shows each model's best epoch, validation WER and parameter count.
3. Has a sidebar switch for **beam search + language model** (section 12.1). It is on by default when `pyctcdecode`, `kenlm` and `data/lm/` are available; otherwise the sidebar says what is missing and the app uses greedy decoding.
4. Runs the same preprocessing as training (16 kHz mono, then Log-Mel, or the normalized raw waveform for wav2vec 2.0).
5. Shows the transcription and, optionally, the Log-Mel spectrogram (sidebar toggle).
6. Keeps a history of past transcriptions in `st.session_state`, so it feels like a chat.

Each model is loaded once and cached with `@st.cache_resource`. It reloads automatically if the checkpoint file changes. If no checkpoint exists yet, the app shows how to train one instead of crashing. To load checkpoints from another folder, set `CHECKPOINT_DIR=/path/to/checkpoints` before `streamlit run app.py`.

You can also transcribe files from the command line:

```bash
python -m src.transcribe --audio path/to/audio.wav
python -m src.transcribe --checkpoint checkpoints/rnn_best.pt --audio a.wav b.wav
```

> **Note on the microphone:** browsers only allow mic access on `localhost` or an `https://` site. Running `streamlit run app.py` locally works. If you deploy the app, it must be served over HTTPS. The browser asks for mic permission the first time.

### Optional extension: real-time streaming

`st.audio_input` is "record, then transcribe", which is how the voice buttons in chat apps usually work. If you want words to appear *while* you are still speaking, you can use the [`streamlit-webrtc`](https://github.com/whitphx/streamlit-webrtc) package. It streams audio frames from the browser, and you can transcribe a sliding window (for example, the last 3–5 seconds) every second or so. This is harder to build, and a BiLSTM needs the future context of the whole window, so the text may change as more audio arrives. Treat it as a bonus feature after the main app works.

## 15. Configuration

All settings live in [config.yaml](config.yaml):

| Section | Key settings |
|---------|--------------|
| `data` | `root` (where LibriSpeech and manifests go), the three split names, `train_hours: 10`, `max_duration: 16.0`, `seed: 42` |
| `features` | `sample_rate: 16000`, `n_mels: 80`, 25 ms window / 10 ms hop, SpecAugment on/off and mask sizes |
| `model` | `hidden_size: 256`, `num_layers: 3`, `dropout: 0.3`, `conv_frontend: true`, plus optional per-model overrides under `rnn:` / `bilstm:` |
| `training` | `batch_size`, `epochs`, `lr`, `weight_decay`, `grad_clip`, `early_stopping_patience`, `min_epochs`, `num_workers`, `amp`, `device: auto` |
| `decoding` | `beam_width: 50`, `lm: medium` (or `small` / `none`), default `alpha` / `beta`, `num_workers` |
| `paths` | `checkpoint_dir: checkpoints`, `results_dir: results` |

Each checkpoint stores the feature and model settings it was trained with, so evaluation and the app always rebuild the model and preprocessing exactly as they were during training, even if you change `config.yaml` later.

## 16. Results

test-clean (2,620 clips, 5.4 h), the same 10 hours of transcribed training data for every model, Colab T4:

| Model | Params | Epochs | Test WER ↓ (greedy) | Test CER ↓ (greedy) | Test WER ↓ (beam + LM) | Test CER ↓ (beam + LM) | Time / epoch |
|-------|--------|------|------|------|------|------|------|
| Basic RNN | 376,589 | 40 | 87.3% | 40.5% | 69.4% | 38.9% | 58 s |
| BiLSTM | 3,880,461 | 40 | 54.5% | 19.7% | 30.8% | 14.1% | 73 s |
| wav2vec 2.0 (fine-tuned) | 90,193,565 | 23 | 9.4% | 2.8% | **6.7%** | **2.2%** | 200 s |

Parameter counts are trainable parameters (wav2vec 2.0 has 94 M in total; its CNN feature encoder is frozen).

**Beam search + LM.** Beam search (width 50) + the LibriSpeech 3-gram LM, with alpha / beta tuned per model on 500 dev-clean clips, cuts the BiLSTM's WER by 23.7 points (43% relative) and wav2vec 2.0's by 2.7 points (29% relative), without retraining. Typical fixes: `POR ALISE` → `POOR ALICE`, `WILL YOU FORGEITE ME NOW` → `WILL YOU FORGIVE ME NOW`. It cannot help with rare names (`MARIE` → `MARY`, `VENICE` → `VINES`) or when the acoustic output is far off (`PAUL STICKS TO HIS THEME` → `POSTIXTRUS THEN`).

**Pretraining.** With exactly the same labels, wav2vec 2.0 + LM makes 4.6× fewer word errors than the BiLSTM + LM. Self-supervised pretraining on 960 h of unlabeled audio has already taught it what speech sounds like, so the 10 hours only need to teach the mapping to characters:

| Reference | BiLSTM, greedy | BiLSTM + LM | wav2vec 2.0 + LM |
|---|---|---|---|
| WEREN'T YOU HAPPY THEN AT ALL | WORE TYO HAPPY TEN AT AL | WHERE TWO HAPPY MEN AT ALL | WEREN'T YOU HAPPY THEN AT ALL |
| MOTHER DEAR FATHER DO YOU HEAR ME | MOTHER TDERFATHER DOO HER MY | MOTHER THERE FATHER TO HEAR ME | MOTHER DEAR FATHER DO YOU HEAR ME |
| PAUL STICKS TO HIS THEME | POSTIXTRUS THIN | POSTIXTRUS THEN | PALL STICKS TO HIS THEME |

For reference, the wav2vec 2.0 paper reports about 4–5% test-clean WER for the base model fine-tuned on 10 h with a 4-gram LM; our smaller 3-gram LM and shorter training explain most of the gap.

> **What to expect:** with only ~10 hours of data, a character-level model with greedy decoding will have a fairly high WER. CER is usually much lower and is a better sign that the model is learning. The BiLSTM should clearly beat the basic RNN on both metrics, and a pretrained model such as wav2vec 2.0 should beat both by a wide margin.

## 17. Troubleshooting

| Problem | Likely cause / fix |
|---------|--------------------|
| Loss is `inf` or `nan` | Use `zero_infinity=True` in CTCLoss. Make sure each `input_length` (after conv downsampling) is at least as long as its `target_length`. Lower the learning rate. |
| Model outputs only empty strings | Normal early in training. If it lasts more than about 10 epochs, check the learning rate, label encoding, and the `(T, B, C)` input shape for CTC. |
| Out of memory | Reduce batch size, filter out very long utterances (e.g., over 15 s), or reduce `hidden_size`. |
| Training is very slow | Use a GPU or MPS, sort batches by length, add the stride-2 conv front-end, and set `num_workers` in the DataLoader. |
| Uploaded audio gives bad results | Check that the file is resampled to 16 kHz mono and normalized the same way as the training data. Long silences or background noise also hurt accuracy. |
| Mic button does nothing / no permission prompt | Open the app at `http://localhost:8501` (not a LAN IP) or over HTTPS. Allow microphone access in browser and OS settings (macOS: System Settings → Privacy & Security → Microphone). Update Streamlit to 1.40 or newer. |
| Live recordings transcribe worse than test files | Microphone audio is noisier than LibriSpeech and may have a different volume. Speak clearly and close to the mic, trim silence at the start and end, and consider adding noise or volume augmentation during training. |
| `pip install` of kenlm fails with `_PyGC_FINALIZED` / `_PyDict_SetItem_KnownHash` errors | You are on Python 3.13. Use the Cython regeneration commands in section 12.1. |
| `pip install` of kenlm fails (other errors) | It compiles C++: install a compiler first (macOS: `xcode-select --install`; Ubuntu: `apt install build-essential cmake`). Without kenlm, `--decoder beam --lm none` still works, and the app falls back to greedy decoding. |
| `Language model not found` | Run `python -m src.prepare_lm` (use the same `--data-root` as for the dataset). |
| `CTCLoss` not supported on MPS | Compute the loss on CPU: `ctc_loss(log_probs.cpu(), ...)`. |

## 18. References

- Graves, A. et al. (2006). *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks.* ICML.
- Graves, A., Mohamed, A., Hinton, G. (2013). *Speech Recognition with Deep Recurrent Neural Networks.* ICASSP.
- Panayotov, V. et al. (2015). *LibriSpeech: An ASR Corpus Based on Public Domain Audio Books.* ICASSP.
- Park, D. et al. (2019). *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition.* Interspeech.
- Baevski, A. et al. (2020). *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.* NeurIPS.
- Heafield, K. (2011). *KenLM: Faster and Smaller Language Model Queries.* WMT.
- pyctcdecode (CTC beam search with KenLM): https://github.com/kensho-technologies/pyctcdecode
- PyTorch `CTCLoss`: https://pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html
- LibriSpeech download page (OpenSLR SLR12): https://www.openslr.org/12
- Streamlit: https://docs.streamlit.io
