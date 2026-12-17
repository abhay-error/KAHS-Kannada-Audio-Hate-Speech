<div align="center">

# KAHS — Kannada Audio Hate Speech

**A segment-annotated audio dataset for hate speech detection in Kannada**

[![Code: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Data: CC BY-NC 4.0](https://img.shields.io/badge/data-CC%20BY--NC%204.0-blue.svg)](LICENSE-DATA)
![Language](https://img.shields.io/badge/language-Kannada%20(kn)-orange)
![Task](https://img.shields.io/badge/task-binary%20audio%20classification-purple)
![Python](https://img.shields.io/badge/python-3.10%2B-yellow)

Kannada is spoken by tens of millions of people, yet public speech-moderation resources are scarce.
KAHS gives researchers a small, carefully annotated starting point.

<img src="Images/overview.png" width="720" alt="KAHS overview">

</div>

---

## TL;DR

* **118** Kannada audio clips (**1.82 h**) from public social-media reels, cut into **300** labeled segments
* **Binary task:** `neutral` (0) vs `hate` (1) — hateful *and* offensive speech are merged into `hate`
* Annotations in the **same format as [HateClipSeg](https://github.com/Social-AI-Studio/HateClipSeg)**: video-level CSV + segment-level multi-hot CSV with timestamps
* Reproducible **benchmarks**: 3 classical ML models and 4 fine-tuned speech transformers, with confusion matrices and per-clip predictions committed as proof
* Full **data-collection pipeline** (collect → download → extract → normalise → annotate → segment)

## Dataset at a glance

| | Audio clips | Segments | Total segment audio |
|---|---|---|---|
| `neutral` | 76 | 203 | 114.2 min |
| `hate` | 42 | 97 | 4.4 min |
| **Total** | **118** | **300** | |

Audio-level labels: a clip is `hate` if it contains at least one `hate` segment, else `neutral`.
Source audio totals 1.82 h; segments cover only the annotated spans.

<p align="center">
<img src="Images/class_distribution.png" width="360"> <img src="Images/duration_by_class.png" width="520">
</p>

> ⚠️ **Hate segments are much shorter than neutral ones** (median 2.3 s vs 20.5 s). Duration alone is a strong shortcut — see [Limitations](#limitations).

## Format

```
Dataset/
├── video_level_annotation.csv     # one row per audio clip
├── segment_level_annotation.csv   # multi-hot labels + [start, end] per segment
└── segments_manifest.csv          # seg_000001.wav -> clip id, label, start, end, duration
```

**`video_level_annotation.csv`** — `Video Id`, `Video-Level Label` (`['neutral']` or `['hate']`), `Target Victim` (not annotated in KAHS; always `[]`, kept for HateClipSeg compatibility).

**`segment_level_annotation.csv`** — `Segment-Level Label`: list of multi-hot vectors, index `0: neutral, 1: hate`; `Segment Timestamp`: list of `[start, end]` seconds, sorted by start.

| Video Id | Segment-Level Label | Segment Timestamp |
|---|---|---|
| ig_001 | `[[1,0],[1,0],[0,1],[1,0],[0,1],[1,0]]` | `[[0.0,19.973],[20.478,24.064],[23.881,26.798],…]` |

Ids are `ig_<NNN>` (`ig` = Instagram, `NNN` = clip index). Segments come from manual span annotation (Label Studio), not a fixed grid, so a few neighbouring segments overlap slightly (29 cases).

```python
import pandas as pd, ast
seg = pd.read_csv("Dataset/segment_level_annotation.csv")
labels = seg["Segment-Level Label"].map(ast.literal_eval)
times  = seg["Segment Timestamp"].map(ast.literal_eval)
```

## Benchmark results (binary: Neutral vs Hate)

All numbers below are produced from the per-clip predictions committed in [`results/`](results). Re-generate the figure and table with `python src/evaluation/report.py` (verified to reproduce `macro_f1_summary.csv` exactly).

<p align="center"><img src="results/figures/macro_f1_by_family.png" width="620"></p>

| System | Family | Macro-F1 | Test clips |
|---|---|---|---|
| SVM (RBF) | classical, frozen wav2vec2 embeddings | 0.825 | 56 |
| Random Forest | classical, frozen wav2vec2 embeddings | 0.837 | 56 |
| MLP | classical, frozen wav2vec2 embeddings | 0.873 | 56 |
| Wav2Vec2-base | fine-tuned | 0.812 | 57 |
| WavLM-base+ | fine-tuned | 0.864 | 57 |
| **HuBERT-base** | fine-tuned | **0.897** | 57 |
| XLS-R 300M | fine-tuned | 0.778 | 57 |

Confusion matrices (fine-tuned encoders, test partition) — proof the numbers come from real predictions:

<p align="center"><img src="results/figures/confusion_matrices_finetuned.png" width="720"></p>

Classical models (confusion matrices in `results/classical/<model>/`): MLP 0.890 / Random Forest 0.863 / SVM-RBF 0.850 macro-F1 on the full 60-clip test split (`results/classical/final_model_comparison.csv`).

Full metrics per model: `results/classical/*/metrics.json`, `results/transformers/*/test_metrics.json`, `classification_report.json`, `test_predictions.csv`.

### How to read these numbers

* The test sets are **tiny** (≈56–60 clips, 15–19 of them `hate`). Differences of a few points are within noise; treat the ranking as indicative only.
* Rows come from **different splits/runs** (classical: 60-clip split; transformers: 59-clip split; the table above drops `Offensive`-origin clips so both families are scored on the same Neutral-vs-Hate-speech subset, n = 56/57). Do not read the table as a strict head-to-head.
* Fine-tuned encoders have **high recall but many false positives** (e.g. Wav2Vec2: 10 neutral clips flagged as hate, 0 missed).
* A single seed (42) was used; there are no confidence intervals yet. PRs adding cross-validation are very welcome.

## Quick start

```bash
git clone https://github.com/abhay-error/KAHS-Kannada-Audio-Hate-Speech.git
cd KAHS-Kannada-Audio-Hate-Speech
pip install -r requirements.txt

python src/evaluation/report.py            # rebuild result table + figures from committed predictions
python src/evaluation/dataset_figures.py   # rebuild dataset figures
```

Training/benchmarking needs the segment audio (not distributed, see below):

```bash
export KAHS_CSV=data/segments/labels.csv KAHS_AUDIO_DIR=data/segments
python src/models/benchmark_binary.py      # SVM / RF / MLP on frozen embeddings + fine-tuned encoders
# or open notebooks/binary_transformer_finetuning.ipynb  (set KHS_DATA_DIR)
```

## Repository layout

```
Dataset/                 released annotations (CC BY-NC 4.0)
Images/                  dataset figures
results/
  classical/             SVM / RF / MLP metrics, confusion matrices, predictions, splits
  transformers/          Wav2Vec2 / WavLM / HuBERT / XLS-R metrics, confusion matrices, predictions
  figures/               comparison + confusion + waveform/mel figures
  dataset_analysis/      hate-vs-neutral acoustic feature plots
src/
  extraction/            01 collect -> 02 download -> 03 extract audio -> 04 normalise
                         -> 05 Label Studio JSON -> segments -> 06 release annotations
  models/benchmark_binary.py
  evaluation/            report.py, visualize_dataset.py, dataset_figures.py
notebooks/               data_collection_instagram_pipeline.ipynb (scraping) + binary transformer fine-tuning
```

## Collection & annotation pipeline

```
public reels -> yt-dlp download -> ffmpeg 16 kHz mono WAV -> peak-normalise (+MP3 for annotation)
   -> manual span annotation in Label Studio (Neutral / Hate speech / Offensive)
   -> cut spans (>= 0.5 s) into segments -> merge to binary -> release CSVs
```

Of 303 annotated spans, 300 survive the 0.5 s minimum-duration filter and are released. The annotation was done by a single annotator, so **no inter-annotator agreement is available**.

## Licensing

| What | License |
|---|---|
| Annotations, manifests, results, figures (`Dataset/`, `results/`, `Images/`) | [CC BY-NC 4.0](LICENSE-DATA) — attribution required, non-commercial use only |
| Code (`src/`, `notebooks/`) | [MIT](LICENSE) |
| **Source audio** | **Not included and not licensed here.** It belongs to the original creators. |

Because the underlying content is third-party, the data is released for **non-commercial research**.

## Ethics, intended use & takedown

* Intended for research on **detecting and moderating** hate speech in low-resource languages. Do not use it to profile, target or harass any individual or creator.
* The dataset contains **no raw audio, no creator usernames, no post URLs**. Clip ids are internal indices.
* Labels encode one annotator's judgement of what is hateful or offensive; cultural and dialectal context may be missed.
* Scraping social platforms may violate their terms of use. The extraction code is provided for transparency; you are responsible for complying with applicable terms and laws.
* If you are a creator and want content removed or an annotation corrected, open an issue and it will be handled promptly.

## Limitations

* Small (300 segments, 1.82 h), single annotator, single platform (Instagram), single language.
* Class and duration imbalance: `hate` segments are short (median 2.3 s), `neutral` ones long (20.5 s) — models may partly learn length. Report results with duration-matched evaluation where possible.
* `Offensive` and `Hate speech` are merged; the fine-grained distinction (15 vs 82 segments) is not released.
* No target-victim labels (unlike HateClipSeg).
* Clips come from a limited set of creators; speaker/creator leakage across train/test splits is not controlled.

## Citation

```bibtex
@misc{varun2026kahs,
  title  = {{KAHS}: Kannada Audio Hate Speech Dataset},
  author = {Varun S, Abhay},
  year   = {2026},
  howpublished = {\url{https://github.com/abhay-error/KAHS-Kannada-Audio-Hate-Speech}}
}
```

## Acknowledgements

Annotation file format follows [HateClipSeg](https://github.com/Social-AI-Studio/HateClipSeg). Models: Hugging Face `facebook/wav2vec2-base`, `microsoft/wavlm-base-plus`, `facebook/hubert-base-ls960`, `facebook/wav2vec2-xls-r-300m`. Annotation: [Label Studio](https://labelstud.io/).

If KAHS is useful to you, please ⭐ the repo and open issues/PRs — more annotators, more languages and better splits are the fastest way to improve it.
