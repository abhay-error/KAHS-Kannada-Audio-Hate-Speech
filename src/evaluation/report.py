"""
Kannada binary hate-speech report (Neutral vs Hate speech) - everything in one file.

Produces (in results/figures/):
  waveform_neutral.png, waveform_hate.png        separate waveform images, one per class
  mel_neutral.png,      mel_hate.png             separate mel-spectrogram images, one per class
  macro_f1_by_family.png                         Macro F1 of the 7 systems, grouped by family
  confusion_matrices_finetuned.png               4 fine-tuned encoders, test partition
  macro_f1_summary.csv                           numbers behind the bar chart

Sources
  * Audio + labels : data/segments/labels.csv
  * Fine-tuned encoders (Wav2Vec2, WavLM, HuBERT, XLS-R) : the two notebooks
      Kannada_Hate_Speech_All_Transformers / Kannada_Transformer_Training write their
      per-clip test predictions to results/transformers/<model>/test_predictions.csv
  * Classical models (SVM, RF, MLP on frozen embeddings) :
      results/classical/<model>/test_predictions.csv

Only Neutral and Hate speech clips are used; clips labelled "Offensive" are dropped
from every metric/plot here (the models themselves were trained with Offensive merged
into the positive class by the notebooks).

Usage:  python kannada_hate_report.py
"""
import os

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
# Raw audio is NOT distributed; only needed for the waveform / mel figures.
SEG_DIR = os.environ.get("KAHS_AUDIO_DIR", os.path.join(ROOT, "data", "segments"))
LABELS_CSV = os.environ.get("KAHS_CSV", os.path.join(SEG_DIR, "labels.csv"))
RUNS_DIR = os.path.join(ROOT, "results", "transformers")
CLASSICAL_DIR = os.path.join(ROOT, "results", "classical")
TEST_MANIFEST = os.path.join(CLASSICAL_DIR, "test_manifest.csv")
OUT_DIR = os.environ.get("KAHS_OUT_DIR", os.path.join(ROOT, "results", "figures"))

SR, N_FFT, HOP, N_MELS, FMAX = 16_000, 1024, 256, 128, 8000
CLASS_COLOR = {"Neutral": "#1f77b4", "Hate speech": "#d62728"}
FAMILY_COLOR = {"Classical (frozen embeddings)": "#7f7f7f", "Fine-tuned speech encoders": "#2a9d8f"}

ENCODERS = {"Wav2Vec2": "Wav2Vec2_Base", "WavLM": "WavLM_Base_Plus",
            "HuBERT": "HuBERT_Base", "XLS-R": "XLSR_300M"}
CLASSICAL = {"SVM (RBF)": "SVM_RBF", "Random Forest": "Random_Forest", "MLP": "MLP"}


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------ 1. waveform / mel
def pick_clip(df, label, lo=3.0, hi=6.0):
    """Representative clip: duration in [lo, hi] s and closest to the class median duration."""
    sub = df[df.label == label]
    med = sub.duration.median()
    cand = sub[(sub.duration >= lo) & (sub.duration <= hi)]
    cand = cand if len(cand) else sub
    return cand.iloc[(cand.duration - min(max(med, lo), hi)).abs().argsort().iloc[0]]


def plot_audio_images(df):
    for label, tag in [("Neutral", "neutral"), ("Hate speech", "hate")]:
        row = pick_clip(df, label)
        y, _ = librosa.load(os.path.join(SEG_DIR, row.file), sr=SR, mono=True)
        title = f"{label}  |  {row.file}  ({len(y) / SR:.1f} s)"

        fig, ax = plt.subplots(figsize=(9, 3))
        librosa.display.waveshow(y, sr=SR, ax=ax, color=CLASS_COLOR[label], linewidth=0.7)
        ax.set(title=f"Waveform - {title}", xlabel="Time (s)", ylabel="Amplitude", ylim=(-1, 1))
        ax.grid(alpha=0.25)
        save(fig, f"waveform_{tag}.png")

        S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP,
                                           n_mels=N_MELS, fmax=FMAX)
        S_db = librosa.power_to_db(S, ref=1.0, top_db=80.0)  # fixed ref -> comparable across classes
        fig, ax = plt.subplots(figsize=(9, 3.8))
        img = librosa.display.specshow(S_db, sr=SR, hop_length=HOP, x_axis="time", y_axis="mel",
                                       fmax=FMAX, ax=ax, cmap="magma", vmin=-80, vmax=0)
        ax.set_title(f"Mel spectrogram - {title}")
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
        save(fig, f"mel_{tag}.png")


# ------------------------------------------------------------ 2/3. model results
def load_encoder_preds(folder):
    d = pd.read_csv(os.path.join(RUNS_DIR, folder, "test_predictions.csv"))
    d = d[d.original_label != "Offensive"]               # Neutral vs Hate speech only
    return d["label"].to_numpy(), d["predicted_label"].to_numpy()


def load_classical_preds(folder):
    p = pd.read_csv(os.path.join(CLASSICAL_DIR, folder, "test_predictions.csv"))
    man = pd.read_csv(TEST_MANIFEST)
    assert len(p) == len(man) and (p["actual"].to_numpy() == man["binary_label"].to_numpy()).all(), \
        "classical predictions are not aligned with test_manifest.csv"
    keep = (man["original_label"] != "Offensive").to_numpy()
    return p["actual"].to_numpy()[keep], p["predicted"].to_numpy()[keep]


def collect_results():
    rows, cms = [], {}
    for name, folder in CLASSICAL.items():
        y, p = load_classical_preds(folder)
        rows.append(dict(system=name, family="Classical (frozen embeddings)",
                         macro_f1=f1_score(y, p, average="macro"), n_test=len(y)))
    for name, folder in ENCODERS.items():
        y, p = load_encoder_preds(folder)
        rows.append(dict(system=name, family="Fine-tuned speech encoders",
                         macro_f1=f1_score(y, p, average="macro"), n_test=len(y)))
        cms[name] = confusion_matrix(y, p, labels=[0, 1])
    return pd.DataFrame(rows), cms


def plot_macro_f1(res):
    fams = list(FAMILY_COLOR)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x, ticks, labels, gap = 0, [], [], 0.8
    for fam in fams:
        sub = res[res.family == fam].sort_values("macro_f1")
        start = x
        for _, r in sub.iterrows():
            ax.bar(x, r.macro_f1, color=FAMILY_COLOR[fam], width=0.7)
            ax.text(x, r.macro_f1 + 0.008, f"{r.macro_f1:.3f}", ha="center", fontsize=9)
            ticks.append(x); labels.append(r.system); x += 1
        ax.text((start + x - 1) / 2, 0.96, fam, ha="center", fontsize=10,
                color=FAMILY_COLOR[fam], fontweight="bold")
        x += gap
    lo, hi = res.macro_f1.min(), res.macro_f1.max()
    ax.set_xticks(ticks); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("Macro F1 (test, Neutral vs Hate speech)")
    ax.set_title("Macro F1 across the seven systems, grouped by family")
    ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
    save(fig, "macro_f1_by_family.png")


def plot_confusions(cms):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    names = ["Non-hate", "Hate"]
    for ax, (name, cm) in zip(axes, cms.items()):
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum(1).max())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16,
                        color="white" if cm[i, j] > cm.max() * 0.6 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(names)
        ax.set_yticks([0, 1]); ax.set_yticklabels(names)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True" if name == "Wav2Vec2" else "")
        ax.set_title(f"{name}\nnon-hate→hate: {cm[0, 1]}   hate→non-hate: {cm[1, 0]}", fontsize=10)
    fig.suptitle("Confusion matrices, fine-tuned encoders, test partition", fontsize=13)
    fig.tight_layout()
    save(fig, "confusion_matrices_finetuned.png")


def main():
    if os.path.exists(LABELS_CSV):
        df = pd.read_csv(LABELS_CSV)
        df = df[df.label.isin(["Neutral", "Hate speech"])].reset_index(drop=True)
        print(df.label.value_counts().to_string())
        plot_audio_images(df)
    else:
        print("[skip] raw audio not found -> waveform/mel figures not regenerated")

    res, cms = collect_results()
    os.makedirs(OUT_DIR, exist_ok=True)
    res.round(4).to_csv(os.path.join(OUT_DIR, "macro_f1_summary.csv"), index=False)
    print(res.round(4).to_string(index=False))
    plot_macro_f1(res)
    plot_confusions(cms)
    for k, v in cms.items():
        print(k, v.tolist())


if __name__ == "__main__":
    main()
