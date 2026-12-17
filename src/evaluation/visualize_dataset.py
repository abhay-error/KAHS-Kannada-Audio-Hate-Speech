"""
Waveform + mel-spectrogram comparison of Hate vs Non-hate speech.

Outputs (in OUT_DIR):
  1. sample_waveform_mel_pairs.png  - N example clips per class: waveform on top, mel below
  2. class_mean_mel.png             - class-average mel spectrograms + (hate - non-hate) difference
  3. mel_band_profile.png           - mean energy per mel band (+/- std) for each class
  4. feature_distributions.png      - boxplots of RMS, peak, ZCR, spectral centroid, etc.
  5. feature_summary.csv            - per-class stats + Mann-Whitney U p-values

Usage:
  python visualize_hate_vs_nonhate.py
  python visualize_hate_vs_nonhate.py --include-offensive --n-samples 4
"""
import argparse
import os

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.environ.get("KAHS_AUDIO_DIR", os.path.join(HERE, "..", "..", "data", "segments"))
CSV_PATH = os.path.join(AUDIO_DIR, "labels.csv")
OUT_DIR = os.environ.get("KAHS_OUT_DIR", os.path.join(HERE, "..", "..", "results", "dataset_analysis"))

SR = 16_000
MAX_DUR = 4.0           # seconds; window for class-mean mels (padding is NaN-masked, not zeros)
N_MELS, N_FFT, HOP = 128, 1024, 256
FMAX = 8000

COLORS = {"Hate": "#d62728", "Non-hate": "#1f77b4"}


def load_meta(include_offensive: bool) -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df["path"] = df["file"].map(lambda f: os.path.join(AUDIO_DIR, f))
    df = df[df["path"].map(os.path.exists)]
    # Binary grouping: Hate speech -> Hate ; Neutral (+ optionally Offensive) -> Non-hate
    non_hate = ["Neutral"] + (["Offensive"] if include_offensive else [])
    df = df[df["label"].isin(["Hate speech"] + non_hate)].copy()
    df["group"] = np.where(df["label"] == "Hate speech", "Hate", "Non-hate")
    return df.reset_index(drop=True)


def load_audio(path: str) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y


def mel_db(y: np.ndarray) -> np.ndarray:
    m = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, fmax=FMAX)
    return librosa.power_to_db(m, ref=1.0, top_db=80.0)  # absolute ref so classes are comparable


def fixed_len_mel(y: np.ndarray) -> np.ndarray:
    """Mel of the first MAX_DUR s; short clips are padded with NaN so they are
    ignored by nanmean (avoids a fake 'silence' bias from clip-length differences)."""
    m = mel_db(y[: int(MAX_DUR * SR)])
    n_fr = int(MAX_DUR * SR / HOP) + 1
    out = np.full((N_MELS, n_fr), np.nan)
    k = min(n_fr, m.shape[1])
    out[:, :k] = m[:, :k]
    return out


# ------------------------------------------------------------------ plots
def plot_sample_pairs(df, n, seed):
    rng = np.random.RandomState(seed)
    fig, axes = plt.subplots(2 * 2, n, figsize=(4.2 * n, 9), squeeze=False)
    for r, grp in enumerate(["Hate", "Non-hate"]):
        sub = df[df.group == grp]
        # prefer clips that are at least 2 s so there is something to look at
        pool = sub[sub.duration >= 2] if (sub.duration >= 2).sum() >= n else sub
        picks = pool.sample(min(n, len(pool)), random_state=rng)
        for c in range(n):
            ax_w, ax_m = axes[2 * r, c], axes[2 * r + 1, c]
            if c >= len(picks):
                ax_w.axis("off"); ax_m.axis("off"); continue
            row = picks.iloc[c]
            y = load_audio(row.path)
            librosa.display.waveshow(y, sr=SR, ax=ax_w, color=COLORS[grp], linewidth=0.6)
            ax_w.set_ylim(-1, 1)
            ax_w.set_title(f"{grp} | {row.file} ({len(y)/SR:.1f}s)", fontsize=9,
                           color=COLORS[grp])
            ax_w.set_xlabel("")
            ax_w.set_ylabel("Amplitude" if c == 0 else "")
            img = librosa.display.specshow(mel_db(y), sr=SR, hop_length=HOP, x_axis="time",
                                           y_axis="mel", fmax=FMAX, ax=ax_m,
                                           cmap="magma", vmin=-80, vmax=0)
            ax_m.set_ylabel("Hz" if c == 0 else "")
    fig.colorbar(img, ax=axes, format="%+2.0f dB", shrink=0.4, pad=0.01)
    fig.suptitle("Waveform and mel spectrogram: Hate vs Non-hate", fontsize=14)
    return fig


def plot_mean_mels(df):
    means = {}
    for grp in ["Hate", "Non-hate"]:
        mels = [fixed_len_mel(load_audio(p)) for p in df[df.group == grp].path]
        means[grp] = np.nanmean(mels, axis=0)
    diff = means["Hate"] - means["Non-hate"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for ax, grp in zip(axes[:2], ["Hate", "Non-hate"]):
        n = (df.group == grp).sum()
        img = librosa.display.specshow(means[grp], sr=SR, hop_length=HOP, x_axis="time",
                                       y_axis="mel", fmax=FMAX, ax=ax, cmap="magma",
                                       vmin=-80, vmax=-20)
        ax.set_title(f"Mean mel - {grp} (n={n}, first {MAX_DUR:.0f}s, padding masked)")
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
    lim = np.percentile(np.abs(diff), 99)
    img = librosa.display.specshow(diff, sr=SR, hop_length=HOP, x_axis="time", y_axis="mel",
                                   fmax=FMAX, ax=axes[2], cmap="RdBu_r", vmin=-lim, vmax=lim)
    axes[2].set_title("Difference (Hate - Non-hate)\nred = more energy in Hate")
    fig.colorbar(img, ax=axes[2], format="%+.1f dB")
    fig.tight_layout()
    return fig


def plot_band_profile(df):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    freqs = librosa.mel_frequencies(n_mels=N_MELS, fmax=FMAX)
    for grp in ["Hate", "Non-hate"]:
        # per-clip average over time (only over real, un-padded audio)
        prof = np.array([mel_db(load_audio(p)).mean(axis=1) for p in df[df.group == grp].path])
        mu, sd = prof.mean(0), prof.std(0)
        ax.plot(freqs, mu, color=COLORS[grp], label=f"{grp} (n={len(prof)})")
        ax.fill_between(freqs, mu - sd, mu + sd, color=COLORS[grp], alpha=0.15)
    ax.set_xscale("log"); ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Mean mel energy (dB)")
    ax.set_title("Average spectral profile per class (+/- 1 std)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def clip_features(y):
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    rms = librosa.feature.rms(S=S, frame_length=N_FFT)[0]
    return {
        "duration_s": len(y) / SR,
        "rms_mean": rms.mean(),
        "rms_std": rms.std(),
        "peak_amp": np.abs(y).max(),
        "dynamic_range_db": 20 * np.log10((np.percentile(rms, 95) + 1e-9) /
                                           (np.percentile(rms, 10) + 1e-9)),
        "zcr_mean": librosa.feature.zero_crossing_rate(y, frame_length=N_FFT,
                                                       hop_length=HOP)[0].mean(),
        "spec_centroid_hz": librosa.feature.spectral_centroid(S=S, sr=SR)[0].mean(),
        "spec_bandwidth_hz": librosa.feature.spectral_bandwidth(S=S, sr=SR)[0].mean(),
        "spec_rolloff_hz": librosa.feature.spectral_rolloff(S=S, sr=SR)[0].mean(),
        "spec_flatness": librosa.feature.spectral_flatness(S=S)[0].mean(),
    }


def feature_analysis(df):
    rows = []
    for _, r in df.iterrows():
        f = clip_features(load_audio(r.path))
        f["group"] = r.group
        rows.append(f)
    feats = pd.DataFrame(rows)
    cols = [c for c in feats.columns if c != "group"]

    summary = []
    for c in cols:
        h, n = feats.loc[feats.group == "Hate", c], feats.loc[feats.group == "Non-hate", c]
        _, p = mannwhitneyu(h, n, alternative="two-sided")
        summary.append({"feature": c, "hate_mean": h.mean(), "hate_std": h.std(),
                        "nonhate_mean": n.mean(), "nonhate_std": n.std(), "p_value": p})
    summary = pd.DataFrame(summary)

    ncol = 5
    nrow = int(np.ceil(len(cols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.4 * nrow))
    for ax, c in zip(axes.ravel(), cols):
        data = [feats.loc[feats.group == g, c] for g in ["Hate", "Non-hate"]]
        bp = ax.boxplot(data, tick_labels=["Hate", "Non-hate"], patch_artist=True, showfliers=False)
        for patch, g in zip(bp["boxes"], ["Hate", "Non-hate"]):
            patch.set_facecolor(COLORS[g]); patch.set_alpha(0.6)
        p = summary.loc[summary.feature == c, "p_value"].iloc[0]
        ax.set_title(f"{c}\np={p:.3g}{' *' if p < 0.05 else ''}", fontsize=9)
    for ax in axes.ravel()[len(cols):]:
        ax.axis("off")
    fig.suptitle("Acoustic features by class (* = Mann-Whitney p<0.05)", fontsize=13)
    fig.tight_layout()
    return fig, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=3, help="example clips per class")
    ap.add_argument("--include-offensive", action="store_true",
                    help="treat 'Offensive' as non-hate (default: dropped)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_meta(args.include_offensive)
    print(df.group.value_counts().to_string())

    def save(fig, name):
        fig.savefig(os.path.join(OUT_DIR, name), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("saved", name)

    save(plot_sample_pairs(df, args.n_samples, args.seed), "sample_waveform_mel_pairs.png")
    save(plot_mean_mels(df), "class_mean_mel.png")
    save(plot_band_profile(df), "mel_band_profile.png")
    fig, summary = feature_analysis(df)
    save(fig, "feature_distributions.png")
    summary.to_csv(os.path.join(OUT_DIR, "feature_summary.csv"), index=False)
    print("\n", summary.round(4).to_string(index=False))
    print(f"\nAll outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
