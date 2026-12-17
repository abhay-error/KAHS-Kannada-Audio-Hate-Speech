"""Regenerate the binary dataset figures in Images/ from Dataset/segments_manifest.csv (no audio needed)."""
import os

import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "Images")
COL = {"neutral": "#1f77b4", "hate": "#d62728"}
m = pd.read_csv(os.path.join(ROOT, "Dataset", "segments_manifest.csv"))

fig, ax = plt.subplots(figsize=(5.5, 4))
c = m.label.value_counts().reindex(["neutral", "hate"])
b = ax.bar(c.index, c.values, color=[COL[k] for k in c.index])
ax.bar_label(b)
ax.set(title="KAHS segments per class (binary)", ylabel="Segments")
fig.savefig(os.path.join(OUT, "class_distribution.png"), dpi=200, bbox_inches="tight")

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for k in COL:
    axs[0].hist(m[m.label == k].duration, bins=30, alpha=.7, label=k, color=COL[k])
axs[0].set(title="Segment duration", xlabel="seconds", ylabel="Segments"); axs[0].legend()
axs[1].boxplot([m[m.label == k].duration for k in COL], tick_labels=list(COL), showfliers=True)
axs[1].set(title="Duration by class", ylabel="seconds")
fig.savefig(os.path.join(OUT, "duration_by_class.png"), dpi=200, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(8, 2.2)); ax.axis("off")
stats = [("118", "audio clips"), ("1.82 h", "source audio"), ("300", "segments"),
         ("203 / 97", "neutral / hate"), ("2", "classes")]
for i, (a, t) in enumerate(stats):
    ax.text(i / len(stats) + .1, .55, a, ha="center", fontsize=20, weight="bold")
    ax.text(i / len(stats) + .1, .15, t, ha="center", fontsize=10, color="#555")
fig.savefig(os.path.join(OUT, "overview.png"), dpi=200, bbox_inches="tight")
print("saved")
