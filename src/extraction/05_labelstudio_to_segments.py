# ============================================================
# KANNADA HATE SPEECH — DATASET PREPARATION
# ============================================================
#
# INPUT  : labels.json  (Label Studio export)
#          normalised_mp3/  (one .mp3 per audio_id)
#
# OUTPUT : dataset_segments/
#              ├── seg_000001.wav
#              ├── seg_000002.wav
#              └── labels.csv
#
# pip install librosa soundfile pandas tqdm
# ============================================================

import json
import os
import re

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

# ============================================================
# CONFIG  — override with environment variables
# ============================================================

JSON_FILE = os.environ.get("KAHS_LABELSTUDIO_JSON", "data/labels.json")
AUDIO_DIR = os.environ.get("KAHS_MP3_DIR", "data/normalised_mp3")
OUT_DIR   = os.environ.get("KAHS_AUDIO_DIR", "data/segments")

# Minimum segment duration to keep (seconds)
MIN_DURATION_SEC = 0.5

# Target sample rate for all output .wav files
TARGET_SR = 16_000

# When a task has multiple annotators, strategy for picking one:
#   "most_results" — annotator who labelled the most spans
#   "first"        — always take annotations[0]
ANNOTATOR_STRATEGY = "most_results"

# ============================================================
# HELPERS
# ============================================================

def _next_segment_id(out_dir: str) -> int:
    """
    Scan OUT_DIR for existing seg_XXXXXX.wav files and return
    the next integer so reruns append rather than overwrite.
    """
    pattern = re.compile(r"^seg_(\d{6})\.wav$")
    max_id = 0
    for fname in os.listdir(out_dir):
        m = pattern.match(fname)
        if m:
            max_id = max(max_id, int(m.group(1)))
    return max_id + 1


def _pick_annotation(anns: list, strategy: str) -> dict | None:
    """Return the single best annotation dict, or None."""
    if not anns:
        return None
    if strategy == "first":
        return anns[0]
    # "most_results"
    return max(anns, key=lambda a: len(a.get("result", [])))


def _load_audio(path: str, sr: int) -> np.ndarray | None:
    try:
        y, _ = librosa.load(path, sr=sr, mono=True)
        return y
    except Exception as exc:
        print(f"  [WARN] Could not load {path}: {exc}")
        return None

# ============================================================
# MAIN
# ============================================================

def main() -> None:

    os.makedirs(OUT_DIR, exist_ok=True)

    # ── Load JSON ──────────────────────────────────────────
    with open(JSON_FILE, "r", encoding="utf-8") as fh:
        tasks = json.load(fh)

    print(f"Tasks loaded : {len(tasks)}")

    # ── Resume-safe segment counter ────────────────────────
    segment_id = _next_segment_id(OUT_DIR)
    print(f"Starting segment id: {segment_id:06d}")

    # ── Load existing CSV so we can append ────────────────
    csv_path = os.path.join(OUT_DIR, "labels.csv")
    existing_rows: list[dict] = []

    if os.path.exists(csv_path):
        existing_df = pd.read_csv(csv_path)
        existing_rows = existing_df.to_dict("records")
        print(f"Existing segments in CSV: {len(existing_rows)}")

    new_rows: list[dict] = []
    skipped_no_audio   = 0
    skipped_no_ann     = 0
    skipped_too_short  = 0
    skipped_bad_label  = 0
    errors             = 0

    # ── Process every task ────────────────────────────────
    for task in tqdm(tasks, desc="Tasks"):

        audio_id = task.get("inner_id") or task.get("id")
        mp3_path = os.path.join(AUDIO_DIR, f"{audio_id}.mp3")

        if not os.path.exists(mp3_path):
            skipped_no_audio += 1
            continue

        waveform = _load_audio(mp3_path, TARGET_SR)
        if waveform is None:
            errors += 1
            continue

        ann = _pick_annotation(task.get("annotations", []), ANNOTATOR_STRATEGY)
        if ann is None:
            skipped_no_ann += 1
            continue

        for res in ann.get("result", []):

            value = res.get("value", {})

            # ── Guard: label must exist ───────────────────
            labels_list = value.get("labels", [])
            if not labels_list:
                skipped_bad_label += 1
                continue

            label = labels_list[0]

            # ── Guard: valid time range ───────────────────
            try:
                start = float(value["start"])
                end   = float(value["end"])
            except (KeyError, ValueError, TypeError):
                skipped_bad_label += 1
                continue

            if end <= start:
                skipped_bad_label += 1
                continue

            # ── Guard: minimum duration ───────────────────
            if (end - start) < MIN_DURATION_SEC:
                skipped_too_short += 1
                continue

            # ── Slice waveform ────────────────────────────
            start_idx = int(start * TARGET_SR)
            end_idx   = int(end   * TARGET_SR)
            segment   = waveform[start_idx:end_idx]

            if len(segment) < int(MIN_DURATION_SEC * TARGET_SR):
                skipped_too_short += 1
                continue

            # ── Write .wav ────────────────────────────────
            fname    = f"seg_{segment_id:06d}.wav"
            out_path = os.path.join(OUT_DIR, fname)

            try:
                sf.write(out_path, segment, TARGET_SR)
            except Exception as exc:
                print(f"  [ERROR] Could not write {out_path}: {exc}")
                errors += 1
                continue

            new_rows.append(
                {
                    "file"      : fname,
                    "label"     : label,
                    "source_mp3": f"{audio_id}.mp3",
                    "start"     : round(start, 3),
                    "end"       : round(end, 3),
                    "duration"  : round(end - start, 3),
                }
            )
            segment_id += 1

    # ── Merge and save CSV ────────────────────────────────
    all_rows = existing_rows + new_rows
    df = pd.DataFrame(all_rows)
    df.to_csv(csv_path, index=False)

    # ── Summary ───────────────────────────────────────────
    print("\n" + "=" * 50)
    print("DATASET PREPARATION SUMMARY")
    print("=" * 50)
    print(f"New segments written  : {len(new_rows)}")
    print(f"Total segments in CSV : {len(df)}")
    print(f"Skipped — no audio    : {skipped_no_audio}")
    print(f"Skipped — no ann      : {skipped_no_ann}")
    print(f"Skipped — too short   : {skipped_too_short}")
    print(f"Skipped — bad label   : {skipped_bad_label}")
    print(f"Errors                : {errors}")
    print(f"\nCSV saved to : {csv_path}")

    print("\nClass Distribution (full dataset):")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
