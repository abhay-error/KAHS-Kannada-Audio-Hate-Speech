"""Step 6 - turn segment labels into the released binary annotation files (HateClipSeg format).

Binary task:  0 = neutral,  1 = hate  (original 'Hate speech' + 'Offensive' are merged).

Usage:  python 06_build_release_annotations.py [--labels data/segments/labels.csv] [--out Dataset]
Writes: video_level_annotation.csv, segment_level_annotation.csv, segments_manifest.csv
"""
import argparse
import csv
import os
from collections import defaultdict

NAMES = ["neutral", "hate"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/segments/labels.csv")
    ap.add_argument("--out", default="Dataset")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = list(csv.DictReader(open(args.labels, encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[int(r["source_mp3"][:-4])].append(r)

    vf = open(os.path.join(args.out, "video_level_annotation.csv"), "w", newline="", encoding="utf-8")
    sf_ = open(os.path.join(args.out, "segment_level_annotation.csv"), "w", newline="", encoding="utf-8")
    mf = open(os.path.join(args.out, "segments_manifest.csv"), "w", newline="", encoding="utf-8")
    vw, sw, mw = csv.writer(vf), csv.writer(sf_), csv.writer(mf)
    vw.writerow(["Video Id", "Video-Level Label", "Target Victim"])
    sw.writerow(["Video Id", "Segment-Level Label", "Segment Timestamp"])
    mw.writerow(["file", "video_id", "label", "start", "end", "duration"])

    for k in sorted(by):
        segs = sorted(by[k], key=lambda r: (float(r["start"]), float(r["end"])))
        vid = f"ig_{k:03d}"
        labs, ts = [], []
        for r in segs:
            y = 0 if r["label"] == "Neutral" else 1
            labs.append([1 - y, y])
            ts.append([float(r["start"]), float(r["end"])])
            mw.writerow([r["file"], vid, NAMES[y], r["start"], r["end"], r["duration"]])
        vl = ["hate"] if any(m[1] for m in labs) else ["neutral"]
        vw.writerow([vid, str(vl), "[]"])
        sw.writerow([vid, str(labs), str(ts)])
    vf.close(); sf_.close(); mf.close()
    print("done ->", args.out)


if __name__ == "__main__":
    main()
