"""Step 2 - download the reels listed in metadata.csv with yt-dlp (skips existing files).

Usage:  python 02_download_reels.py [--meta data/metadata.csv] [--out data/videos]
Requires: pip install yt-dlp
"""
import argparse
import os
import subprocess

import pandas as pd
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/metadata.csv")
    ap.add_argument("--out", default="data/videos")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.meta)
    for _, r in tqdm(df.iterrows(), total=len(df)):
        if any(f.startswith(r["shortcode"]) for f in os.listdir(args.out)):
            continue
        subprocess.run(["yt-dlp", "-o", f"{args.out}/{r['shortcode']}.%(ext)s", r["url"]], check=False)


if __name__ == "__main__":
    main()
