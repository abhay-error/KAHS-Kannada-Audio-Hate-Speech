"""Step 3 - extract 16 kHz mono PCM WAV from every downloaded video (needs ffmpeg on PATH).

Usage:  python 03_extract_audio.py [--videos data/videos] [--out data/audio]
"""
import argparse
import os
import subprocess
from pathlib import Path

from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="data/videos")
    ap.add_argument("--out", default="data/audio")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for v in tqdm(sorted(Path(args.videos).glob("*"))):
        subprocess.run(["ffmpeg", "-y", "-i", str(v), "-vn", "-acodec", "pcm_s16le",
                        "-ar", "16000", "-ac", "1", f"{args.out}/{v.stem}.wav"],
                       check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
