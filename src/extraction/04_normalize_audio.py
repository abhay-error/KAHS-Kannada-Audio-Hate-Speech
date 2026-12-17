"""Step 4 - peak-normalise the WAVs (16 kHz) and write MP3 copies for annotation in Label Studio.

Usage:  python 04_normalize_audio.py [--audio data/audio] [--wav-out data/normalized_audio] [--mp3-out data/mp3]
"""
import argparse
import os
import subprocess
from pathlib import Path

import librosa
import soundfile as sf
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default="data/audio")
    ap.add_argument("--wav-out", default="data/normalized_audio")
    ap.add_argument("--mp3-out", default="data/mp3")
    args = ap.parse_args()
    os.makedirs(args.wav_out, exist_ok=True)
    os.makedirs(args.mp3_out, exist_ok=True)

    for f in tqdm(sorted(Path(args.audio).glob("*.wav"))):
        try:
            y, sr = librosa.load(f, sr=16000)
            y = librosa.util.normalize(y)
            out = Path(args.wav_out) / f.name
            sf.write(out, y, sr)
            subprocess.run(["ffmpeg", "-y", "-i", str(out), "-codec:a", "libmp3lame", "-qscale:a", "2",
                            f"{args.mp3_out}/{f.stem}.mp3"], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            print(f"Error: {f.name} -> {e}")


if __name__ == "__main__":
    main()
