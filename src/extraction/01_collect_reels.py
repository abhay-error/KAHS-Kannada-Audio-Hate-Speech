"""Step 1 - collect reel URLs for a list of public creators.

Usage:  python 01_collect_reels.py creators.txt [--per-creator 15] [--out data/metadata.csv]

creators.txt: one public Instagram username per line (lines starting with # ignored).
You log in manually in the opened browser window (no credentials are stored or read).

NOTE: Automated access may violate Instagram's Terms of Use. Use it only where you
are permitted to, respect rate limits, and read DATA_ETHICS in the README.
"""
import argparse
import os
import time

import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options


def collect(driver, creator, limit, max_scrolls=20):
    driver.get(f"https://www.instagram.com/{creator}/reels/")
    time.sleep(5)
    urls = set()
    for _ in range(max_scrolls):
        if len(urls) >= limit:
            break
        for a in driver.find_elements(By.TAG_NAME, "a"):
            href = a.get_attribute("href")
            if href and "/reel/" in href:
                urls.add(href)
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)
    return list(urls)[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("creators")
    ap.add_argument("--per-creator", type=int, default=15)
    ap.add_argument("--out", default="data/metadata.csv")
    ap.add_argument("--browser-binary", default=None, help="optional Chromium-based browser path")
    args = ap.parse_args()

    with open(args.creators, encoding="utf-8") as f:
        creators = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    opts = Options()
    if args.browser_binary:
        opts.binary_location = args.browser_binary
    driver = webdriver.Chrome(options=opts)
    driver.get("https://www.instagram.com/accounts/login/")
    input("Log in manually (complete OTP if asked), then press ENTER here...")

    rows = []
    for creator in creators:
        urls = collect(driver, creator, args.per_creator)
        print(f"{creator}: {len(urls)} reels")
        for u in urls:
            rows.append({"creator": creator, "shortcode": u.split("/reel/")[1].split("/")[0], "url": u})
    driver.quit()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"saved {len(rows)} reels -> {args.out}")


if __name__ == "__main__":
    main()
