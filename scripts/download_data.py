"""Download the UCI Bank Marketing dataset (Moro et al., 2014).

Source: https://archive.ics.uci.edu/dataset/222/bank+marketing
The archive contains bank-full.csv (45,211 rows), bank.csv (4,521 rows) and
bank-names.txt. We use bank-full.csv in this project.

Usage:
    python scripts/download_data.py
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
URLS = [
    "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip",
]


def download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310
        return resp.read()


def main() -> int:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    if (DATA_RAW / "bank-full.csv").exists():
        print(f"Already present: {DATA_RAW / 'bank-full.csv'}")
        return 0

    last_err: Exception | None = None
    for url in URLS:
        try:
            print(f"Downloading {url} ...")
            payload = download(url)
            with zipfile.ZipFile(io.BytesIO(payload)) as outer:
                names = outer.namelist()
                print("Archive entries:", names)
                # The UCI archive nests bank.zip inside a second zip.
                if "bank.zip" in names:
                    inner_bytes = outer.read("bank.zip")
                    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
                        print("Inner entries:", inner.namelist())
                        for name in ("bank-full.csv", "bank.csv", "bank-names.txt"):
                            if name in inner.namelist():
                                (DATA_RAW / name).write_bytes(inner.read(name))
                else:
                    for name in ("bank-full.csv", "bank.csv", "bank-names.txt"):
                        if name in names:
                            (DATA_RAW / name).write_bytes(outer.read(name))
                if (DATA_RAW / "bank-full.csv").exists():
                    break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"Failed: {type(exc).__name__}: {exc}")
    else:
        print(f"Could not download dataset: {last_err}")
        return 1

    path = DATA_RAW / "bank-full.csv"
    print(f"Saved {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
