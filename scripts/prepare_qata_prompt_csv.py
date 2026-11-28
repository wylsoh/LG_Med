#!/usr/bin/env python3
"""Download LViT QaTa/MosMed text annotations and write data/qata_prompt/*.csv.

Source (LViT release):
  https://drive.google.com/drive/folders/1BjkeVIYwiV4d94AMDZfBtIk_7MNIb2AH

Usage:
  python3 scripts/prepare_qata_prompt_csv.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


DRIVE_FOLDER = "https://drive.google.com/drive/folders/1BjkeVIYwiV4d94AMDZfBtIk_7MNIb2AH?usp=sharing"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "qata_prompt"
CACHE = Path("/tmp/qata_text/gdrive_qata")


def main() -> int:
    try:
        import pandas as pd  # noqa: F401
    except ImportError:
        print("Need pandas + openpyxl. Try: pip install pandas openpyxl gdown", file=sys.stderr)
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)

    if not (CACHE / "Test_text_for_Covid19.xlsx").exists():
        cmd = [
            sys.executable,
            "-m",
            "gdown",
            "--folder",
            DRIVE_FOLDER,
            "-O",
            str(CACHE),
        ]
        print("Downloading LViT text annotations…", flush=True)
        subprocess.check_call(cmd)

    import pandas as pd

    df = pd.read_excel(CACHE / "Test_text_for_Covid19.xlsx")
    df.to_csv(OUT / "test.csv", index=False)
    print(f"wrote {OUT/'test.csv'} n={len(df)}")

    df2 = pd.read_excel(CACHE / "Train_Val_text_for_Covid19.xlsx")
    df2.to_csv(OUT / "train_val.csv", index=False)
    print(f"wrote {OUT/'train_val.csv'} n={len(df2)}")

    df3 = pd.read_excel(CACHE / "Test_text_MosMedData+.xlsx")
    if "text" in df3.columns and "Description" not in df3.columns:
        df3 = df3.rename(columns={"text": "Description"})
    df3.to_csv(OUT / "mosmed_test.csv", index=False)
    print(f"wrote {OUT/'mosmed_test.csv'} n={len(df3)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
