#!/usr/bin/env python3
"""Poll matrix metrics.json until 9 cells exist, then fill RESULTS_TABLE §7."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "runs"
TABLE = ROOT / "experiments" / "RESULTS_TABLE.md"
ABBRS = [
    "base_pct100",
    "base_pct50",
    "base_pct25",
    "rich_pct100",
    "rich_pct50",
    "rich_pct25",
    "ssl_pct100",
    "ssl_pct50",
    "ssl_pct25",
]
VARIANT = {
    "base": "original",
    "rich": "mask-rich",
    "ssl": "SSL refine",
}


def find_metrics(abbr: str):
    cands = sorted(RUNS.glob(f"*_{abbr}")) + sorted(RUNS.glob(f"*_{abbr}_*"))
    best = None
    for d in cands:
        p = d / "eval" / "metrics.json"
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        tm = data.get("test_metrics") or {}
        if tm.get("test_dice") is None:
            continue
        best = (d.name, tm)
    return best


def fmt(x) -> str:
    return f"{float(x):.4f}"


def fill_table(rows: dict) -> None:
    text = TABLE.read_text(encoding="utf-8")
    for abbr in ABBRS:
        if abbr not in rows:
            continue
        run_name, tm = rows[abbr]
        variant_key = abbr.split("_")[0]
        pct = abbr.split("pct")[1]
        line = (
            f"| {abbr} | {VARIANT[variant_key]} | {pct} | "
            f"{fmt(tm['test_acc'])} | {fmt(tm['test_dice'])} | {fmt(tm['test_MIoU'])} | "
            f"`{run_name}` |"
        )
        pat = re.compile(rf"^\| {re.escape(abbr)} \|.*\|$", re.M)
        if pat.search(text):
            text = pat.sub(line, text)
        else:
            raise SystemExit(f"row missing for {abbr}")
    TABLE.write_text(text, encoding="utf-8")
    print("Updated", TABLE)


def main() -> None:
    poll = 60
    while True:
        rows = {}
        for abbr in ABBRS:
            hit = find_metrics(abbr)
            if hit:
                rows[abbr] = hit
        print(
            time.strftime("%H:%M:%S"),
            f"{len(rows)}/9",
            ",".join(sorted(rows)) or "(none)",
            flush=True,
        )
        if len(rows) == 9:
            fill_table(rows)
            return
        # partial fill as we go
        if rows:
            fill_table(rows)
        time.sleep(poll)


if __name__ == "__main__":
    main()
