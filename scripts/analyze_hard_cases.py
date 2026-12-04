#!/usr/bin/env python3
"""Per-image Dice + stratify hard cases (size / laterality / count / zones).

Uses best ckpt (default rich_pct100). Writes CSV + JSON summary.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _parse_text(desc: str) -> Dict[str, str]:
    d = (desc or "").lower()
    if "bilateral" in d:
        lat = "bilateral"
    elif "left" in d and "right" in d:
        lat = "bilateral"
    elif "left" in d:
        lat = "left"
    elif "right" in d:
        lat = "right"
    else:
        lat = "unspecified"

    if re.search(r"\ball\b.*lung|multiple|several|many", d):
        qty = "many_or_all"
    elif re.search(r"\btwo\b|\b2\b", d):
        qty = "two"
    elif re.search(r"\bone\b|\ba single\b|\b1\b", d):
        qty = "one"
    else:
        qty = "other"

    if "severe" in d or "extensive" in d:
        sev = "severe_extensive"
    elif "mild" in d or "slight" in d:
        sev = "mild"
    else:
        sev = "unspecified"

    return {"lat_text": lat, "qty_text": qty, "sev_text": sev}


def _mask_feats(gt: np.ndarray) -> Dict[str, float]:
    from agent_prompt.features import mask_zone_occupation, _count_components

    g = (np.asarray(gt).squeeze() > 0.5).astype(np.float32)
    area = float(g.mean())
    ncc = int(_count_components(g > 0))
    zones, _, lat_mask = mask_zone_occupation(g)
    # vertical extent: fraction of row-span with any lesion
    rows = np.where(g.any(axis=1))[0]
    cols = np.where(g.any(axis=0))[0]
    row_span = float((rows[-1] - rows[0] + 1) / g.shape[0]) if len(rows) else 0.0
    col_span = float((cols[-1] - cols[0] + 1) / g.shape[1]) if len(cols) else 0.0
    return {
        "area_frac": area,
        "n_cc": ncc,
        "n_zones": len(zones),
        "lat_mask": lat_mask,
        "row_span": row_span,
        "col_span": col_span,
        "zones": "|".join(zones),
    }


def _area_bin(a: float) -> str:
    if a < 0.02:
        return "tiny_<2%"
    if a < 0.05:
        return "small_2-5%"
    if a < 0.15:
        return "medium_5-15%"
    if a < 0.30:
        return "large_15-30%"
    return "huge_>=30%"


def _summarize(df: pd.DataFrame, key: str) -> List[Dict]:
    rows = []
    for k, g in df.groupby(key):
        rows.append(
            {
                "group": str(k),
                "n": int(len(g)),
                "dice_mean": float(g["dice"].mean()),
                "dice_median": float(g["dice"].median()),
                "dice_p10": float(g["dice"].quantile(0.10)),
                "frac_bad_<0.5": float((g["dice"] < 0.5).mean()),
                "frac_bad_<0.7": float((g["dice"] < 0.7).mean()),
            }
        )
    rows.sort(key=lambda r: r["dice_mean"])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="./config/training_rich.yaml")
    ap.add_argument("--ckpt", default="./save_model/rich_pct100_best.ckpt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default="outputs/samples/hard_cases_rich_pct100")
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader

    import utils.config as config
    from agent_prompt.metrics import dice_binary, iou_binary
    from engine.wrapper import LanGuideMedSegWrapper
    from utils.dataset import QaTa

    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = config.load_cfg_from_cfg_file(args.config)

    class _A:
        pass

    a = _A()
    a.bert_type = cfg.bert_type
    a.vision_type = cfg.vision_type
    a.project_dim = cfg.project_dim
    a.lr = getattr(cfg, "lr", 3e-4)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    print(f"[hard] ckpt={args.ckpt} device={device}", flush=True)
    model = LanGuideMedSegWrapper(a)
    blob = torch.load(args.ckpt, map_location="cpu")
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model.load_state_dict(state, strict=False)
    model.eval().to(device)

    # Prefer rich CSV if config points elsewhere but we want rich prompts for rich ckpt
    test_csv = getattr(cfg, "test_csv_path", None)
    if "rich" in Path(args.ckpt).name.lower() or "rich" in Path(args.config).name.lower():
        rich_csv = Path("data/qata_prompt_enriched/test_rich.csv")
        if rich_csv.is_file():
            test_csv = str(rich_csv)

    ds = QaTa(
        csv_path=test_csv,
        root_path=cfg.test_root_path,
        tokenizer=cfg.bert_type,
        image_size=cfg.image_size,
        mode="test",
    )
    n = len(ds) if not args.limit else min(args.limit, len(ds))
    print(f"[hard] n={n} csv={test_csv}", flush=True)

    # index subset if limit
    class _Sub(torch.utils.data.Dataset):
        def __init__(self, base, n):
            self.base, self.n = base, n

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return self.base[i]

    loader = DataLoader(_Sub(ds, n), batch_size=args.batch_size, shuffle=False, num_workers=2)

    rows: List[Dict] = []
    idx0 = 0
    with torch.no_grad():
        for batch in loader:
            (imgs, texts), gts = batch
            imgs = imgs.to(device)
            texts = {k: v.to(device) for k, v in texts.items()}
            logits = model([imgs, texts])
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float().cpu().numpy()
            gts_np = gts.cpu().numpy()
            bsz = preds.shape[0]
            for i in range(bsz):
                gi = idx0 + i
                name = ds.image_list[gi]
                desc = ds.caption_list[gi]
                gt = gts_np[i]
                pred = preds[i]
                dice = dice_binary(pred, gt)
                iou = iou_binary(pred, gt)
                feats = _mask_feats(gt)
                tfeats = _parse_text(desc)
                # false pos / neg rates
                p = (pred.squeeze() > 0.5).astype(np.float32)
                g = (gt.squeeze() > 0.5).astype(np.float32)
                fp = float(((p == 1) & (g == 0)).sum()) / max(1.0, p.size)
                fn = float(((p == 0) & (g == 1)).sum()) / max(1.0, g.sum())  # miss rate on GT
                rows.append(
                    {
                        "image": name,
                        "dice": dice,
                        "iou": iou,
                        "fp_frac": fp,
                        "fn_rate": fn,
                        "area_bin": _area_bin(feats["area_frac"]),
                        "cc_bin": str(min(int(feats["n_cc"]), 5)) + ("+" if feats["n_cc"] >= 5 else ""),
                        **{k: feats[k] for k in ("area_frac", "n_cc", "n_zones", "lat_mask", "row_span", "col_span", "zones")},
                        **tfeats,
                        "description": desc,
                    }
                )
            idx0 += bsz
            if idx0 % 200 < args.batch_size:
                print(f"[hard] {idx0}/{n}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_image.csv", index=False)

    overall = {
        "n": int(len(df)),
        "dice_mean": float(df["dice"].mean()),
        "dice_median": float(df["dice"].median()),
        "frac_<0.5": float((df["dice"] < 0.5).mean()),
        "frac_<0.7": float((df["dice"] < 0.7).mean()),
        "frac_>=0.9": float((df["dice"] >= 0.9).mean()),
    }

    strata = {
        "by_area_bin": _summarize(df, "area_bin"),
        "by_n_cc": _summarize(df, "cc_bin"),
        "by_n_zones": _summarize(df, "n_zones"),
        "by_lat_mask": _summarize(df, "lat_mask"),
        "by_lat_text": _summarize(df, "lat_text"),
        "by_qty_text": _summarize(df, "qty_text"),
        "by_sev_text": _summarize(df, "sev_text"),
    }

    # worst 30
    worst = df.nsmallest(30, "dice")[
        ["image", "dice", "area_frac", "n_cc", "n_zones", "lat_mask", "qty_text", "fn_rate", "fp_frac", "description"]
    ].to_dict(orient="records")

    # correlation-ish: which feature predicts low dice
    corr = {}
    for col in ("area_frac", "n_cc", "n_zones", "row_span", "col_span", "fn_rate", "fp_frac"):
        corr[col] = float(df[col].corr(df["dice"]))

    payload = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "ckpt": args.ckpt,
        "config": args.config,
        "test_csv": test_csv,
        "overall": overall,
        "corr_with_dice": corr,
        "strata": strata,
        "worst30": worst,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== OVERALL ===")
    print(json.dumps(overall, indent=2))
    print("\n=== corr(feature, dice) ===")
    print(json.dumps(corr, indent=2))
    for name, tab in strata.items():
        print(f"\n=== {name} (sorted by dice_mean asc = hardest first) ===")
        for r in tab:
            print(
                f"  {r['group']:<18} n={r['n']:>4}  dice={r['dice_mean']:.3f}  "
                f"p10={r['dice_p10']:.3f}  bad<0.5={r['frac_bad_<0.5']:.1%}  bad<0.7={r['frac_bad_<0.7']:.1%}"
            )
    print(f"\nWrote {out_dir}/per_image.csv and summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
