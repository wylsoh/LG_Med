#!/usr/bin/env python3
"""Prepare natural-domain referring mix data for Exp3.

Preferred: RefCOCO (UNC) annotations + COCO train2014 images.
Fallback (offline / blocked network): generate a **minimal synthetic referring
pack** (colored shapes + English referring phrases + exact masks) so the mix
training protocol can still run. Swap in real RefCOCO later with the same
index schema (manifest.jsonl).

Index schema (one JSON object per line)::
  {"image": "...png", "mask": "...png", "caption": "...", "source": "synth|refcoco"}
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw


COLORS = [
    ("red", (220, 40, 40)),
    ("green", (40, 180, 60)),
    ("blue", (40, 90, 220)),
    ("yellow", (230, 200, 40)),
    ("purple", (150, 60, 200)),
    ("orange", (230, 120, 30)),
    ("cyan", (40, 200, 200)),
    ("white", (240, 240, 240)),
]
SHAPES = ("circle", "square", "triangle", "ellipse")


def _try_download_refcoco(out_root: Path) -> bool:
    """Best-effort RefCOCO download. Returns True if usable index written."""
    urls = [
        "https://bvisionweb1.cs.unc.edu/licheng/referit/data/refcoco.zip",
    ]
    zip_path = out_root / "refcoco.zip"
    for url in urls:
        try:
            import urllib.request

            print(f"[refer] trying {url}", flush=True)
            urllib.request.urlretrieve(url, zip_path)
            if zip_path.stat().st_size > 1000:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(out_root / "refcoco_raw")
                print("[refer] extracted refcoco anns; images still required", flush=True)
                (out_root / "NEED_COCO_IMAGES.txt").write_text(
                    "Place COCO train2014 under refer_data/images/train2014/\n"
                    "Then re-run: python scripts/prepare_refer_mix.py --from-refcoco\n"
                )
                return False  # anns alone not enough without images
        except Exception as e:
            print(f"[refer] download failed: {e}", flush=True)
    return False


def _place_shape(
    draw_img: ImageDraw.ImageDraw,
    draw_msk: ImageDraw.ImageDraw,
    shape: str,
    color: Tuple[int, int, int],
    cx: int,
    cy: int,
    size: int,
) -> str:
    x0, y0, x1, y1 = cx - size, cy - size, cx + size, cy + size
    if shape == "circle" or shape == "ellipse":
        if shape == "ellipse":
            x1 = cx + int(size * 1.4)
        draw_img.ellipse([x0, y0, x1, y1], fill=color)
        draw_msk.ellipse([x0, y0, x1, y1], fill=255)
    elif shape == "square":
        draw_img.rectangle([x0, y0, x1, y1], fill=color)
        draw_msk.rectangle([x0, y0, x1, y1], fill=255)
    else:  # triangle
        pts = [(cx, y0), (x0, y1), (x1, y1)]
        draw_img.polygon(pts, fill=color)
        draw_msk.polygon(pts, fill=255)
    return shape


def _location_word(cx: int, cy: int, W: int, H: int) -> str:
    horiz = "left" if cx < W * 0.4 else ("right" if cx > W * 0.6 else "center")
    vert = "top" if cy < H * 0.4 else ("bottom" if cy > H * 0.6 else "middle")
    if horiz == "center" and vert == "middle":
        return "in the center"
    if horiz == "center":
        return f"at the {vert}"
    if vert == "middle":
        return f"on the {horiz}"
    return f"on the {vert}-{horiz}"


def generate_synth(out_root: Path, n: int = 2000, size: int = 224, seed: int = 42) -> Path:
    rng = random.Random(seed)
    npr = np.random.RandomState(seed)
    img_dir = out_root / "images"
    msk_dir = out_root / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_root / "manifest.jsonl"
    rows = []
    for i in range(n):
        # textured-ish background
        bg = np.zeros((size, size, 3), dtype=np.uint8)
        base = rng.randint(30, 180)
        noise = npr.randint(0, 40, size=(size, size, 3), dtype=np.uint8)
        bg[:] = np.clip(base + noise, 0, 255)
        img = Image.fromarray(bg, mode="RGB")
        msk = Image.new("L", (size, size), 0)
        d_img, d_msk = ImageDraw.Draw(img), ImageDraw.Draw(msk)

        # 1–2 distractors + 1 target
        n_obj = rng.randint(2, 4)
        target_idx = rng.randint(0, n_obj - 1)
        captions = []
        target_cap = None
        for j in range(n_obj):
            cname, rgb = COLORS[rng.randint(0, len(COLORS) - 1)]
            shape = SHAPES[rng.randint(0, len(SHAPES) - 1)]
            s = rng.randint(18, 45)
            cx = rng.randint(s + 5, size - s - 5)
            cy = rng.randint(s + 5, size - s - 5)
            # clear mask buffer for non-target? keep only target on mask
            if j == target_idx:
                _place_shape(d_img, d_msk, shape, rgb, cx, cy, s)
                loc = _location_word(cx, cy, size, size)
                # RefCOCO-like short phrases (fit CXR-BERT 24 tokens)
                variants = [
                    f"the {cname} {shape} {loc}",
                    f"a {cname} {shape} {loc}",
                    f"{cname} {shape} {loc}",
                    f"segment the {cname} {shape}",
                ]
                target_cap = variants[rng.randint(0, len(variants) - 1)]
            else:
                # draw distractor on image only
                tmp = Image.new("L", (size, size), 0)
                _place_shape(d_img, ImageDraw.Draw(tmp), shape, rgb, cx, cy, s)

        assert target_cap is not None
        # ensure non-empty mask
        if np.array(msk).sum() < 10:
            continue
        iname = f"synth_{i:05d}.png"
        img.save(img_dir / iname)
        msk.save(msk_dir / iname)
        rows.append(
            {
                "image": str(img_dir / iname),
                "mask": str(msk_dir / iname),
                "caption": target_cap,
                "source": "synth_refer",
            }
        )

    with manifest.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    meta = {
        "n": len(rows),
        "kind": "synth_refer_minimal",
        "note": (
            "Offline fallback referring pack (not RefCOCO). "
            "Replace with RefCOCO via scripts/prepare_refer_mix.py when network allows."
        ),
        "image_size": size,
        "seed": seed,
        "manifest": str(manifest),
    }
    (out_root / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[refer] wrote {len(rows)} synth samples → {manifest}", flush=True)
    return manifest


def build_from_refcoco(
    ann_dir: Path,
    coco_zip: Path,
    out_root: Path,
    n: int = 8000,
    seed: int = 42,
) -> Path:
    """Build mix pack from RefCOCO UNC train + local COCO train2014.zip."""
    import pickle
    import zipfile

    from pycocotools import mask as mask_utils

    out_root.mkdir(parents=True, exist_ok=True)
    img_dir = out_root / "images"
    msk_dir = out_root / "masks"
    img_dir.mkdir(exist_ok=True)
    msk_dir.mkdir(exist_ok=True)

    refs = pickle.load(open(ann_dir / "refs(unc).p", "rb"))
    refs = [r for r in refs if r.get("split") == "train"]
    rng = random.Random(seed)
    rng.shuffle(refs)
    refs = refs[: int(n)]

    inst = json.loads((ann_dir / "instances.json").read_text())
    ann_by_id = {a["id"]: a for a in inst["annotations"]}
    img_by_id = {im["id"]: im for im in inst["images"]}

    zf = zipfile.ZipFile(coco_zip, "r")
    members = {Path(name).name: name for name in zf.namelist() if name.lower().endswith(".jpg")}

    def ann_to_mask(ann, h, w):
        seg = ann["segmentation"]
        if isinstance(seg, list):
            rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
        elif isinstance(seg, dict) and "counts" in seg:
            rle = seg
            if isinstance(rle.get("counts"), list):
                rle = mask_utils.frPyObjects([rle], h, w)
        else:
            raise ValueError("bad segmentation")
        m = mask_utils.decode(rle)
        if m.ndim == 3:
            m = m.any(axis=2)
        return m.astype(np.uint8) * 255

    rows: List[Dict] = []
    for ref in refs:
        ann = ann_by_id.get(ref["ann_id"])
        imeta = img_by_id.get(ref["image_id"])
        if ann is None or imeta is None:
            continue
        member = members.get(imeta["file_name"])
        if member is None:
            continue
        sents = ref.get("sentences") or []
        if not sents:
            continue
        cap = str(sents[rng.randint(0, len(sents) - 1)].get("sent") or "").strip()
        if not cap:
            continue
        out_name = f"refcoco_{int(ref['ref_id']):06d}.png"
        img_path = img_dir / out_name
        msk_path = msk_dir / out_name
        with zf.open(member) as f:
            img = Image.open(f).convert("RGB")
        img.save(img_path)
        w, h = img.size
        try:
            m = ann_to_mask(ann, h, w)
        except Exception:
            continue
        if int(m.sum()) < 10:
            continue
        Image.fromarray(m, mode="L").save(msk_path)
        rows.append(
            {
                "image": str(img_path),
                "mask": str(msk_path),
                "caption": cap,
                "source": "refcoco_unc",
                "ref_id": int(ref["ref_id"]),
                "image_id": int(ref["image_id"]),
            }
        )
    zf.close()

    man = out_root / "manifest.jsonl"
    with man.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out_root / "meta.json").write_text(
        json.dumps(
            {
                "n": len(rows),
                "kind": "refcoco_unc_train_subset",
                "requested": n,
                "zip": str(coco_zip),
                "ann": str(ann_dir),
            },
            indent=2,
        )
    )
    print(f"[refer] wrote {len(rows)} RefCOCO samples → {man}", flush=True)
    return man


def _link_manifest(man: Path) -> None:
    link = Path("data/refer_mix")
    link.mkdir(parents=True, exist_ok=True)
    target = link / "manifest.jsonl"
    if target.exists() or target.is_symlink():
        target.unlink()
    os.symlink(man, target)
    print(f"[refer] linked {target} -> {man}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-root", default="/root/autodl-tmp/refer_data/mix_pack")
    ap.add_argument("--n", type=int, default=2000, help="synth/refcoco sample count")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--try-refcoco", action="store_true")
    ap.add_argument("--force-synth", action="store_true")
    ap.add_argument(
        "--from-refcoco",
        action="store_true",
        help="Build from local RefCOCO anns + COCO train2014.zip",
    )
    ap.add_argument(
        "--refcoco-ann",
        default="/root/autodl-tmp/refer_data/refcoco_raw/refcoco",
    )
    ap.add_argument(
        "--coco-zip",
        default="/autodl-pub/data/COCO14/train2014.zip",
    )
    args = ap.parse_args()

    out = Path(args.out_root)
    out.mkdir(parents=True, exist_ok=True)

    if args.from_refcoco and not args.force_synth:
        man = build_from_refcoco(
            Path(args.refcoco_ann),
            Path(args.coco_zip),
            Path("/root/autodl-tmp/refer_data/mix_pack_refcoco"),
            n=max(args.n, 8000),
            seed=args.seed,
        )
        _link_manifest(man)
        return 0

    if args.try_refcoco and not args.force_synth:
        ok = _try_download_refcoco(out)
        if ok:
            return 0
        print("[refer] falling back to synthetic minimal pack", flush=True)

    generate_synth(out, n=args.n, seed=args.seed)
    _link_manifest(out / "manifest.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
