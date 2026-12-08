#!/usr/bin/env python3
"""Parameter counts for Exp4 decoder variants."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def count(n_guide: int, skip_fuse: str, disease_bias: bool) -> dict:
    from utils.model import LanGuideMedSeg

    m = LanGuideMedSeg(
        bert_type=str(ROOT / "lib/BiomedVLP-CXR-BERT-specialized"),
        vision_type=str(ROOT / "lib/convnext-tiny-224"),
        project_dim=768,
        vision_init="imagenet",
        n_guide_decoders=n_guide,
        skip_fuse=skip_fuse,
        disease_bias=disease_bias,
    )
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    dec_keys = ("decoder16", "decoder8", "decoder4", "decoder1", "out", "disease_bias")
    dec = 0
    for name, mod in m.named_children():
        if name in dec_keys:
            dec += sum(p.numel() for p in mod.parameters())
    return {
        "n_guide_decoders": n_guide,
        "skip_fuse": skip_fuse,
        "disease_bias": disease_bias,
        "total": total,
        "trainable": trainable,
        "decoder_block": dec,
    }


def main() -> int:
    variants = [
        ("exp4_d1", 1, "none", False),
        ("exp4_d2", 2, "none", False),
        ("exp4_d3", 3, "none", False),
        ("exp4_d3_skipfuse", 3, "deep", False),
        ("exp4_d3_skipfuse_bias", 3, "deep", True),
    ]
    out = {}
    for tag, n, fuse, bias in variants:
        print(f"counting {tag}...", flush=True)
        out[tag] = count(n, fuse, bias)
        print(
            f"  total={out[tag]['total']:,} decoder_block={out[tag]['decoder_block']:,}",
            flush=True,
        )

    dest = ROOT / "experiments" / "exp4_results"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "params.json").write_text(json.dumps(out, indent=2))

    from utils.model import LanGuideMedSeg

    m = LanGuideMedSeg(
        bert_type=str(ROOT / "lib/BiomedVLP-CXR-BERT-specialized"),
        vision_type=str(ROOT / "lib/convnext-tiny-224"),
        project_dim=768,
        vision_init="imagenet",
        n_guide_decoders=3,
        skip_fuse="deep",
        disease_bias=True,
    ).eval()
    B = 2
    img = torch.randn(B, 1, 224, 224)
    ids = torch.ones(B, 24, dtype=torch.long)
    mask = torch.ones(B, 24, dtype=torch.long)
    with torch.no_grad():
        y = m([img, {"input_ids": ids, "attention_mask": mask}])
    assert y.shape == (B, 1, 224, 224), y.shape
    print("smoke forward OK", tuple(y.shape))
    print(json.dumps({k: {"total": v["total"], "decoder_block": v["decoder_block"]} for k, v in out.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
