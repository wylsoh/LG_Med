"""Build offline BERT token-level semantic lexicon D [P, 768] from train split only.

Strictly uses the 80% train split (no valid/test leakage). Extracts last-layer
CXR-BERT hidden states of valid content tokens and runs pure-PyTorch GPU K-Means++
to produce P semantic basis vectors.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


@torch.no_grad()
def gpu_kmeans(x: torch.Tensor, k: int, n_iters: int = 60, seed: int = 42):
    """Fast L2 K-Means++ on GPU (x: [N, D] float32)."""
    device = x.device
    n, d = x.shape
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    # K-Means++ init (subsample pool if N is huge for fast init)
    idx0 = torch.randint(0, n, (1,), generator=g, device=device).item()
    centers = torch.empty((k, d), device=device, dtype=x.dtype)
    centers[0] = x[idx0]
    min_dist2 = ((x - centers[0]) ** 2).sum(dim=1)
    for c in range(1, k):
        probs = min_dist2 / min_dist2.sum().clamp_min(1e-12)
        nxt = torch.multinomial(probs, 1, generator=g).item()
        centers[c] = x[nxt]
        d2 = ((x - centers[c]) ** 2).sum(dim=1)
        min_dist2 = torch.minimum(min_dist2, d2)

    # Lloyd iterations in chunks to bound VRAM
    labels = torch.empty(n, dtype=torch.long, device=device)
    x_norm2 = (x * x).sum(dim=1, keepdim=True)  # [N, 1]
    chunk = 16384
    for _ in range(n_iters):
        c_norm2 = (centers * centers).sum(dim=1).unsqueeze(0)  # [1, K]
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            dist = x_norm2[s:e] + c_norm2 - 2.0 * (x[s:e] @ centers.t())
            labels[s:e] = dist.argmin(dim=1)

        new_centers = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device, dtype=x.dtype)
        new_centers.index_add_(0, labels, x)
        counts.index_add_(0, labels, torch.ones(n, device=device, dtype=x.dtype))
        non_empty = counts > 0
        new_centers[non_empty] /= counts[non_empty].unsqueeze(1)
        if not non_empty.all():
            reinit_idx = torch.randint(0, n, (int((~non_empty).sum().item()),), generator=g, device=device)
            new_centers[~non_empty] = x[reinit_idx]
        shift = (new_centers - centers).norm(dim=1).max().item()
        centers = new_centers
        if shift < 1e-4:
            break

    return centers.cpu(), labels.cpu().numpy()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", default="./data/prompt_gran/train_location.csv")
    ap.add_argument("--bert_type", default="./lib/BiomedVLP-CXR-BERT-specialized")
    ap.add_argument("--num_protos", type=int, default=64)
    ap.add_argument("--train_pct", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_len", type=int, default=24)
    ap.add_argument("--out", default="./data/spalex_lexicon_p64.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.train_csv)
    caps = list(df["Description"].fillna("").astype(str))
    # Strict 80% train split (identical to utils/dataset.py QaTa)
    cut = int(0.8 * len(caps))
    caps = caps[:cut]
    if args.train_pct < 100:
        rng = np.random.RandomState(args.seed)
        k = max(1, int(round(len(caps) * args.train_pct / 100.0)))
        idx = sorted(rng.choice(len(caps), size=k, replace=False).tolist())
        caps = [caps[i] for i in idx]
    print(f"[lexicon] train captions={len(caps)} (pct={args.train_pct}, seed={args.seed})")

    tok = AutoTokenizer.from_pretrained(args.bert_type, trust_remote_code=True)
    bert = AutoModel.from_pretrained(
        args.bert_type, output_hidden_states=True, trust_remote_code=True
    ).to(device).eval()

    special_ids = set(tok.all_special_ids)
    punct_tokens = {",", ".", ";", ":", "-", "/", "(", ")"}

    feats = []
    words = []
    bs = 128
    for i in range(0, len(caps), bs):
        batch_caps = caps[i : i + bs]
        enc = tok(
            batch_caps,
            padding="max_length",
            truncation=True,
            max_length=args.max_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        out = bert(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
        h = out["hidden_states"][-1].cpu()  # [B, L, 768]
        ids_cpu = enc["input_ids"]
        mask_cpu = enc["attention_mask"]

        for b in range(h.size(0)):
            for t in range(h.size(1)):
                if mask_cpu[b, t].item() == 0:
                    continue
                tid = ids_cpu[b, t].item()
                if tid in special_ids:
                    continue
                w = tok.convert_ids_to_tokens(tid)
                if w in punct_tokens:
                    continue
                feats.append(h[b, t])
                words.append(w)

    X = torch.stack(feats, dim=0).float().to(device)
    print(f"[lexicon] extracted {X.shape[0]} content tokens, dim={X.shape[1]}")

    centers, labels = gpu_kmeans(X, k=args.num_protos, n_iters=80, seed=args.seed)

    top_words = []
    for c in range(args.num_protos):
        c_words = [words[j] for j in range(len(words)) if labels[j] == c]
        top3 = [f"{w}({cnt})" for w, cnt in Counter(c_words).most_common(3)]
        top_words.append((c, len(c_words), ", ".join(top3)))

    print(f"[lexicon] sample clusters (first 20 of {args.num_protos}):")
    for c, n, tw in top_words[:20]:
        print(f"  proto {c:02d} (n={n:5d}): {tw}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "lexicon": centers,
            "num_protos": args.num_protos,
            "train_pct": args.train_pct,
            "seed": args.seed,
            "n_tokens": int(X.shape[0]),
            "top_words": top_words,
        },
        out_path,
    )
    print(f"[lexicon] saved -> {out_path} shape={tuple(centers.shape)}")


if __name__ == "__main__":
    main()
