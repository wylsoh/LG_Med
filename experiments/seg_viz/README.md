# Segmentation visualizations

Current AutoDL instance has **no GPU** and **2 GB RAM**, so fresh inference for exp3/exp4 ckpts could not be re-run here.

Shown below are existing qualitative galleries (same Input | GT | Pred | Overlay layout).

| File | Content |
|------|---------|
| `gallery_sgseg.png` | Worst / mid / best cases |
| `gallery_failures.png` | Failure modes (wrong place / overseg) |
| `best_example.png` | Dice 0.980 bilateral |
| `mid_example.png` | Dice 0.871 unilateral |
| `worst_example.png` | Dice 0.000 location miss |
| `../figures/exp5/` | Exp5 prompt-family fail panels |

Overlay legend: **Yellow**=TP, **Green**=FN (GT only), **Red**=FP (Pred only).

To regenerate for `exp4_d2` / mix00 / mix15 once a GPU instance is available:

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/viz_seg_results.py --scan 128 --bs 8
```
