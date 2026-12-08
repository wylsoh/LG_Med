# Paper Table 4 · data-amount (already finished 2026-12-05)

Protocol: `training.yaml` original prompt · bs32 · subset_seed=42 · test n=2113  
**Dice / Paper Dice / ΔDice 统一为 %**（ratio×100；Δ 为百分点）。

| pct | Acc | Dice (%) | Jaccard | Paper Dice (%) | ΔDice (pp) | status |
|----:|----:|---------:|--------:|---------------:|-----------:|--------|
| 10% | 0.9704 | **87.93** | 0.7846 | 83.12 | +4.81 | metrics ok; ckpt pruned → rerun done |
| 15% | 0.9715 | **88.18** | 0.7885 | 85.03 | +3.15 | metrics ok; ckpt pruned |
| 25% | 0.9751 | **89.49** | 0.8097 | 86.38 | +3.11 | metrics ok; ckpt pruned |
| 50% | 0.9774 | **90.60** | 0.8282 | 88.21 | +2.39 | metrics ok; ckpt pruned |
| 100% | 0.9781 | **90.97** | 0.8343 | 89.78 | +1.19 | base_pct100 |

Rerun note: `base_t4_pct10_rerun` test Dice **87.89%**（与上表 87.93% 接近）。
