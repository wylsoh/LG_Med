# pct15 · gran_loc + stage4
Protocol: subset_seed=42 · train_data_pct=15 · test n=2113
stage4 warm-starts from `save_model/gran_full_best`（当前指向 pct25 canonical）。
**Dice 单位：%**

| ID | Acc | Dice (%) | Jaccard |
|----|----:|---------:|--------:|
| base_pct15 | 0.9705 | **87.92** | 0.7845 |
| base_t4_pct15 | 0.9715 | **88.18** | 0.7885 |
| gran_loc_pct15 | 0.9734 | **88.89** | 0.8000 |
| gran_loc_pct15_rerun | 0.9727 | **88.80** | 0.7985 |
| stage4_pct15_rerun | 0.9747 | **89.39** | 0.8082 |
| stage4_loc_pct15 | 0.9749 | **89.54** | 0.8106 |
