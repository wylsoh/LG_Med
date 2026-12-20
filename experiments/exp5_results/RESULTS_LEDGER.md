# Exp5 结果总账

默认 ckpt：`save_model/exp5_textfix_v4_best.ckpt`  
配方：`location` + `neg=0.25` + `contrast=0.5` + `wrongloc=0.5`

| 版本 | Dice | cross↓ | fail↓ | ΔDice↑ | IoU(ok,bad)↓ | Neg↑ | Gate |
|------|-----:|-------:|------:|-------:|-------------:|-----:|------|
| `official_loc` | 0.8568 | — | — | 0.028 | 0.882 | 0.00 | — |
| **`textfix_v4`** | **0.9026** | **0.754** | **0.362** | **0.244** | **0.488** | **1.00** | **PASS** |

源 JSON：`textfix_v4_*.json` / `official_loc_*.json` / `loc_shuffle_*.json`（仅此）。
