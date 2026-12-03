> **Note (2026-12-03):** Raw `logs/` / `code_snapshot/` / Lightning dumps were removed from the repo as dirty artifacts. Numbers below are an index only; see `experiments/docs/` and `RESULTS_TABLE.md` for curated results.

# 他服 Lightning version ↔ 实验对照表

依据各 `version_*/hparams.yaml` 中的 `model_save_filename` / `text_mode` 整理。  
带 test 指标的来自该 version 的 `metrics.csv`；仅 val 的标 `v:`。

| ver | filename | text_mode | test/val dice |
|----:|----------|-----------|---------------|
| 0 | medseg | (default) | v:0.856 |
| 1 | medseg_full | full | — |
| 2 | medseg_location | location | — |
| 3 | medseg_full | full | v:0.762 |
| 5 | medseg_full | full | v:0.855 |
| 6 | medseg_location | location | v:0.849 |
| **7** | **medseg_full (E1)** | full | **0.8947** |
| **8** | **medseg_location (E2)** | location | **0.8897** |
| 9 | medseg_nature | nature | v:0.797 |
| 10 | medseg_quantity | quantity | v:0.784 |
| **11** | **medseg_nature (E3)** | nature | **0.8273** |
| 12 | medseg_keyword | keyword | v:0.860 |
| **13** | **medseg_quantity (E4)** | quantity | **0.8308** |
| 14 | medseg_aux_full | full | v:0.855 |
| **15** | **medseg_keyword (E5)** | keyword | **0.8881** |
| 16 | medseg_aux_location | location | v:0.848 |
| **17** | **medseg_aux_full (E6)** | full | **0.8919** |
| 18–20 | kw_* 训练过程 | kw_* | val |
| 21 | medseg_aux_location (E7 相关) | location | 0.8755 |
| **22/23** | **kw_nature (E8)** | kw_nature | **0.8328** |
| **24** | **kw_quantity (E9)** | kw_quantity | **0.8340** |
| **25** | **kw_location (E10)** | kw_location | **0.8842** |
| 27–31 | count_* (C1–C3) | full/location | 崩溃/投机 |
| 29+ | aux_quantity_weighted (C4) 等 | full | 见文档总表 |
| 32–49 | aux_nature / clip / film / tanda / side_gate / no_text / mix_kw … | — | 见 EXPERIMENTS.md |
| 50 | full_rerun (E25) | full | 文档：0.8891 |
| 51 | full_seed42 (E26) | full | 文档：0.8923 |
| 52 | no_pos_full (E27) | full | 文档：0.8950 |

> 后期实验的 test 三指标与 count_acc 以 `logs/eval_count.log` + `docs/EXPERIMENT_SUMMARY.md` 为准（部分 version 的 metrics.csv 仅含 val）。
