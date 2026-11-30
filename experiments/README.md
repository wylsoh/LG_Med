# 实验数据归档说明

本目录汇总 **两台机器** 上的实验产物，并统一供查阅与导师汇报。

| 来源 | 目录 | 内容 |
|------|------|------|
| 他服（消融 / 辅助监督主战场） | `remote_server/` | lightning 日志 53 个 version、训练/评估 log、统计与相关性报告、代码快照 |
| 本机 AutoDL（基线复现） | `local_autodl/` | version_0–3、时间记录；权重仍在仓库根目录 `save_model/` |
| 文档 | `docs/` | 详细记录、汇总、汇报稿 |

---

## 推荐阅读顺序（汇报前）

1. **`RESULTS_TABLE.md`** ← **全实验对比总表**（论文 Acc/Dice/Jaccard + 训练协议 + 本机/消融/agent）  
2. **`EXPERIMENT_NAMING.md`** ← 权重/run 命名（对齐 [SSL4MIS](https://github.com/HiLab-git/SSL4MIS)）  
3. **`docs/PROGRESS_REPORT.md`** ← 面向导师的进度总结（最新归纳）  
4. `docs/EXPERIMENT_SUMMARY.md` ← TL;DR + 消融总表  
5. `docs/EXPERIMENTS.md` ← 需要抠细节时再看  
6. `remote_server/logs/` ← 原始 log / 相关性分析

机器可读：`RESULTS_TABLE.csv` / `RESULTS_TABLE.json`（`python scripts/export_results_table.py` 可从 CSV 重生 JSON）。  
发布权重目录：`experiments/models/`；旧 `save_model/medseg*.ckpt` 见 `save_model/MANIFEST.md`。

---

## 目录结构

```
experiments/
├── README.md
├── REGISTRY.md / REGISTRY.json   # 所有条件×runs 总表（自动生成）
├── conditions/                   # ★ 按实验条件分类 + 每次 run 冻结代码
│   ├── README.md
│   ├── baseline_qata/
│   ├── rich_prompt/
│   ├── mask_classic/
│   └── agent_prompt_eval/
├── docs/
├── remote_server/                # 他服历史消融归档
└── local_autodl/                 # 本机旧基线副本
```

新训练默认写入 `conditions/<condition>/runs/<时间戳>_<实验名>_bs*_lr*/`，内含 `code_snapshot/`（可回溯当次代码）。

---

## 他服 lightning version ↔ 实验对照（摘要）

完整数字以 `docs/` 内表格为准。有 **test_dice** 的代表版本：

| version | 实验 | test_dice（metrics.csv） |
|--------:|------|--------------------------:|
| 7 | E1 full | 0.8947 |
| 8 | E2 location | 0.8897 |
| 11 | E3 nature | 0.8273 |
| 13 | E4 quantity | 0.8308 |
| 15 | E5 keyword | 0.8881 |
| 17 | E6 aux_full | 0.8919 |
| 22/23 | E8 kw_nature | 0.8328 |
| 24 | E9 kw_quantity | 0.8340 |
| 25 | E10 kw_location | 0.8842 |

其余多为训练过程 val 曲线或后续辅助/结构实验；区域计数等以 `logs/eval_count.log` 与文档表为准。

---

## 归位说明（本次整理）

你刚放入仓库根目录的两项：

1. **`experiments/`**（他服实验数据与文档）→ 已拆成 `docs/` + `remote_server/`  
2. **`Languide_worktrees/`**（空路径残留）→ 已删除  

本机已有的 `lightning_logs/`、`log_file/` → 副本写入 `local_autodl/`（根目录原路径仍保留，方便本机继续训练）。
