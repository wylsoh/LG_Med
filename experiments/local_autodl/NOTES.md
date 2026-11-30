# 本机 AutoDL 基线运行记录

> 机器：AutoDL 容器 · GPU RTX 2080 Ti  
> 代码：仓库 `main`（原始 LanGuideMedSeg，未合入他服扩展分支）

## 运行概况

| 项 | 内容 |
|----|------|
| 时间 | 2026-11-12 19:28:25 → 20:13:36（约 45 分钟） |
| 配置 | `config/training.yaml`：batch=16，lr=3e-4，patience=20 |
| 数据 | `../autodl-tmp/data/QaTa-COV19-v2/` |
| 产出权重 | `/root/LG_Med/save_model/medseg.ckpt`（≈979 MB） |
| 内存占用 | ≈4888 MB（见 `log_file/time_record.txt`） |

## Lightning 版本

| version | 说明 |
|--------:|------|
| 0–1 | 短跑 / 调试 |
| **2** | 主训练：至 epoch 31 早停；末次 val_dice≈0.872，val_MIoU≈0.773，train_dice≈0.933 |
| 3 | 后续短跑 |

> 本机尚未系统跑 test 集三指标对照表；论文级对比请用他服 `remote_server` 归档 + `evaluate.py`。

## 与他服实验的关系

- 本机：验证环境可跑、得到可用基线 ckpt。  
- 他服：完成 E1–E27 / C1–C4 全套消融与辅助监督（见 `../docs/PROGRESS_REPORT.md`）。
