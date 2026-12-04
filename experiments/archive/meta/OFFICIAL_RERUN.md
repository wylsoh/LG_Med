# Official repo clean re-run

Clone: `/root/autodl-tmp/LanGuideMedSeg-MICCAI2023`（Junelin2333 upstream, `--depth 1`）

| 项 | 值 |
|--|--|
| Config | 上游 `training.yaml`：bs=**32**, lr=3e-4, patience=20 |
| Data / backbone | symlink → AutoDL QaTa + `LG_Med/lib` |
| Code patch | 仅 1 行：`wrapper.configure_optimizers` 用 `self.lr`（上游 `self.hparams.lr` 在此环境 KeyError） |
| Best | epoch **23**, val_dice **0.8810**, val_loss 0.1905；early-stop **43** |
| ckpt | `.../save_model/medseg.ckpt` |
| **Test**（原版 `evaluate.py`） | Acc **0.9785** · Dice **0.9104** · Jaccard **0.8356** |

结论：纯官方代码 + 同数据/环境，test Dice 仍 ≈0.91，**不是 LG_Med 改动虚高**。
