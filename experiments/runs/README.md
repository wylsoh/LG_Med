# 已迁移

新布局见 **`../conditions/`**。

旧的扁平 `experiments/runs/<timestamp>_...` 不再作为默认输出路径。
请使用：

```bash
python train.py --config ./config/training_rich.yaml
# -> experiments/conditions/rich_prompt/runs/<timestamp>_rich_prompt_bs16_lr...
```
