# Configs

**Default:** [`training.yaml`](training.yaml) (bs16 base).

**Live variants** (only these stay in this folder):

| File | Diff vs base |
|------|----------------|
| `training_gran_*.yaml` | CSV under `data/qata_prompt_granularity/` + bs32 + name |
| `training_rich.yaml` | enriched rich-prompt CSV |
| `training_stage4.yaml` | `model_variant: stage4` + init_ckpt |

Finished / side-track YAMLs → [`archive/`](archive/) (crop, hier*, zone*, sized*, ssl, paper_bs32).

## Rules

1. **Do not add a new YAML** that only changes `experiment_name` / CSV / `train_data_pct`. Prefer CLI:
   ```bash
   python train.py --config ./config/training.yaml \
     --exp_name my_run --train_csv ... --test_csv ... --train_data_pct 25
   ```
2. New YAML only when you need a **structural** switch (`model_variant`, crop protocol, etc.).
3. Prefer extending `scripts/launch_matrix.sh` job lines over copying YAML.
