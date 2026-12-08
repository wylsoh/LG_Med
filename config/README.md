# Configs

**Default:** [`training.yaml`](training.yaml) (bs16 base).

**Live variants** (only these stay in this folder):

| File | Diff vs base |
|------|----------------|
| `training_gran_*.yaml` | CSV under `data/qata_prompt_granularity/` + bs32 + name |
| `training_rich.yaml` | enriched rich-prompt CSV |
| `training_stage4.yaml` | `model_variant: stage4` + init_ckpt |
| `training_exp1a_loc.yaml` | Exp1a location-only |
| `training_exp1b_loc_disease.yaml` | Exp1b loc+disease |
| `training_exp1c_loc_opacity.yaml` | Exp1c loc+opacity |
| `training_exp1d_fullmix.yaml` | Exp1d full mix + neg 15% |
| `training_exp2_a0_random.yaml` | Exp2 A0: ConvNeXt random init |
| `training_exp2_a1_imagenet.yaml` | Exp2 A1: ImageNet (paper) |
| `training_exp2_a3_stat_shuffle.yaml` | Exp2 A3: IN→stat-matched reinit |
| `training_exp3_mix00.yaml` | Exp3 refer mix 0% |
| `training_exp3_mix05.yaml` | Exp3 refer mix 5% |
| `training_exp3_mix15.yaml` | Exp3 refer mix 15% |
| `training_exp3_mix25.yaml` | Exp3 refer mix 25% |
| `training_exp4_d1.yaml` | Exp4 d1 |
| `training_exp4_d2.yaml` | Exp4 d2 |
| `training_exp4_d3.yaml` | Exp4 d3 |
| `training_exp4_d3_skipfuse.yaml` | Exp4 d3_skipfuse |
| `training_exp4_d3_skipfuse_bias.yaml` | Exp4 d3_skipfuse_bias |

Finished / side-track YAMLs → [`archive/`](archive/) (crop, hier*, zone*, sized*, ssl, paper_bs32).

## Rules

1. **Do not add a new YAML** that only changes `experiment_name` / CSV / `train_data_pct`. Prefer CLI:
   ```bash
   python train.py --config ./config/training.yaml \
     --exp_name my_run --train_csv ... --test_csv ... --train_data_pct 25
   ```
2. New YAML only when you need a **structural** switch (`model_variant`, crop protocol, etc.).
3. Prefer extending `scripts/launch_matrix.sh` job lines over copying YAML.
