# LanGuideMedSeg 项目使用说明书

> 基于 MICCAI 2023 论文 *Ariadne’s Thread: Using Text Prompts to Improve Segmentation of Infected Areas from Chest X-ray images*  
> 本仓库当前环境：本机 AutoDL（基线复现）+ 他服实验归档（`experiments/`）

---

## 1. 项目是做什么的

用**文本提示**引导胸部 X 光图上的 COVID-19 感染区域分割。  
每张图对应一句三属性描述（性质 / 数量 / 方位），模型用视觉编码器 + 文本编码器，经 GuideDecoder 交叉注意力融合后输出分割 mask。

**后续研究主线**（见 `experiments/docs/`）：论文消融曾报告「单独方位句优于完整三句」——我们在同一数据上系统复现、解释，并尝试辅助监督 / 结构改动以提升分割与区域计数。

**Agent 提示词闭环（最小原型）**：详见 **`agent_prompt/CONTINUE.md`**（会话交接 / 接着跑实验）与 `agent_prompt/README.md`。  
流程：粗特征 → 智能体生成三句提示 → 一致性反馈修正。无 GPU 评估：`eval_agent_metrics.py`；AutoDL 真实 Dice：`eval_agent_langguide.py`。代理结果：`agent_prompt/runs/EVAL_SUMMARY.md`。

---

## 2. 目录架构

```
LG_Med/
├── train.py / evaluate.py     # 训练与测试（上游风格 + 轻量 run 目录）
├── config/training.yaml       # 超参与数据路径
├── engine/wrapper.py          # Lightning 封装
├── utils/                     # model / layers / dataset / experiment
├── lib/                       # 本地预训练（CXR-BERT / ConvNeXt）
├── save_model/                # 便捷权重副本（带 dice 名）
├── outputs/runs/              # ★ 每次训练/评估产物 + TensorBoard
├── experiments/               # 结果表 / 历史归档 / 汇报文档
├── USAGE.md
└── requirements.txt
```

### 数据流（训练）

```
train.csv + 图像
    → QaTa Dataset（tokenize + 图像增强）
    → DataLoader
    → LanGuideMedSegWrapper
         ├─ Vision: ConvNeXt-tiny（多尺度特征）
         ├─ Text: CXR-BERT（冻结）→ 投影
         └─ GuideDecoder ×3 + 上采样 → mask
    → DiceCELoss + Acc/Dice/Jaccard
    → checkpoint → outputs/runs/.../checkpoints/ + save_model/
```

---

## 3. 环境准备

### 3.1 依赖

```bash
# 建议 Python 3.8
pip install -r requirements.txt
# 主要版本见 README：torch 1.12 / lightning 1.9 / transformers 4.24 / monai 1.0.1
```

他服实验环境曾使用：`torch 2.4.1` + 同系列 lightning/transformers，扩展分支代码见 `experiments/remote_server/code_snapshot/`（**不是**当前 `main` 源码）。

### 3.2 预训练模型

放到本地（或改 YAML 为 HuggingFace 在线名）：

| 模型 | 路径 |
|------|------|
| CXR-BERT-specialized | `./lib/BiomedVLP-CXR-BERT-specialized/` |
| ConvNeXt-tiny-224 | `./lib/convnext-tiny-224/` |

需含 `pytorch_model.bin` 与对应 config。

### 3.3 数据集 QaTa-COV19-v2

本机路径（见 `config/training.yaml`）：

```yaml
DATA:
  train_csv_path: ../autodl-tmp/data/QaTa-COV19-v2/prompt/train.csv
  train_root_path: ../autodl-tmp/data/QaTa-COV19-v2/Train
  test_csv_path:  ../autodl-tmp/data/QaTa-COV19-v2/prompt/test.csv
  test_root_path: ../autodl-tmp/data/QaTa-COV19-v2/Test
```

- 图像与 mask：Kaggle QaTa-COV19  
- 文本标注：参考 LViT 仓库第三方标注  
- 规模：train 7145 / test 2113；图像 224×224

文本格式示例：

```text
Bilateral pulmonary infection, two infected areas, all left lung and middle lower right lung.
```

---

## 4. 快速开始（本机基线）

### 训练

```bash
cd /root/LG_Med
python train.py --config ./config/training.yaml
# 可选短名：python train.py --config ./config/training.yaml --exp_name base
```

产物：`outputs/runs/<MMDD_HHMM>_<abbr>/`（`INFO.txt`、`checkpoints/epochXX_dice*.ckpt`、Lightning TensorBoard）。

| 项 | 含义 | 当前值 |
|----|------|--------|
| `train_batch_size` | 训练 batch | 16 |
| `lr` | AdamW 学习率 | 3e-4 |
| `device` | **GPU 数量**（非卡号） | 1 |
| `patience` | early stopping | 20 |

选点：`val_loss` 最小；ckpt 文件名带 **val dice**。  
训练曲线用 **TensorBoard** 看（完整教程见下方 **§4.1**）。

验证集分割图默认写入 TensorBoard（朝向已按磁盘 CXR **转正**；含输入胸片）：

| TB 标签 | 内容 |
|---------|------|
| `val/input_cxr` | 输入胸片 |
| `val/gt_mask` | GT（绿） |
| `val/pred_mask` | Pred（红） |
| `val/overlay` | 胸片 + GT + Pred |
| `val/panel_input_gt_pred_overlay` | 四行拼图 |

```bash
# 默认开启；样本数 yaml: val_vis_num: 4
python train.py --config ./config/training.yaml
# 关闭：
python train.py --config ./config/training.yaml --no_log_val_images
```

### 4.1 TensorBoard 基础教程（看正在跑的实验）

本仓库训练走 PyTorch Lightning，`logger=True` 时会在 **本次 run 目录**下写事件文件，目录形如：

```text
<run_dir>/lightning_logs/tb/events.out.tfevents.*
```

常见 `<run_dir>`：

| 布局 | 路径 |
|------|------|
| 当前默认（短名） | `outputs/runs/<MMDD_HHMM>_<abbr>/` |
| 条件归档（历史 / 部分重训） | `experiments/conditions/<condition>/runs/<时间戳>_.../` |

#### 一步打开（推荐）

```bash
cd /root/LG_Med

# 1) 只看某一个正在跑的 run（把路径换成你的 run_dir）
tensorboard --logdir \
  experiments/conditions/baseline_qata/runs/20261201_010654_baseline_retrain_20261201_bs32_lr3e-04/lightning_logs \
  --host 0.0.0.0 --port 6006 --reload_interval 30

# 2) 对比多个 run：指到「上一级 runs/」即可（每个子目录一个曲线）
tensorboard --logdir outputs/runs --host 0.0.0.0 --port 6006
# 或：
tensorboard --logdir experiments/conditions/baseline_qata/runs --host 0.0.0.0 --port 6006
```

浏览器打开：`http://127.0.0.1:6006`（本机）或 AutoDL 控制台里映射的 **自定义服务** 地址。

训练开始后终端也会打印类似：

```text
[exp] TensorBoard: tensorboard --logdir <run_dir>/lightning_logs --port 6006
```

#### AutoDL 上怎么访问

1. **自定义服务**：把容器端口 `6006`（或你用的端口）映射出去，按控制台给的公网链接打开。  
2. **SSH 隧道**（本机浏览器）：

```bash
ssh -L 6006:127.0.0.1:6006 <你的AutoDL_SSH>
# 然后本机打开 http://127.0.0.1:6006
```

3. AutoDL 若已自带 TensorBoard 盯着 `/root/tf-logs`（常见默认 **6007**），可把当前 run 链过去：

```bash
mkdir -p /root/tf-logs
ln -sfn /path/to/<run_dir>/lightning_logs/tb \
  /root/tf-logs/<起个好认的名字>
# 刷新已有 TB 页面即可看到新 run
```

本机当前重训已可这样看：

- 专用实例：`http://<机器>:6006`（logdir = 上述 `.../20261201_010654_.../lightning_logs`）  
- 或 AutoDL 默认 TB（若开着）：`/root/tf-logs/baseline_retrain_20261201_bs32` → 端口以控制台为准（常见 6007）

#### 页面里看什么

| 面板 | 指标 | 含义 |
|------|------|------|
| SCALARS | `val_loss` | **选点依据**（越小越好） |
| SCALARS | `val_dice` / `val_MIoU` / `val_acc` | 验证集分割质量 |
| SCALARS | `train_loss` / `train_dice` … | 训练集；过拟合时 train↑ val↓ |
| HPARAMS | （若有） | 本次超参快照 |
| IMAGES | `val/input_cxr` 等（默认开） | 朝向正确的输入胸片 / GT / Pred / overlay |

左侧勾选不同 run 可叠加对比。注意：**TB 里是验证集曲线**，论文 Table 1 的 test 数仍要训完后跑 `evaluate.py`。

#### 小技巧

- `--reload_interval 30`：训练中大约每 30s 刷一次新点。  
- 找不到曲线：确认 `<run_dir>/lightning_logs/` 下有 `events.out.tfevents.*`（有的版本在 `lightning_logs/tb/`）。  
- 端口占用：`tensorboard --port 6008 ...` 换端口即可。  
- 后台跑：`nohup tensorboard ... > log_file/tensorboard_6006.log 2>&1 &`

### 评估（必须用 test 集）

与上游相同：固定读 `./save_model/medseg.ckpt`，屏幕打印 Acc / Dice / Jaccard（MIoU）。

```bash
python evaluate.py --config ./config/training.yaml
# 测其它权重时先改软链，例如：
# ln -sfn base_rt_best.ckpt save_model/medseg.ckpt
```

> 训练打印的是 **验证集** 指标，与论文 Table 1 的 **测试集** 不可混用。

### 本机基线权重

| 项 | 值 |
|----|-----|
| L-Base（bs16） | `save_model/base_best.ckpt`（=`medseg.ckpt`）· test Dice **0.9079** |
| L-Base32（论文 bs32 重训） | `save_model/base_rt_best.ckpt` · best epoch **23** · test Dice **0.9073** |
| 产物目录 | `outputs/runs/1201_0106_base_rt_bs32/` |
| GPU | RTX 2080 Ti |

总表：`experiments/RESULTS_TABLE.md`

---

## 5. 实验归档怎么读

| 文档 | 用途 |
|------|------|
| [`experiments/README.md`](experiments/README.md) | 归档目录说明 + 阅读顺序 |
| [`experiments/docs/PROGRESS_REPORT.md`](experiments/docs/PROGRESS_REPORT.md) | **导师汇报用进度总结（推荐）** |
| [`experiments/docs/EXPERIMENT_SUMMARY.md`](experiments/docs/EXPERIMENT_SUMMARY.md) | 结论速览与总表 |
| [`experiments/docs/EXPERIMENTS.md`](experiments/docs/EXPERIMENTS.md) | 逐实验完整记录 |
| [`experiments/docs/REPORT.md`](experiments/docs/REPORT.md) | 较早一版汇报稿 |

原始日志：`experiments/remote_server/logs/`、`lightning_logs/version_*`。

---

## 6. 常见问题

1. **OOM**：先降 `train_batch_size`；基线无 aux 时 batch=16 峰值约 4 GB 量级。  
2. **`device` 写错**：YAML 里是 GPU **个数**；指定物理卡用 `CUDA_VISIBLE_DEVICES=0`。  
3. **论文数字对不上**：用 `evaluate.py` 看 test，不要用训练时的 val。  
4. **连通域 count_acc**：评估前需面积过滤（&lt;200px）；且模型输出已是 sigmoid 概率，脚本勿再套一层 sigmoid。  
5. **扩展实验代码不在 main**：他服消融/辅助头等在扩展分支；本仓库 `main` 保持原版可跑，代码快照仅作参考。

---

## 7. 引用

```
@inproceedings{zhong2023ariadne,
  title={Ariadne’s Thread: Using Text Prompts to Improve Segmentation of Infected Areas from Chest X-ray Images},
  author={Zhong, Yi and Xu, Mengqiu and Liang, Kongming and Chen, Kaixin and Wu, Ming},
  booktitle={MICCAI},
  year={2023}
}
```
