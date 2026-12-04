# 新机器开场提示（复制下方代码块即可）

机器：`ssh -p 19510 root@connect.westc.seetacloud.com` · 工作区 `/root/LG_Med` · GPU RTX A4000

```text
请先读：AGENTS.md、agent_prompt/CONTINUE.md、agent_prompt/runs/EVAL_SUMMARY.md、
experiments/RESULTS_TABLE.md、experiments/EXPERIMENT_NAMING.md、USAGE.md。

环境（本机 SeetaCloud / AutoDL West）：
- 仓库：/root/LG_Med · 分支 cursor/agent-prompt-loop-6758
- 数据：../autodl-tmp/data/QaTa-COV19-v2/（test n=2113）
- 骨干：./lib/{BiomedVLP-CXR-BERT-specialized,convnext-tiny-224}
- 权重：save_model/{base_best,base_rt_best,rich_best,medseg}.ckpt
- Python：source /root/miniconda3/etc/profile.d/conda.sh ；用 conda 的 python

已完成的关键结论：
1) evaluate.py 已恢复上游原版（固定读 save_model/medseg.ckpt；换权重用软链）。
   论文 Table 1 = test；训练屏幕 = val。报分一律用 evaluate 的 test。
2) 训练布局已精简：outputs/runs/<MMDD_HHMM>_<abbr>/ + INFO.txt +
   epochXX_dice*.ckpt；logger=True（原版 TB）；无默认 code_snapshot。
   可选验证面板：--log_val_images
3) 基线数字（torchmetrics 全局 Dice，test）：
   - 论文 Our Method：0.8978
   - L-Base (bs16)：0.9079 · L-Base32：0.9073 · L-Rich：0.9085
   - 干净克隆上游重训 O-Official：0.9104（见 experiments/OFFICIAL_RERUN.md）
   → ~0.91 相对论文偏高主要是训练随机性，不是本仓库评测算错。
4) Agent 提示闭环：proxy + 全量 LanGuide eval 已跑；rich 重训已对齐 OOD。
   下一步优先：refine 策略 / 真实 segment_fn 闭环 / 可选 mask_classic 重训。

工作约定：
- 改架构先征得同意；优先原版可视化（TB），勿再堆 evaluate 对比图导出。
- 新训写入 outputs/runs/；结果更新 RESULTS_TABLE.md。
- 无 GPU 时只跑 demo_agent_loop.py / eval_agent_metrics.py。

请确认 GPU/数据/ckpt 可用后，根据 CONTINUE.md §9 建议的下一刀继续；
若我没有指定任务，先做一次环境自检并简要汇报状态。
```
