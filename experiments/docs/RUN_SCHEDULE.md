# 剩余实验调度（吃满 4090）

## 策略
- **双卡位并行** `MAX_PARALLEL=2`：两份 bs32 训练约 8.5–10GB×2 ≈ 18–20GB / 24GB
- Exp5 contrast 约占 13GB → 独占；空余 ~10GB 先跑 **Exp1c 评测**
- TF32 + cudnn.benchmark + pin_memory 加速
- RefCOCO 8000 真实 referring（Exp3）

## 顺序
1. Exp5 textfix（进行中）∥ Exp1c eval  
2. 之后双开：Exp1d + Exp2-A3 → Exp3 mix05+15 → mix25+Exp4-d2 → skipfuse 对  
3. 汇总

```bash
# 日志
tail -f outputs/matrix_logs/remaining_suite.nohup
nvidia-smi
```

## 监督进程（常驻）

```bash
# 启动（已在跑）
nohup python -u scripts/watch_exp_queue.py >/dev/null 2>&1 &

# 查看状态
bash scripts/exp_queue_status.sh

# 日志 / 状态
tail -f outputs/matrix_logs/watch_exp_queue.log
cat outputs/matrix_logs/watch_exp_queue_state.json
```

行为：每 30s 心跳；GPU 空位且 free≥10GB 时自动补跑；训练结束后自动评测写 JSON；接管已在跑的 job。
