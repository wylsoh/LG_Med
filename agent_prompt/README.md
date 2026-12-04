# Agent Prompt Loop

Minimal prototype: coarse visual cues → three-sentence QaTa-style prompt → consistency feedback.

Session notes / literature / handoff: see [`archive/`](archive/). Proxy + real Dice summary: [`runs/EVAL_SUMMARY.md`](runs/EVAL_SUMMARY.md).

## Quick demo (no torch)

```bash
cd /root/LG_Med
python3 agent_prompt/demo_agent_loop.py
python3 agent_prompt/demo_agent_loop.py --profile left --bad-init --rounds 2
```

## Eval entrypoints (live under `agent_prompt/`)

```bash
python3 agent_prompt/eval_agent_metrics.py \
  --csv data/qata_prompt/test.csv \
  --out agent_prompt/runs/eval_qata_test.json

python3 agent_prompt/eval_agent_langguide.py \
  --out agent_prompt/runs/eval_langguide_test.json

python3 agent_prompt/eval_prompt_variants.py --limit 128
```

## Package modules

| File | Role |
|------|------|
| `features.py` / `cues_from_text.py` | Visual / text cues |
| `prompt_agent.py` / `feedback.py` / `loop.py` | Draft → refine |
| `metrics.py` / `langguide_bridge.py` | Scoring + real segmentor hook |
| `rich_prompts.py` / `lesion_size.py` / `lung_zones.py` | Rich / size / anatomy helpers |
| `demo_agent_loop.py` / `eval_*.py` | CLI entrypoints |
