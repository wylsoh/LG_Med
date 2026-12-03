"""Lightweight experiment helpers (closer to upstream LanGuideMedSeg).

Keeps only what multi-run work needs:
- short run folders under ``outputs/runs/``
- plain ``INFO.txt`` (key: value)
- abbreviated names + optional non-default batch tag
- NO code_snapshot / NO dual model publish trees
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


def _slug(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text).strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return (s or "exp")[:max_len]


_NAME_ABBREV = {
    "baseline_qata": "base",
    "agent_prompt_eval": "agent",
    "mask_classic": "classic",
    "rich_prompt": "rich",
    "original_prompt": "orig",
    "mask_grounded": "mg",
    "langguide": "lg",
    "baseline": "base",
    "retrain": "rt",
    "evaluate": "e",
    "eval": "e",
    "ssl_prompt": "ssl",
    "self_supervised": "ssl",
}


def abbreviate_name(text: str, max_len: int = 40) -> str:
    s = _slug(text, 80)
    for key in sorted(_NAME_ABBREV, key=len, reverse=True):
        repl = _NAME_ABBREV[key]
        s = re.sub(
            rf"(^|_)({re.escape(key)})(_|$)",
            lambda m, r=repl: f"{m.group(1)}{r}{m.group(3)}",
            s,
            flags=re.IGNORECASE,
        )
    s = re.sub(r"_20\d{6}(_\d{6})?(?=_|$)", "", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return (s or "exp")[:max_len]


def short_timestamp(when: Optional[datetime] = None) -> str:
    """``MMDD_HHMM`` without year."""
    return (when or datetime.now()).strftime("%m%d_%H%M")


def build_run_name(
    experiment_name: str,
    *,
    batch_size: Any = None,
    default_batch_size: int = 16,
    timestamp: Optional[str] = None,
) -> str:
    """e.g. ``1201_0130_base`` or ``1201_0130_base_rt_bs32``."""
    parts = [timestamp or short_timestamp(), abbreviate_name(experiment_name)]
    try:
        bs_i = int(batch_size) if batch_size is not None else None
    except Exception:
        bs_i = None
    if bs_i is not None and bs_i != int(default_batch_size):
        parts.append(f"bs{bs_i}")
    return "_".join(parts)


def build_ckpt_stem(*, experiment_name: str, **_ignored: Any) -> str:
    return abbreviate_name(experiment_name)


def is_verbose_ckpt_stem(stem: str) -> bool:
    s = str(stem or "")
    if not s or s in {"medseg", "medseg_rich", "model", "best", "checkpoint"}:
        return True
    if s.startswith("QaTa_") or "_lr" in s or "langguide_" in s:
        return True
    if "baseline_qata" in s or "rich_prompt" in s or "original_prompt" in s:
        return True
    if re.search(r"20\d{6}", s):
        return True
    return False


def _git(cmd: List[str], cwd: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", *cmd], cwd=str(cwd), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return None


def _info_value(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if abs(v) > 0 and abs(v) < 1e-2:
            return f"{v:.0e}"
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(str(x) for x in v) + "]"
    return str(v).replace("\n", " ").strip()


def write_run_info(run_dir: Path, fields: Dict[str, Any]) -> Path:
    """Plain ``INFO.txt`` with ``key: value`` lines."""
    run_dir = Path(run_dir)
    path = run_dir / "INFO.txt"
    existing: Dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#") or ":" not in line:
                continue
            k, _, rest = line.partition(":")
            existing[k.strip()] = rest.strip()

    order = [
        "run",
        "experiment",
        "phase",
        "created_at",
        "batch_size",
        "lr",
        "image_size",
        "ckpt_stem",
        "best_ckpt",
        "train_csv",
        "test_csv",
        "config",
        "git_head",
        "test_dice",
        "test_acc",
        "test_MIoU",
        "val_dice",
        "note",
    ]
    merged = dict(existing)
    for k, v in fields.items():
        if v is None or v == "":
            continue
        merged[str(k)] = _info_value(v)
    keys = [k for k in order if k in merged] + sorted(
        k for k in merged if k not in order
    )
    path.write_text("\n".join(f"{k}: {merged[k]}" for k in keys) + "\n", encoding="utf-8")
    return path


def outputs_runs_root(repo_root: Optional[Path] = None) -> Path:
    root = Path(repo_root) if repo_root else Path.cwd()
    return root / "outputs" / "runs"


def create_run_dir(
    experiment_name: str,
    *,
    batch_size: Any = None,
    lr: Any = None,
    config_src: Optional[str] = None,
    meta: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Path] = None,
    runs_root: Optional[str] = None,
) -> Path:
    """Create ``outputs/runs/<MMDD_HHMM>_<abbr>/`` (no code snapshot)."""
    root = Path(repo_root) if repo_root else Path.cwd()
    base = Path(runs_root) if runs_root else outputs_runs_root(root)
    base.mkdir(parents=True, exist_ok=True)

    name = build_run_name(experiment_name, batch_size=batch_size)
    run_dir = base / name
    if run_dir.exists():
        i = 2
        while (base / f"{name}_{i}").exists():
            i += 1
        run_dir = base / f"{name}_{i}"

    for sub in ("checkpoints", "eval"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    if config_src and Path(config_src).is_file():
        shutil.copy2(config_src, run_dir / "config.yaml")

    created = datetime.now().isoformat(timespec="seconds")
    head = _git(["rev-parse", "HEAD"], root)
    payload = {
        "run_name": run_dir.name,
        "experiment_name": experiment_name,
        "created_at": created,
        "batch_size": batch_size,
        "lr": lr,
        "run_dir": str(run_dir),
        "git_head": head,
    }
    if meta:
        payload.update(meta)
    (run_dir / "meta.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_run_info(
        run_dir,
        {
            "run": run_dir.name,
            "experiment": experiment_name,
            "phase": payload.get("phase", "train"),
            "created_at": created,
            "batch_size": batch_size,
            "lr": lr,
            "config": payload.get("config_path") or config_src,
            "train_csv": payload.get("train_csv_path"),
            "test_csv": payload.get("test_csv_path"),
            "git_head": head,
        },
    )
    update_registry(root)
    return run_dir


def resolve_experiment_name(args, config_path: str) -> str:
    name = getattr(args, "experiment_name", None)
    if name:
        return str(name)
    return Path(config_path).stem


def update_registry(repo_root: Optional[Path] = None) -> Path:
    """Scan ``outputs/runs/*/INFO.txt`` into ``outputs/registry.md``."""
    root = Path(repo_root) if repo_root else Path.cwd()
    runs = outputs_runs_root(root)
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    if runs.is_dir():
        for rdir in sorted(runs.iterdir()):
            if not rdir.is_dir():
                continue
            info: Dict[str, str] = {}
            ip = rdir / "INFO.txt"
            if ip.is_file():
                for line in ip.read_text(encoding="utf-8").splitlines():
                    if ":" in line and not line.lstrip().startswith("#"):
                        k, _, v = line.partition(":")
                        info[k.strip()] = v.strip()
            ckpts = list((rdir / "checkpoints").glob("epoch*_dice*.ckpt"))
            rows.append(
                {
                    "run": rdir.name,
                    "phase": info.get("phase", ""),
                    "dice": info.get("test_dice")
                    or info.get("val_dice")
                    or "",
                    "ckpt": ckpts[0].name if ckpts else "",
                    "path": str(rdir),
                }
            )

    lines = [
        "# Run registry",
        "",
        f"Updated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "| run | phase | dice | ckpt | path |",
        "|-----|-------|------|------|------|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['run']}` | {r['phase']} | {r['dice']} | `{r['ckpt']}` | `{r['path']}` |"
        )
    lines.append("")
    md = out_dir / "registry.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "registry.json").write_text(
        json.dumps(
            {"updated_at": datetime.now().isoformat(timespec="seconds"), "runs": rows},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return md

