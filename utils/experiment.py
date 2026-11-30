"""Experiment runs: condition folders, informative names, frozen code snapshots.

Layout::

  experiments/
    REGISTRY.json / REGISTRY.md
    conditions/
      <condition>/                 # e.g. rich_prompt, baseline_qata
        README.md
        data_ref.json              # csv / prompt lineage
        runs/
          1201_0117_rich/   # MMDD_HHMM + abbr; bs≠16 → …_bs32
            meta.json
            config.yaml
            code_version.json      # git rev + dirty flag
            code_snapshot/         # frozen copies of train/eval/engine/utils/...
            git_diff.patch         # uncommitted diff at launch (if any)
            checkpoints/
            lightning_logs/
            logs/train.log
            eval/
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


# Source files/dirs frozen into each run for rollback.
DEFAULT_SNAPSHOT_PATHS: Sequence[str] = (
    "train.py",
    "evaluate.py",
    "eval_agent_langguide.py",
    "eval_prompt_variants.py",
    "engine",
    "utils",
    "config",
    "agent_prompt",
    "scripts/generate_training_prompts.py",
    "scripts/export_prompt_csv_for_training.py",
)


def _slug(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text).strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return (s or "exp")[:max_len]


def _fmt_lr(lr: Any) -> str:
    try:
        v = float(lr)
        return f"{v:.0e}" if v < 1e-2 else f"{v:g}"
    except Exception:
        return _slug(lr, 12)


# Long tokens → short tags (applied longest-first).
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
}


def abbreviate_name(text: str, max_len: int = 40) -> str:
    """Compress common phrases; strip date stamps like ``_20261201``."""
    s = _slug(text, 80)
    for key in sorted(_NAME_ABBREV, key=len, reverse=True):
        repl = _NAME_ABBREV[key]
        s = re.sub(
            rf"(^|_)({re.escape(key)})(_|$)",
            lambda m, r=repl: f"{m.group(1)}{r}{m.group(3)}",
            s,
            flags=re.IGNORECASE,
        )
    # drop calendar suffixes that are not meaningful once meta.json exists
    s = re.sub(r"_20\d{6}(_\d{6})?(?=_|$)", "", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return (s or "exp")[:max_len]


def conditions_root(repo_root: Optional[Path] = None) -> Path:
    root = Path(repo_root) if repo_root else Path.cwd()
    return root / "experiments" / "conditions"


def condition_dir(condition: str, repo_root: Optional[Path] = None) -> Path:
    return conditions_root(repo_root) / _slug(condition, 64)


def runs_root_for_condition(condition: str, repo_root: Optional[Path] = None) -> Path:
    return condition_dir(condition, repo_root) / "runs"


def short_timestamp(when: Optional[datetime] = None) -> str:
    """Compact stamp without year: ``MMDD_HHMM`` (e.g. ``1201_0117``)."""
    dt = when or datetime.now()
    return dt.strftime("%m%d_%H%M")


def build_run_name(
    experiment_name: str,
    *,
    batch_size: Any = None,
    lr: Any = None,
    extra: Optional[str] = None,
    timestamp: Optional[str] = None,
    default_batch_size: int = 16,
    include_lr: bool = False,
    include_timestamp: bool = True,
) -> str:
    """Short run folder name with month-day time (no year).

    Examples::
      1201_0117_rich
      1201_0117_base_rt_bs32

    Collisions are resolved by ``create_run_dir`` with ``_2``, ``_3``, …
    """
    parts: List[str] = []
    if include_timestamp:
        parts.append(timestamp or short_timestamp())
    parts.append(abbreviate_name(experiment_name))
    try:
        bs_i = int(batch_size) if batch_size is not None else None
    except Exception:
        bs_i = None
    if bs_i is not None and bs_i != int(default_batch_size):
        parts.append(f"bs{bs_i}")
    if include_lr and lr is not None:
        parts.append(f"lr{_fmt_lr(lr)}")
    if extra:
        parts.append(abbreviate_name(extra, 16))
    return "_".join(parts)


def build_ckpt_stem(
    *,
    experiment_name: str,
    extra: Optional[str] = None,
    **_ignored: Any,
) -> str:
    """Short weight stem.

    Examples::
      base
      rich
      base_rt
    """
    parts = [abbreviate_name(experiment_name)]
    if extra:
        parts.append(abbreviate_name(extra, 16))
    return "_".join(parts)


def is_verbose_ckpt_stem(stem: str) -> bool:
    """True if stem looks legacy/verbose and should be rebuilt."""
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


def models_root(repo_root: Optional[Path] = None) -> Path:
    """Published weights root, SSL4MIS-like ``model/{exp}/...``."""
    root = Path(repo_root) if repo_root else Path.cwd()
    return root / "experiments" / "models"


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
    """Write / merge a plain ``INFO.txt`` (``key: value`` per line).

    Keeps experiment details that we intentionally omit from folder names
    (full datetime, lr, default bs, csv paths, etc.).
    """
    run_dir = Path(run_dir)
    path = run_dir / "INFO.txt"
    existing: Dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if ":" not in line:
                continue
            k, _, rest = line.partition(":")
            existing[k.strip()] = rest.strip()

    # preferred key order first, then any extras
    order = [
        "run",
        "condition",
        "experiment",
        "phase",
        "created_at",
        "dataset",
        "method",
        "ckpt_stem",
        "batch_size",
        "lr",
        "image_size",
        "train_csv",
        "test_csv",
        "train_root",
        "test_root",
        "config",
        "ckpt",
        "git_head",
        "git_branch",
        "git_dirty",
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
    lines = [f"{k}: {merged[k]}" for k in keys]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def publish_run_model(
    run_dir: Path,
    *,
    ckpt_src: Path,
    stem: str,
    dataset: str = "QaTa",
    experiment_name: str,
    model_name: str = "langguide",
    metrics: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, str]:
    """Copy best ckpt into ``experiments/models/{dataset}/{exp}/{model}/``.

    Mirrors SSL4MIS layout::
      model/{exp}/{model}/
        {model}_best_model.ckpt
        epoch{E}_dice{D}.ckpt
        RUN_DIR.txt / log.txt / publish_meta.json
    """
    root = Path(repo_root) if repo_root else Path.cwd()
    out_dir = (
        models_root(root)
        / _slug(dataset, 32)
        / _slug(experiment_name, 64)
        / _slug(model_name, 32)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, str] = {}
    best_alias = out_dir / "best_model.ckpt"
    method_alias = out_dir / f"{_slug(model_name, 32)}_best_model.ckpt"
    shutil.copy2(ckpt_src, best_alias)
    if method_alias.resolve() != Path(best_alias).resolve():
        try:
            if method_alias.exists() or method_alias.is_symlink():
                method_alias.unlink()
            os.link(str(best_alias), str(method_alias))
        except Exception:
            shutil.copy2(ckpt_src, method_alias)
    paths["best_model"] = str(best_alias)

    scored: Optional[Path] = None
    if metrics:
        epoch = metrics.get("epoch")
        dice = (
            metrics.get("val_dice")
            or metrics.get("dice")
            or metrics.get("test_dice")
        )
        if epoch is not None and dice is not None:
            try:
                scored = out_dir / (
                    f"epoch{int(epoch):02d}_dice{float(dice):.4f}.ckpt"
                )
            except Exception:
                scored = out_dir / f"{stem}.ckpt"
        elif dice is not None:
            try:
                scored = out_dir / f"dice{float(dice):.4f}.ckpt"
            except Exception:
                scored = out_dir / f"{stem}.ckpt"
    if scored is None:
        scored = out_dir / f"{stem}.ckpt"
    if Path(ckpt_src).resolve() != scored.resolve():
        shutil.copy2(ckpt_src, scored)
    paths["scored"] = str(scored)

    (out_dir / "RUN_DIR.txt").write_text(
        str(run_dir.resolve()) + "\n", encoding="utf-8"
    )
    meta = {
        "published_at": datetime.now().isoformat(timespec="seconds"),
        "stem": stem,
        "dataset": dataset,
        "experiment_name": experiment_name,
        "model_name": model_name,
        "source_ckpt": str(ckpt_src),
        "run_dir": str(run_dir),
        "metrics": metrics or {},
        "paths": paths,
    }
    (out_dir / "publish_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log_src = run_dir / "logs" / "train.log"
    if log_src.is_file():
        shutil.copy2(log_src, out_dir / "log.txt")
    return paths


def _git(cmd: List[str], cwd: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", *cmd], cwd=str(cwd), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return None


def snapshot_code(
    run_dir: Path,
    *,
    repo_root: Optional[Path] = None,
    paths: Sequence[str] = DEFAULT_SNAPSHOT_PATHS,
) -> Dict[str, Any]:
    """Copy key sources + record git identity for this attempt."""
    root = Path(repo_root) if repo_root else Path.cwd()
    snap = run_dir / "code_snapshot"
    snap.mkdir(parents=True, exist_ok=True)

    copied: List[str] = []
    missing: List[str] = []
    for rel in paths:
        src = root / rel
        if not src.exists():
            missing.append(rel)
            continue
        dst = snap / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(
                src,
                dst,
                ignore=shutil.ignore_patterns(
                    "__pycache__", "*.pyc", ".pytest_cache", "runs", "*.ckpt"
                ),
            )
        else:
            shutil.copy2(src, dst)
        copied.append(rel)

    head = _git(["rev-parse", "HEAD"], root)
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root)
    status = _git(["status", "--porcelain"], root) or ""
    dirty = bool(status.strip())
    diff = _git(["diff", "HEAD"], root) or ""
    # also untracked names only (not full content)
    untracked = _git(["ls-files", "--others", "--exclude-standard"], root) or ""

    if diff:
        (run_dir / "git_diff.patch").write_text(diff, encoding="utf-8")
    if status:
        (run_dir / "git_status.txt").write_text(status + "\n", encoding="utf-8")

    version = {
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "git_head": head,
        "git_branch": branch,
        "git_dirty": dirty,
        "snapshot_paths": copied,
        "missing_paths": missing,
        "untracked_files": [u for u in untracked.splitlines() if u][:200],
        "diff_patch": "git_diff.patch" if diff else None,
        "note": (
            "Restore by copying code_snapshot/* back to repo root, "
            "or checkout git_head and apply git_diff.patch if dirty."
        ),
    }
    (run_dir / "code_version.json").write_text(
        json.dumps(version, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if head:
        (run_dir / "GIT_HEAD.txt").write_text(head + "\n", encoding="utf-8")
    return version


def ensure_condition_readme(
    condition: str,
    *,
    repo_root: Optional[Path] = None,
    description: Optional[str] = None,
    data_ref: Optional[Dict[str, Any]] = None,
) -> Path:
    cdir = condition_dir(condition, repo_root)
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "runs").mkdir(parents=True, exist_ok=True)

    readme = cdir / "README.md"
    if not readme.exists():
        desc = description or f"Experiment condition: `{condition}`."
        readme.write_text(
            f"# Condition: `{condition}`\n\n{desc}\n\n"
            f"Runs live in `runs/`.\n"
            f"Each run freezes code under `code_snapshot/` + `code_version.json`.\n",
            encoding="utf-8",
        )

    if data_ref is not None:
        (cdir / "data_ref.json").write_text(
            json.dumps(data_ref, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    elif not (cdir / "data_ref.json").exists():
        (cdir / "data_ref.json").write_text("{}\n", encoding="utf-8")
    return cdir


def create_run_dir(
    experiment_name: str,
    *,
    condition: Optional[str] = None,
    batch_size: Any = None,
    lr: Any = None,
    extra: Optional[str] = None,
    config_src: Optional[str] = None,
    meta: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Path] = None,
    snapshot: bool = True,
    data_ref: Optional[Dict[str, Any]] = None,
    description: Optional[str] = None,
    runs_root: Optional[str] = None,
) -> Path:
    """Create condition-scoped run dir, snapshot code, update registry.

    ``runs_root`` if provided overrides the default
    ``experiments/conditions/<condition>/runs``.
    """
    root = Path(repo_root) if repo_root else Path.cwd()
    cond = _slug(condition or experiment_name, 64)
    ensure_condition_readme(
        cond, repo_root=root, description=description, data_ref=data_ref
    )

    if runs_root:
        base = Path(runs_root)
    else:
        base = runs_root_for_condition(cond, root)
    base.mkdir(parents=True, exist_ok=True)

    name = build_run_name(
        experiment_name,
        batch_size=batch_size,
        lr=lr,
        extra=extra,
        include_lr=False,
        include_timestamp=True,
    )
    run_dir = base / name
    if run_dir.exists():
        i = 2
        while (base / f"{name}_{i}").exists():
            i += 1
        run_dir = base / f"{name}_{i}"

    for sub in ("checkpoints", "lightning_logs", "logs", "eval", "eval/vis"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    if config_src and Path(config_src).is_file():
        shutil.copy2(config_src, run_dir / "config.yaml")

    version = None
    if snapshot:
        version = snapshot_code(run_dir, repo_root=root)

    created = datetime.now().isoformat(timespec="seconds")
    payload = {
        "run_name": run_dir.name,
        "condition": cond,
        "experiment_name": experiment_name,
        "created_at": created,
        "batch_size": batch_size,
        "lr": lr,
        "cwd": str(root),
        "run_dir": str(run_dir),
        "code_head": (version or {}).get("git_head"),
        "code_dirty": (version or {}).get("git_dirty"),
    }
    if meta:
        payload.update(meta)
    (run_dir / "meta.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    info_fields: Dict[str, Any] = {
        "run": run_dir.name,
        "condition": cond,
        "experiment": experiment_name,
        "phase": payload.get("phase", "unknown"),
        "created_at": created,
        "batch_size": batch_size,
        "lr": lr,
        "config": payload.get("config_path") or config_src,
        "ckpt": payload.get("ckpt"),
        "train_csv": payload.get("train_csv_path")
        or (data_ref or {}).get("train_csv_path"),
        "test_csv": payload.get("test_csv_path")
        or (data_ref or {}).get("test_csv_path"),
        "train_root": (data_ref or {}).get("train_root_path"),
        "test_root": (data_ref or {}).get("test_root_path"),
        "git_head": (version or {}).get("git_head"),
        "git_branch": (version or {}).get("git_branch"),
        "git_dirty": (version or {}).get("git_dirty"),
        "note": description,
    }
    write_run_info(run_dir, info_fields)

    update_registry(root)
    return run_dir


def resolve_experiment_name(args, config_path: str) -> str:
    name = getattr(args, "experiment_name", None)
    if name:
        return str(name)
    return Path(config_path).stem


def resolve_condition(args, experiment_name: str) -> str:
    cond = getattr(args, "experiment_condition", None) or getattr(
        args, "condition", None
    )
    return str(cond or experiment_name)


def iter_runs(repo_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    root = Path(repo_root) if repo_root else Path.cwd()
    rows: List[Dict[str, Any]] = []
    base = conditions_root(root)
    if not base.exists():
        return rows
    for cdir in sorted(base.iterdir()):
        if not cdir.is_dir():
            continue
        runs = cdir / "runs"
        if not runs.is_dir():
            continue
        for rdir in sorted(runs.iterdir()):
            if not rdir.is_dir():
                continue
            meta_path = rdir / "meta.json"
            meta: Dict[str, Any] = {}
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            summary = {}
            for cand in ("train_summary.json", "eval/metrics.json"):
                p = rdir / cand
                if p.is_file():
                    try:
                        summary[cand] = json.loads(p.read_text(encoding="utf-8"))
                    except Exception:
                        pass
            rows.append(
                {
                    "condition": cdir.name,
                    "run_name": rdir.name,
                    "run_dir": str(rdir),
                    "meta": meta,
                    "has_checkpoint": any((rdir / "checkpoints").glob("*.ckpt")),
                    "has_code_snapshot": (rdir / "code_snapshot").is_dir(),
                    "summaries": summary,
                }
            )
    return rows


def update_registry(repo_root: Optional[Path] = None) -> Path:
    """Rewrite experiments/REGISTRY.json and REGISTRY.md."""
    root = Path(repo_root) if repo_root else Path.cwd()
    exp = root / "experiments"
    exp.mkdir(parents=True, exist_ok=True)
    rows = iter_runs(root)
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "n_runs": len(rows),
        "conditions": sorted({r["condition"] for r in rows}),
        "runs": rows,
    }
    json_path = exp / "REGISTRY.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Experiment Registry",
        "",
        f"Updated: {payload['updated_at']}  ",
        f"Runs: **{payload['n_runs']}**  ",
        f"Conditions: {', '.join(f'`{c}`' for c in payload['conditions']) or '(none)'}",
        "",
        "| condition | run | ckpt | code snapshot | path |",
        "|-----------|-----|:----:|:-------------:|------|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['condition']}` | `{r['run_name']}` | "
            f"{'yes' if r['has_checkpoint'] else ''} | "
            f"{'yes' if r['has_code_snapshot'] else ''} | "
            f"`{r['run_dir']}` |"
        )
    lines.append("")
    md_path = exp / "REGISTRY.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path
