"""Trainer / checkpoint helpers for train.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Tuple

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from utils.experiment import write_run_info
from utils.train_cli import crop_train_ds, make_loaders


def make_ckpt_and_stop(args: Any, monitor: str, mode: str):
    model_ckpt = ModelCheckpoint(
        dirpath=args.model_save_path,
        filename="epoch{epoch:02d}_dice{val_dice:.4f}",
        monitor=monitor,
        save_top_k=1,
        mode=mode,
        verbose=True,
        auto_insert_metric_name=False,
    )
    early_stopping = EarlyStopping(
        monitor=monitor, patience=args.patience, mode=mode
    )
    return model_ckpt, early_stopping


def make_trainer(args: Any, run_dir: Path, callbacks) -> pl.Trainer:
    return pl.Trainer(
        logger=True,
        min_epochs=args.min_epochs,
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices=args.device,
        callbacks=list(callbacks),
        enable_progress_bar=False,
        default_root_dir=str(run_dir),
    )


def run_crop_warmup(
    args: Any,
    model,
    dl_train,
    dl_valid,
    ds_valid,
    run_dir: Path,
    *,
    crop_warmup_epochs: int,
    freeze_after_warmup: bool,
    swap_prob: float,
) -> Tuple[Any, Any, Any, ModelCheckpoint]:
    """Phase-1 full-image fit, then switch loaders to crop and return fresh trainer/ckpt."""
    warm_min = min(int(args.min_epochs), crop_warmup_epochs)
    warm_pat = min(int(args.patience), max(5, crop_warmup_epochs // 2))
    warm_ckpt = ModelCheckpoint(
        dirpath=args.model_save_path,
        filename="warmup_epoch{epoch:02d}_dice{val_dice:.4f}",
        monitor="val_loss",
        save_top_k=1,
        mode="min",
        verbose=True,
        auto_insert_metric_name=False,
    )
    warm_stop = EarlyStopping(monitor="val_loss", patience=warm_pat, mode="min")
    warm_trainer = pl.Trainer(
        logger=True,
        min_epochs=warm_min,
        max_epochs=crop_warmup_epochs,
        accelerator="gpu",
        devices=args.device,
        callbacks=[warm_ckpt, warm_stop],
        enable_progress_bar=False,
        default_root_dir=str(run_dir),
    )
    print(f"start training (phase1 full-image warmup ≤{crop_warmup_epochs} epochs)")
    warm_trainer.fit(model, dl_train, dl_valid)
    print("done warmup — switching to crop phase", flush=True)
    write_run_info(
        run_dir,
        {"warmup_best_ckpt": getattr(warm_ckpt, "best_model_path", "") or ""},
    )
    warm_best = getattr(warm_ckpt, "best_model_path", "") or ""
    if warm_best and Path(warm_best).is_file():
        blob = torch.load(warm_best, map_location="cpu")
        state = (
            blob["state_dict"]
            if isinstance(blob, dict) and "state_dict" in blob
            else blob
        )
        model.load_state_dict(state, strict=False)
        print(f"[exp] resumed crop phase from warmup best={warm_best}", flush=True)
    if freeze_after_warmup:
        model._freeze_backbone()
    ds_train = crop_train_ds(args, swap_prob)
    dl_train, dl_valid = make_loaders(args, ds_train, ds_valid, crop_workers=True)
    write_run_info(run_dir, {"n_train_crop": len(ds_train)})
    print(f"[exp] n_train_crop={len(ds_train)}")
    model_ckpt, early_stopping = make_ckpt_and_stop(args, "val_loss", "min")
    trainer = make_trainer(args, run_dir, [model_ckpt, early_stopping])
    return dl_train, dl_valid, trainer, model_ckpt


def link_best(run_dir: Path, best: str, ckpt_stem: str) -> None:
    best_link = run_dir / "checkpoints" / "best.ckpt"
    if Path(best).resolve() != best_link.resolve():
        if best_link.exists() or best_link.is_symlink():
            best_link.unlink()
        best_link.symlink_to(Path(best).name)
    save_root = Path("./save_model")
    save_root.mkdir(exist_ok=True)
    dice_tag = Path(best).stem
    named = save_root / f"{ckpt_stem}_{dice_tag}.ckpt"
    if named.exists() or named.is_symlink():
        named.unlink()
    named.symlink_to(Path(best).resolve())
    alias = save_root / f"{ckpt_stem}_best.ckpt"
    if alias.exists() or alias.is_symlink():
        alias.unlink()
    alias.symlink_to(named.name)
    write_run_info(run_dir, {"best_ckpt": str(best), "save_model_copy": str(named)})
    print(f"[exp] best = {best}")
    print(f"[exp] also = {named}")


def load_init_ckpt(model, init_ckpt: str, freeze: bool) -> None:
    ckpt_path = Path(str(init_ckpt))
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"init_ckpt not found: {ckpt_path}")
    print(f"[exp] load init_ckpt={ckpt_path}", flush=True)
    blob = torch.load(str(ckpt_path), map_location="cpu")
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model_sd = model.state_dict()
    filtered = {}
    skipped_shape = []
    for k, v in state.items():
        if k not in model_sd:
            continue
        if tuple(model_sd[k].shape) != tuple(v.shape):
            skipped_shape.append(k)
            continue
        filtered[k] = v
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(
        f"[exp] init_ckpt loaded matched={len(filtered)} "
        f"skip_shape={len(skipped_shape)} missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )
    if skipped_shape:
        print(f"[exp] init_ckpt shape-skip eg: {skipped_shape[:6]}", flush=True)
    if freeze:
        model._freeze_backbone()
