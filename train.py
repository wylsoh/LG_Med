"""Train LanGuideMedSeg (upstream-simple + light run folder).

Upstream: https://github.com/Junelin2333/LanGuideMedSeg-MICCAI2023
Extras: outputs/runs/<MMDD_HHMM>_<abbr>/, dice-in-ckpt names, TensorBoard.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.multiprocessing

from engine.wrapper import LanGuideMedSegWrapper
from utils.experiment import (
    abbreviate_name,
    build_ckpt_stem,
    create_run_dir,
    is_verbose_ckpt_stem,
    resolve_experiment_name,
    write_run_info,
)
from utils.train_cli import (
    crop_train_ds,
    full_train_ds,
    get_parser,
    make_loaders,
    valid_ds,
)
from utils.train_fit import (
    link_best,
    load_init_ckpt,
    make_ckpt_and_stop,
    make_trainer,
    run_crop_warmup,
)

torch.multiprocessing.set_sharing_strategy("file_system")


if __name__ == "__main__":
    args = get_parser()
    print("cuda:", torch.cuda.is_available())
    if torch.cuda.is_available():
        # 4090: TF32 + cudnn autotune → faster without changing protocol metrics materially
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if not hasattr(args, "lr"):
        args.lr = 0.0003

    exp_name = resolve_experiment_name(args, args._config_path)
    run_dir = create_run_dir(
        exp_name,
        batch_size=getattr(args, "train_batch_size", None),
        lr=getattr(args, "lr", None),
        config_src=args._config_path,
        meta={
            "phase": "train",
            "config_path": args._config_path,
            "train_csv_path": args.train_csv_path,
            "test_csv_path": getattr(args, "test_csv_path", None),
            "train_data_pct": getattr(args, "train_data_pct", 100),
            "subset_seed": getattr(args, "subset_seed", 42),
            "cmdline": " ".join(sys.argv),
        },
    )

    ckpt_stem = getattr(args, "model_save_filename", None)
    if is_verbose_ckpt_stem(ckpt_stem or ""):
        ckpt_stem = build_ckpt_stem(experiment_name=exp_name)
    else:
        ckpt_stem = abbreviate_name(ckpt_stem or exp_name)
    args.model_save_path = str(run_dir / "checkpoints")
    args.model_save_filename = ckpt_stem
    write_run_info(
        run_dir,
        {
            "ckpt_stem": ckpt_stem,
            "phase": "train",
            "log_val_images": getattr(args, "log_val_images", False),
            "val_vis_num": getattr(args, "val_vis_num", 4),
            "train_data_pct": getattr(args, "train_data_pct", 100),
            "subset_seed": getattr(args, "subset_seed", 42),
            "train_csv": args.train_csv_path,
            "test_csv": getattr(args, "test_csv_path", None),
        },
    )
    print(f"[exp] run_dir = {run_dir}")
    print(f"[exp] ckpt_stem = {ckpt_stem}")
    print(
        f"[exp] val TB panels: "
        f"{'ON' if getattr(args, 'log_val_images', True) else 'OFF'} "
        f"(n={getattr(args, 'val_vis_num', 4)})"
    )
    print(
        f"[exp] train_data_pct={getattr(args, 'train_data_pct', 100)} "
        f"subset_seed={getattr(args, 'subset_seed', 42)}"
    )

    dataset_variant = str(getattr(args, "dataset_variant", "full") or "full").lower()
    is_crop = dataset_variant in ("crop", "crop_swap", "instance_crop")
    crop_warmup_epochs = int(getattr(args, "crop_warmup_epochs", 0) or 0)
    freeze_backbone = bool(getattr(args, "freeze_backbone", False))
    freeze_after_warmup = bool(getattr(args, "freeze_after_warmup", False))
    swap_prob = float(getattr(args, "crop_swap_prob", 0.0) or 0.0)
    if dataset_variant == "crop_swap" and swap_prob <= 0:
        swap_prob = 0.35

    ds_valid = valid_ds(args)
    use_warmup = is_crop and crop_warmup_epochs > 0
    if use_warmup:
        print(
            f"[exp] crop two-phase: warmup {crop_warmup_epochs} full-image epochs "
            f"→ then crop (freeze_after_warmup={freeze_after_warmup})",
            flush=True,
        )
        ds_train = full_train_ds(args)
        dl_train, dl_valid = make_loaders(args, ds_train, ds_valid, crop_workers=False)
    elif is_crop:
        print("[exp] WARNING: crop from epoch 0 (no warmup).", flush=True)
        ds_train = crop_train_ds(args, swap_prob)
        dl_train, dl_valid = make_loaders(args, ds_train, ds_valid, crop_workers=True)
    else:
        ds_train = full_train_ds(args)
        dl_train, dl_valid = make_loaders(args, ds_train, ds_valid, crop_workers=False)

    write_run_info(
        run_dir,
        {
            "n_train": len(ds_train),
            "n_valid": len(ds_valid),
            "crop_warmup_epochs": crop_warmup_epochs if is_crop else 0,
        },
    )
    print(f"[exp] n_train={len(ds_train)} n_valid={len(ds_valid)}")

    if use_warmup:
        args.freeze_backbone = False
    elif is_crop and freeze_backbone:
        args.freeze_backbone = True
    model = LanGuideMedSegWrapper(args)

    init_ckpt = getattr(args, "init_ckpt", None) or getattr(args, "pretrained_ckpt", None)
    if init_ckpt:
        load_init_ckpt(model, init_ckpt, bool(getattr(args, "freeze_backbone", False)))

    monitor = str(getattr(args, "monitor", "val_loss") or "val_loss")
    monitor_mode = str(getattr(args, "monitor_mode", "min") or "min").lower()
    if monitor_mode not in ("min", "max"):
        monitor_mode = "min"
    print(f"[exp] checkpoint/earlystop monitor={monitor} mode={monitor_mode}", flush=True)

    model_ckpt, early_stopping = make_ckpt_and_stop(args, monitor, monitor_mode)
    trainer = make_trainer(args, run_dir, [model_ckpt, early_stopping])

    if use_warmup:
        dl_train, dl_valid, trainer, model_ckpt = run_crop_warmup(
            args,
            model,
            dl_train,
            dl_valid,
            ds_valid,
            run_dir,
            crop_warmup_epochs=crop_warmup_epochs,
            freeze_after_warmup=freeze_after_warmup,
            swap_prob=swap_prob,
        )

    print("start training" + (" (phase2 crop)" if use_warmup else ""))
    trainer.fit(model, dl_train, dl_valid)
    print("done training")

    best = getattr(model_ckpt, "best_model_path", "") or ""
    if best and Path(best).is_file():
        link_best(run_dir, best, ckpt_stem)
    print(f"[exp] artifacts under {run_dir}")
    print(f"[exp] TensorBoard: tensorboard --logdir {run_dir}/lightning_logs --port 6006")
