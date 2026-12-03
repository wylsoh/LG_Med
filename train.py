"""Train LanGuideMedSeg (upstream-simple + light run folder).

Upstream: https://github.com/Junelin2333/LanGuideMedSeg-MICCAI2023
Extras kept (only if clearly useful):
  - outputs/runs/<MMDD_HHMM>_<abbr>/ with INFO.txt
  - checkpoint name includes val dice: epochXX_dice0.xxxx.ckpt
  - TensorBoard via Lightning ``logger=True`` (same as upstream)
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
import torch.multiprocessing
from torch.utils.data import DataLoader

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

import utils.config as config
from engine.wrapper import LanGuideMedSegWrapper
from utils.dataset import QaTa
from utils.experiment import (
    abbreviate_name,
    build_ckpt_stem,
    create_run_dir,
    is_verbose_ckpt_stem,
    resolve_experiment_name,
    write_run_info,
)

torch.multiprocessing.set_sharing_strategy("file_system")


def get_parser():
    parser = argparse.ArgumentParser(
        description="Language-guide Medical Image Segmentation"
    )
    parser.add_argument(
        "--config", default="./config/training.yaml", type=str, help="config file"
    )
    parser.add_argument(
        "--exp_name",
        default=None,
        type=str,
        help="short experiment name (folder stem); default: config file stem",
    )
    parser.add_argument(
        "--log_val_images",
        dest="log_val_images",
        action="store_true",
        help="log upright val Input|GT|Pred|overlay to TensorBoard (default: on)",
    )
    parser.add_argument(
        "--no_log_val_images",
        dest="log_val_images",
        action="store_false",
        help="disable TensorBoard val segmentation panels",
    )
    parser.set_defaults(log_val_images=None)  # None → keep yaml / default True
    parser.add_argument(
        "--val_vis_num",
        default=None,
        type=int,
        help="how many val samples in each TB panel (default: yaml or 4)",
    )
    parser.add_argument(
        "--train_data_pct",
        default=None,
        type=int,
        help="percent of post-split train rows to use (25/50/100); default: yaml or 100",
    )
    parser.add_argument(
        "--subset_seed",
        default=None,
        type=int,
        help="RNG seed for train subset (default: yaml or 42)",
    )
    parser.add_argument(
        "--train_csv",
        default=None,
        type=str,
        help="override DATA.train_csv_path",
    )
    parser.add_argument(
        "--test_csv",
        default=None,
        type=str,
        help="override DATA.test_csv_path",
    )
    args = parser.parse_args()
    assert args.config is not None
    cfg = config.load_cfg_from_cfg_file(args.config)
    cfg._config_path = args.config
    if args.exp_name:
        cfg.experiment_name = args.exp_name
    # CLI wins over yaml; default ON if neither says otherwise
    if args.log_val_images is not None:
        cfg.log_val_images = bool(args.log_val_images)
    elif not hasattr(cfg, "log_val_images") or cfg.log_val_images is None:
        cfg.log_val_images = True
    if args.val_vis_num is not None:
        cfg.val_vis_num = args.val_vis_num
    elif not hasattr(cfg, "val_vis_num"):
        cfg.val_vis_num = 4
    if args.train_csv:
        cfg.train_csv_path = args.train_csv
    if args.test_csv:
        cfg.test_csv_path = args.test_csv
    if args.train_data_pct is not None:
        cfg.train_data_pct = int(args.train_data_pct)
    elif not hasattr(cfg, "train_data_pct") or cfg.train_data_pct is None:
        cfg.train_data_pct = 100
    if args.subset_seed is not None:
        cfg.subset_seed = int(args.subset_seed)
    elif not hasattr(cfg, "subset_seed") or cfg.subset_seed is None:
        cfg.subset_seed = 42
    return cfg


if __name__ == "__main__":
    args = get_parser()
    print("cuda:", torch.cuda.is_available())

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
        f"(n={getattr(args, 'val_vis_num', 4)}; upright CXR+GT+Pred)"
    )
    print(
        f"[exp] train_data_pct={getattr(args, 'train_data_pct', 100)} "
        f"subset_seed={getattr(args, 'subset_seed', 42)}"
    )

    text_slots = bool(getattr(args, "text_slots", False))
    dataset_variant = str(getattr(args, "dataset_variant", "full") or "full").lower()
    if dataset_variant in ("crop", "crop_swap", "instance_crop"):
        from utils.dataset_crop import QaTaCrop

        swap_prob = float(getattr(args, "crop_swap_prob", 0.0) or 0.0)
        if dataset_variant == "crop_swap" and swap_prob <= 0:
            swap_prob = 0.35
        print(
            f"[exp] dataset_variant=crop train_crops swap_prob={swap_prob} "
            f"(val stays full-image QaTa)",
            flush=True,
        )
        ds_train = QaTaCrop(
            csv_path=args.train_csv_path,
            root_path=args.train_root_path,
            tokenizer=args.bert_type,
            image_size=args.image_size,
            mode="train",
            train_data_pct=getattr(args, "train_data_pct", 100),
            subset_seed=getattr(args, "subset_seed", 42),
            swap_prob=swap_prob,
            seed=getattr(args, "subset_seed", 42),
        )
    else:
        ds_train = QaTa(
            csv_path=args.train_csv_path,
            root_path=args.train_root_path,
            tokenizer=args.bert_type,
            image_size=args.image_size,
            mode="train",
            train_data_pct=getattr(args, "train_data_pct", 100),
            subset_seed=getattr(args, "subset_seed", 42),
            text_slots=text_slots,
        )
    # Always validate on full images so early-stopping tracks whole-image Dice.
    ds_valid = QaTa(
        csv_path=args.train_csv_path,
        root_path=args.train_root_path,
        tokenizer=args.bert_type,
        image_size=args.image_size,
        mode="valid",
        train_data_pct=100,
        subset_seed=getattr(args, "subset_seed", 42),
        text_slots=text_slots,
    )
    write_run_info(
        run_dir,
        {
            "n_train": len(ds_train),
            "n_valid": len(ds_valid),
        },
    )
    print(f"[exp] n_train={len(ds_train)} n_valid={len(ds_valid)}")
    # Crop dataset rebuilds/loads an index per worker — keep workers modest.
    nw_train = int(args.train_batch_size)
    nw_valid = int(args.valid_batch_size)
    if dataset_variant in ("crop", "crop_swap", "instance_crop"):
        nw_train = min(8, nw_train)
        nw_valid = min(4, nw_valid)
    dl_train = DataLoader(
        ds_train,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=nw_train,
    )
    dl_valid = DataLoader(
        ds_valid,
        batch_size=args.valid_batch_size,
        shuffle=False,
        num_workers=nw_valid,
    )

    model = LanGuideMedSegWrapper(args)

    init_ckpt = getattr(args, "init_ckpt", None) or getattr(args, "pretrained_ckpt", None)
    if init_ckpt:
        ckpt_path = Path(str(init_ckpt))
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"init_ckpt not found: {ckpt_path}")
        print(f"[exp] load init_ckpt={ckpt_path}", flush=True)
        blob = torch.load(str(ckpt_path), map_location="cpu")
        state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(
            f"[exp] init_ckpt loaded (missing={len(missing)} unexpected={len(unexpected)})",
            flush=True,
        )
        # re-apply freeze after load
        if bool(getattr(args, "freeze_backbone", False)):
            model._freeze_backbone()

    # Include dice in filename for quick eyeballing (better than bare medseg.ckpt).
    model_ckpt = ModelCheckpoint(
        dirpath=args.model_save_path,
        filename="epoch{epoch:02d}_dice{val_dice:.4f}",
        monitor="val_loss",
        save_top_k=1,
        mode="min",
        verbose=True,
        auto_insert_metric_name=False,
    )
    early_stopping = EarlyStopping(
        monitor="val_loss", patience=args.patience, mode="min"
    )

    # Same as upstream: Lightning default logger → TensorBoard under default_root_dir.
    trainer = pl.Trainer(
        logger=True,
        min_epochs=args.min_epochs,
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices=args.device,
        callbacks=[model_ckpt, early_stopping],
        enable_progress_bar=False,
        default_root_dir=str(run_dir),
    )

    print("start training")
    trainer.fit(model, dl_train, dl_valid)
    print("done training")

    best = getattr(model_ckpt, "best_model_path", "") or ""
    if best and Path(best).is_file():
        best_link = run_dir / "checkpoints" / "best.ckpt"
        if Path(best).resolve() != best_link.resolve():
            if best_link.exists() or best_link.is_symlink():
                best_link.unlink()
            best_link.symlink_to(Path(best).name)
        # convenience symlink into save_model/ (no second full copy; disk-safe for parallel runs)
        save_root = Path("./save_model")
        save_root.mkdir(exist_ok=True)
        dice_tag = Path(best).stem  # epochXX_dice0.xxxx
        named = save_root / f"{ckpt_stem}_{dice_tag}.ckpt"
        if named.exists() or named.is_symlink():
            named.unlink()
        named.symlink_to(Path(best).resolve())
        alias = save_root / f"{ckpt_stem}_best.ckpt"
        if alias.exists() or alias.is_symlink():
            alias.unlink()
        alias.symlink_to(named.name)
        write_run_info(
            run_dir,
            {
                "best_ckpt": str(best),
                "save_model_copy": str(named),
            },
        )
        print(f"[exp] best = {best}")
        print(f"[exp] also = {named}")
    print(f"[exp] artifacts under {run_dir}")
    print(f"[exp] TensorBoard: tensorboard --logdir {run_dir}/lightning_logs --port 6006")
