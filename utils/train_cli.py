"""CLI parsing and dataset/loader helpers for train.py."""

from __future__ import annotations

import argparse
from typing import Any, Tuple

from torch.utils.data import DataLoader

import utils.config as config
from utils.dataset import QaTa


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
    parser.add_argument(
        "--train_batch_size",
        default=None,
        type=int,
        help="override TRAIN.train_batch_size (e.g. 16 to match legacy remote)",
    )
    # SpaLex overrides (avoid near-duplicate YAMLs for ablations)
    parser.add_argument("--spalex_lexicon_path", default=None, type=str)
    parser.add_argument("--spalex_spatial_mode", default=None, type=str,
                        help="spatial | global (global = ProLearn-lite global pooling)")
    parser.add_argument("--spalex_use_lexicon", default=None, type=int, choices=[0, 1])
    parser.add_argument("--spalex_learnable_lexicon", default=None, type=int, choices=[0, 1])
    parser.add_argument("--spalex_tau", default=None, type=float)
    parser.add_argument("--spalex_distill", default=None, type=int, choices=[0, 1])
    parser.add_argument("--spalex_cotrain_teacher", default=None, type=int, choices=[0, 1])
    parser.add_argument("--spalex_freeze_seg", default=None, type=int, choices=[0, 1])
    # General overrides (avoid copying YAMLs for small tests)
    parser.add_argument("--lr", default=None, type=float)
    parser.add_argument("--max_epochs", default=None, type=int)
    parser.add_argument("--min_epochs", default=None, type=int)
    parser.add_argument("--patience", default=None, type=int)
    parser.add_argument("--init_ckpt", default=None, type=str)
    parser.add_argument("--monitor", default=None, type=str)
    parser.add_argument("--monitor_mode", default=None, type=str)
    parser.add_argument("--loc_con_gate", default=None, type=int, choices=[0, 1])
    parser.add_argument("--loc_gate_off", default=None, type=int, choices=[0, 1])
    parser.add_argument("--loc_con_weight", default=None, type=float)
    parser.add_argument("--loc_gate_weight", default=None, type=float)
    parser.add_argument("--loc_vis_weight", default=None, type=float)
    parser.add_argument("--loc_wrong_weight", default=None, type=float)
    parser.add_argument("--loc_con_tau", default=None, type=float)
    parser.add_argument("--model_variant", default=None, type=str)
    parser.add_argument("--bound_loss_weight", default=None, type=float)
    parser.add_argument("--bound_kl_weight", default=None, type=float)
    args = parser.parse_args()
    assert args.config is not None
    cfg = config.load_cfg_from_cfg_file(args.config)
    cfg._config_path = args.config
    if args.exp_name:
        cfg.experiment_name = args.exp_name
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
    if args.train_batch_size is not None:
        cfg.train_batch_size = int(args.train_batch_size)
    for _k in (
        "spalex_lexicon_path",
        "spalex_spatial_mode",
        "spalex_use_lexicon",
        "spalex_learnable_lexicon",
        "spalex_tau",
        "spalex_distill",
        "spalex_cotrain_teacher",
        "spalex_freeze_seg",
    ):
        _v = getattr(args, _k, None)
        if _v is not None:
            setattr(cfg, _k, bool(_v) if _k.startswith(("spalex_use", "spalex_learnable", "spalex_distill", "spalex_cotrain", "spalex_freeze")) else _v)
    for _k in (
        "lr",
        "max_epochs",
        "min_epochs",
        "patience",
        "init_ckpt",
        "monitor",
        "monitor_mode",
        "loc_con_gate",
        "loc_gate_off",
        "loc_con_weight",
        "loc_gate_weight",
        "loc_vis_weight",
        "loc_wrong_weight",
        "loc_con_tau",
        "model_variant",
        "bound_loss_weight",
        "bound_kl_weight",
    ):
        _v = getattr(args, _k, None)
        if _v is not None:
            setattr(cfg, _k, bool(_v) if _k in ("loc_con_gate", "loc_gate_off") else _v)
    if args.train_data_pct is not None:
        cfg.train_data_pct = int(args.train_data_pct)
    elif not hasattr(cfg, "train_data_pct") or cfg.train_data_pct is None:
        cfg.train_data_pct = 100
    if args.subset_seed is not None:
        cfg.subset_seed = int(args.subset_seed)
    elif not hasattr(cfg, "subset_seed") or cfg.subset_seed is None:
        cfg.subset_seed = 42
    return cfg


def _prompt_kwargs(args: Any) -> dict:
    fam = getattr(args, "prompt_families", None)
    if fam is None:
        fam = getattr(args, "prompt_family", None)
    return dict(
        text_slots=bool(getattr(args, "text_slots", False)),
        neg_sample_ratio=float(getattr(args, "neg_sample_ratio", 0.0) or 0.0),
        neg_prompt=getattr(args, "neg_prompt", None),
        neg_prompts=getattr(args, "neg_prompts", None),
        prompt_families=fam,
        text_max_length=int(getattr(args, "text_max_length", 24) or 24),
    )


def full_train_ds(args: Any):
    med = QaTa(
        csv_path=args.train_csv_path,
        root_path=args.train_root_path,
        tokenizer=args.bert_type,
        image_size=args.image_size,
        mode="train",
        train_data_pct=getattr(args, "train_data_pct", 100),
        subset_seed=getattr(args, "subset_seed", 42),
        **_prompt_kwargs(args),
    )
    mix_ratio = float(getattr(args, "refer_mix_ratio", 0.0) or 0.0)
    manifest = getattr(args, "refer_manifest", None) or getattr(
        args, "refer_manifest_path", None
    )
    if mix_ratio <= 0.0 or not manifest:
        return med
    from utils.dataset_mix import MixedReferQaTa, ReferManifest

    refer = ReferManifest(
        manifest_path=str(manifest),
        tokenizer=args.bert_type,
        image_size=args.image_size,
        text_max_length=int(getattr(args, "text_max_length", 24) or 24),
        mode="train",
    )
    print(
        f"[exp] refer mix_ratio={mix_ratio:.3f} manifest={manifest} "
        f"n_refer={len(refer)} natural_loss_weight="
        f"{float(getattr(args, 'natural_loss_weight', 1.0) or 1.0)}",
        flush=True,
    )
    return MixedReferQaTa(
        medical=med,
        refer=refer,
        mix_ratio=mix_ratio,
        mix_seed=int(getattr(args, "subset_seed", 42) or 42),
        natural_loss_weight=float(getattr(args, "natural_loss_weight", 1.0) or 1.0),
    )


def crop_train_ds(args: Any, swap_prob: float):
    from utils.dataset_crop import QaTaCrop

    print(
        f"[exp] dataset_variant=crop train_crops swap_prob={swap_prob} "
        f"(val stays full-image QaTa)",
        flush=True,
    )
    return QaTaCrop(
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


def valid_ds(args: Any):
    # Val: same prompt families as train, but never negatives
    kw = _prompt_kwargs(args)
    kw["neg_sample_ratio"] = 0.0
    return QaTa(
        csv_path=args.train_csv_path,
        root_path=args.train_root_path,
        tokenizer=args.bert_type,
        image_size=args.image_size,
        mode="valid",
        train_data_pct=100,
        subset_seed=getattr(args, "subset_seed", 42),
        **kw,
    )


def make_loaders(
    args: Any, ds_train, ds_valid, *, crop_workers: bool = False
) -> Tuple[DataLoader, DataLoader]:
    # Cap workers so multi-job GPU parallel does not fork 32+ procs per train.
    nw_train = min(8, int(args.train_batch_size))
    nw_valid = min(4, int(args.valid_batch_size))
    if crop_workers:
        nw_train = min(4, nw_train)
        nw_valid = min(2, nw_valid)
    return (
        DataLoader(
            ds_train,
            batch_size=args.train_batch_size,
            shuffle=True,
            num_workers=nw_train,
            pin_memory=True,
            persistent_workers=nw_train > 0,
        ),
        DataLoader(
            ds_valid,
            batch_size=args.valid_batch_size,
            shuffle=False,
            num_workers=nw_valid,
            pin_memory=True,
            persistent_workers=nw_valid > 0,
        ),
    )
