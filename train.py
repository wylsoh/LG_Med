import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.multiprocessing
from torch.utils.data import DataLoader

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger

import utils.config as config
from engine.wrapper import LanGuideMedSegWrapper
from utils.dataset import QaTa
from utils.experiment import (
    abbreviate_name,
    build_ckpt_stem,
    create_run_dir,
    is_verbose_ckpt_stem,
    publish_run_model,
    resolve_condition,
    resolve_experiment_name,
    write_run_info,
)

torch.multiprocessing.set_sharing_strategy("file_system")


def get_parser():
    parser = argparse.ArgumentParser(
        description="Language-guide Medical Image Segmentation"
    )
    parser.add_argument(
        "--config",
        default="./config/training.yaml",
        type=str,
        help="config file",
    )
    parser.add_argument(
        "--exp_name",
        default=None,
        type=str,
        help="override experiment_name (used in run folder name)",
    )
    parser.add_argument(
        "--condition",
        default=None,
        type=str,
        help="experiment condition bucket (folder under experiments/conditions/)",
    )
    parser.add_argument(
        "--runs_root",
        default=None,
        type=str,
        help="override runs root (default: experiments/conditions/<condition>/runs)",
    )
    args = parser.parse_args()
    assert args.config is not None
    cfg = config.load_cfg_from_cfg_file(args.config)
    cfg._config_path = args.config
    if args.exp_name:
        cfg.experiment_name = args.exp_name
    if args.condition:
        cfg.experiment_condition = args.condition
    if args.runs_root:
        cfg.runs_root = args.runs_root
    return cfg


def _dump_train_summary(run_dir: Path, model, trainer, model_ckpt: ModelCheckpoint):
    summary = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "best_model_path": getattr(model_ckpt, "best_model_path", None),
        "best_model_score": None,
        "current_epoch": int(getattr(trainer, "current_epoch", -1)),
    }
    try:
        score = model_ckpt.best_model_score
        if score is not None:
            summary["best_model_score"] = float(score)
    except Exception:
        pass
    try:
        hist = model.get_history()
        if hist is not None and len(hist):
            summary["history_csv"] = str(run_dir / "metrics_history.csv")
            hist.to_csv(run_dir / "metrics_history.csv", index=False)
            # last row snapshot
            summary["last_epoch"] = hist.iloc[-1].to_dict()
            if "val_dice" in hist.columns:
                best_idx = hist["val_dice"].astype(float).idxmax()
                summary["best_val_dice_row"] = hist.loc[best_idx].to_dict()
    except Exception as exc:  # noqa: BLE001
        summary["history_error"] = str(exc)

    (run_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


if __name__ == "__main__":
    args = get_parser()
    print("cuda:", torch.cuda.is_available())

    if not hasattr(args, "lr"):
        args.lr = 0.0003
    if hasattr(args, "TRAIN") and isinstance(args.TRAIN, dict) and "lr" in args.TRAIN:
        args.lr = args.TRAIN["lr"]

    exp_name = resolve_experiment_name(args, args._config_path)
    condition = resolve_condition(args, exp_name)
    runs_root = getattr(args, "runs_root", None)
    run_dir = create_run_dir(
        exp_name,
        condition=condition,
        batch_size=getattr(args, "train_batch_size", None),
        lr=getattr(args, "lr", None),
        config_src=args._config_path,
        runs_root=runs_root,
        data_ref={
            "train_csv_path": args.train_csv_path,
            "test_csv_path": getattr(args, "test_csv_path", None),
            "train_root_path": getattr(args, "train_root_path", None),
            "test_root_path": getattr(args, "test_root_path", None),
        },
        description=f"Training condition `{condition}` (experiment_name={exp_name}).",
        meta={
            "phase": "train",
            "config_path": args._config_path,
            "train_csv_path": args.train_csv_path,
            "test_csv_path": getattr(args, "test_csv_path", None),
            "model_save_filename": getattr(args, "model_save_filename", "medseg"),
            "cmdline": " ".join(sys.argv),
        },
    )
    args.run_dir = str(run_dir)
    args.model_save_path = str(run_dir / "checkpoints")
    dataset_tag = getattr(args, "dataset_tag", None) or "QaTa"
    method_tag = abbreviate_name(getattr(args, "method_tag", None) or "lg")
    ckpt_stem = getattr(args, "model_save_filename", None)
    # Always prefer short abbreviated stems (no timestamp / lr / long phrases).
    if is_verbose_ckpt_stem(ckpt_stem or ""):
        ckpt_stem = build_ckpt_stem(experiment_name=exp_name)
    else:
        ckpt_stem = abbreviate_name(ckpt_stem or exp_name)
    args.model_save_filename = ckpt_stem
    # keep meta.json + INFO.txt in sync with final naming / hparams
    try:
        meta_path = run_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.update(
            {
                "ckpt_stem": ckpt_stem,
                "dataset_tag": dataset_tag,
                "method_tag": method_tag,
                "model_save_filename": ckpt_stem,
            }
        )
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass
    write_run_info(
        run_dir,
        {
            "phase": "train",
            "dataset": dataset_tag,
            "method": method_tag,
            "ckpt_stem": ckpt_stem,
            "batch_size": getattr(args, "train_batch_size", None),
            "lr": getattr(args, "lr", None),
            "image_size": getattr(args, "image_size", None),
            "train_csv": getattr(args, "train_csv_path", None),
            "test_csv": getattr(args, "test_csv_path", None),
            "train_root": getattr(args, "train_root_path", None),
            "test_root": getattr(args, "test_root_path", None),
            "config": getattr(args, "_config_path", None),
        },
    )
    print(f"[exp] run_dir = {run_dir}")
    print(f"[exp] ckpt_stem = {ckpt_stem}")
    print(f"[exp] INFO.txt = {run_dir / 'INFO.txt'}")

    # mirror stdout/stderr into run log while still printing to console
    log_path = run_dir / "logs" / "train.log"

    class _Tee:
        def __init__(self, stream, path):
            self.stream = stream
            self.file = open(path, "a", encoding="utf-8")

        def write(self, data):
            self.stream.write(data)
            self.file.write(data)
            self.file.flush()

        def flush(self):
            self.stream.flush()
            self.file.flush()

    sys.stdout = _Tee(sys.stdout, log_path)
    sys.stderr = _Tee(sys.stderr, log_path)

    ds_train = QaTa(
        csv_path=args.train_csv_path,
        root_path=args.train_root_path,
        tokenizer=args.bert_type,
        image_size=args.image_size,
        mode="train",
    )
    ds_valid = QaTa(
        csv_path=args.train_csv_path,
        root_path=args.train_root_path,
        tokenizer=args.bert_type,
        image_size=args.image_size,
        mode="valid",
    )

    dl_train = DataLoader(
        ds_train,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.train_batch_size,
    )
    dl_valid = DataLoader(
        ds_valid,
        batch_size=args.valid_batch_size,
        shuffle=False,
        num_workers=args.valid_batch_size,
    )

    model = LanGuideMedSegWrapper(args)

    # SSL4MIS-like short name: epoch + dice only (hparams live in config/meta).
    ckpt_filename = "epoch{epoch:02d}_dice{val_dice:.4f}"
    model_ckpt = ModelCheckpoint(
        dirpath=args.model_save_path,
        filename=ckpt_filename,
        monitor="val_loss",
        save_top_k=1,
        mode="min",
        verbose=True,
        auto_insert_metric_name=False,
    )
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=args.patience,
        mode="min",
    )

    tb_logger = TensorBoardLogger(
        save_dir=str(run_dir / "lightning_logs"),
        name="tb",
        version="",
    )
    csv_logger = CSVLogger(
        save_dir=str(run_dir / "lightning_logs"),
        name="csv",
        version="",
    )

    trainer = pl.Trainer(
        logger=[tb_logger, csv_logger],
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

    _dump_train_summary(run_dir, model, trainer, model_ckpt)

    # convenience pointers: best.ckpt + SSL4MIS-style {model}_best_model.ckpt
    best = getattr(model_ckpt, "best_model_path", "") or ""
    if best and Path(best).is_file():
        ckpt_dir = run_dir / "checkpoints"
        aliases = [
            ckpt_dir / "best.ckpt",
            ckpt_dir / "best_model.ckpt",
            ckpt_dir / f"{ckpt_stem}_best.ckpt",
        ]
        for latest in aliases:
            try:
                if Path(best).resolve() != latest.resolve():
                    shutil.copy2(best, latest)
            except Exception:
                pass
        (run_dir / "BEST_CKPT.txt").write_text(best + "\n", encoding="utf-8")

        pub_metrics = {}
        try:
            score = model_ckpt.best_model_score
            if score is not None:
                pub_metrics["best_val_loss"] = float(score)
        except Exception:
            pass
        try:
            hist = model.get_history()
            if hist is not None and len(hist) and "val_dice" in hist.columns:
                # row at best val_loss if available, else best val_dice
                if "val_loss" in hist.columns:
                    idx = hist["val_loss"].astype(float).idxmin()
                else:
                    idx = hist["val_dice"].astype(float).idxmax()
                row = hist.loc[idx]
                pub_metrics["epoch"] = int(row.get("epoch", -1))
                pub_metrics["val_dice"] = float(row["val_dice"])
                if "val_loss" in row:
                    pub_metrics["val_loss"] = float(row["val_loss"])
                if "val_MIoU" in row:
                    pub_metrics["val_MIoU"] = float(row["val_MIoU"])
                if "val_acc" in row:
                    pub_metrics["val_acc"] = float(row["val_acc"])
        except Exception:
            pass

        published = publish_run_model(
            run_dir,
            ckpt_src=Path(best),
            stem=ckpt_stem,
            dataset=dataset_tag,
            experiment_name=exp_name,
            model_name=method_tag,
            metrics=pub_metrics,
        )
        (run_dir / "PUBLISHED_MODELS.json").write_text(
            json.dumps(published, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[exp] published weights: {published}")
    print(f"[exp] artifacts saved under {run_dir}")
