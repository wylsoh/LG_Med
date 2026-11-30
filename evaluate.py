import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl

from engine.wrapper import LanGuideMedSegWrapper
from utils.dataset import QaTa
from utils.visualize import save_eval_visuals
from utils.experiment import (
    create_run_dir,
    resolve_condition,
    resolve_experiment_name,
    write_run_info,
)
import utils.config as config


def get_parser():
    parser = argparse.ArgumentParser(
        description="Language-guide Medical Image Segmentation"
    )
    parser.add_argument("--config", default="./config/training.yaml", type=str)
    parser.add_argument(
        "--ckpt",
        default=None,
        type=str,
        help="checkpoint path (prefer run checkpoints/*_best_model.ckpt or save_model/MANIFEST.md names)",
    )
    parser.add_argument("--save_vis", dest="save_vis", action="store_true")
    parser.add_argument("--no_save_vis", dest="save_vis", action="store_false")
    parser.set_defaults(save_vis=True)
    parser.add_argument(
        "--vis_dir",
        default=None,
        type=str,
        help="override vis dir (default: <run_dir>/eval/vis)",
    )
    parser.add_argument("--vis_num", default=-1, type=int)
    parser.add_argument(
        "--run_dir",
        default=None,
        type=str,
        help="existing training run dir; eval outputs go to <run_dir>/eval/",
    )
    parser.add_argument(
        "--exp_name",
        default=None,
        type=str,
        help="if --run_dir not set, create a new eval run under the condition bucket",
    )
    parser.add_argument(
        "--condition",
        default=None,
        type=str,
        help="condition bucket under experiments/conditions/",
    )
    parser.add_argument("--runs_root", default=None, type=str)

    args = parser.parse_args()
    assert args.config is not None
    cfg = config.load_cfg_from_cfg_file(args.config)
    cfg._config_path = args.config
    cfg.ckpt = args.ckpt
    cfg.save_vis = args.save_vis
    cfg.vis_dir = args.vis_dir
    cfg.vis_num = args.vis_num
    cfg.run_dir = args.run_dir
    if args.exp_name:
        cfg.experiment_name = args.exp_name
    if args.condition:
        cfg.experiment_condition = args.condition
    if args.runs_root:
        cfg.runs_root = args.runs_root
    return cfg


def _image_paths(ds, idx, image_size):
    name = ds.image_list[idx]
    stem = os.path.splitext(name.replace("mask_", "", 1))[0]
    image_path = os.path.join(ds.root_path, "Images", name.replace("mask_", "", 1))
    gt_path = os.path.join(ds.root_path, "GTs", name)
    caption = ds.caption_list[idx] if hasattr(ds, "caption_list") else None
    return image_path, gt_path, stem, caption, image_size


@torch.no_grad()
def save_visualizations(model, ds, dl, vis_dir, vis_num, image_size, device):
    os.makedirs(vis_dir, exist_ok=True)
    model.eval()
    saved = 0
    sample_idx = 0

    for batch in dl:
        x, y = batch
        if isinstance(x, (list, tuple)):
            image, text = x
            image = image.to(device)
            text = {k: v.to(device) for k, v in text.items()}
            x = [image, text]
        else:
            x = x.to(device)
        y = y.to(device)

        preds = model(x)
        pred_bin = (preds > 0.5).float()
        bsz = pred_bin.shape[0]

        for i in range(bsz):
            if vis_num >= 0 and saved >= vis_num:
                print(f"[vis] saved {saved} samples -> {vis_dir}")
                return saved

            image_path, _, stem, caption, size = _image_paths(
                ds, sample_idx, image_size
            )
            save_eval_visuals(
                image_path=image_path,
                gt_mask=y[i].detach().cpu().numpy(),
                pred_mask=pred_bin[i].detach().cpu().numpy(),
                out_dir=vis_dir,
                stem=stem,
                image_size=tuple(size),
                caption=caption,
            )
            saved += 1
            sample_idx += 1

        if vis_num >= 0 and saved >= vis_num:
            break

    print(f"[vis] saved {saved} samples -> {vis_dir}")
    return saved


def _resolve_run_and_ckpt(args):
    if args.run_dir:
        run_dir = Path(args.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "eval").mkdir(parents=True, exist_ok=True)
        (run_dir / "eval" / "vis").mkdir(parents=True, exist_ok=True)
    else:
        exp_name = resolve_experiment_name(args, args._config_path)
        if not str(exp_name).startswith("eval_"):
            exp_name = f"eval_{exp_name}"
        condition = resolve_condition(args, exp_name.replace("eval_", "", 1))
        run_dir = create_run_dir(
            exp_name,
            condition=condition,
            batch_size=getattr(args, "valid_batch_size", None),
            config_src=args._config_path,
            runs_root=getattr(args, "runs_root", None),
            meta={
                "phase": "eval",
                "config_path": args._config_path,
                "ckpt": args.ckpt,
            },
        )

    ckpt = args.ckpt
    if not ckpt:
        candidates = [
            run_dir / "checkpoints" / "best.ckpt",
            run_dir / "checkpoints" / f"{getattr(args, 'model_save_filename', 'medseg')}.ckpt",
            Path("./save_model/medseg.ckpt"),
        ]
        # also any single ckpt under run checkpoints
        ckpt_dir = run_dir / "checkpoints"
        if ckpt_dir.is_dir():
            ckpts = sorted(ckpt_dir.glob("*.ckpt"))
            candidates = ckpts + candidates
        for c in candidates:
            if Path(c).is_file():
                ckpt = str(c)
                break
    if not ckpt or not Path(ckpt).is_file():
        raise FileNotFoundError(
            f"checkpoint not found (ckpt={args.ckpt!r}, run_dir={run_dir})"
        )

    vis_dir = args.vis_dir or str(run_dir / "eval" / "vis")
    return run_dir, ckpt, vis_dir


if __name__ == "__main__":
    args = get_parser()
    run_dir, ckpt, vis_dir = _resolve_run_and_ckpt(args)
    write_run_info(
        run_dir,
        {
            "phase": "eval",
            "ckpt": ckpt,
            "dataset": getattr(args, "dataset_tag", None) or "QaTa",
            "method": getattr(args, "method_tag", None) or "lg",
            "batch_size": getattr(args, "valid_batch_size", None),
            "lr": getattr(args, "lr", None),
            "image_size": getattr(args, "image_size", None),
            "test_csv": getattr(args, "test_csv_path", None),
            "test_root": getattr(args, "test_root_path", None),
            "config": getattr(args, "_config_path", None),
        },
    )
    print(f"[exp] run_dir = {run_dir}")
    print(f"[exp] ckpt    = {ckpt}")

    model = LanGuideMedSegWrapper(args)
    checkpoint = torch.load(ckpt, map_location="cpu")["state_dict"]
    model.load_state_dict(checkpoint, strict=True)

    ds_test = QaTa(
        csv_path=args.test_csv_path,
        root_path=args.test_root_path,
        tokenizer=args.bert_type,
        image_size=args.image_size,
        mode="test",
    )
    dl_test = DataLoader(
        ds_test, batch_size=args.valid_batch_size, shuffle=False, num_workers=8
    )

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        default_root_dir=str(run_dir / "eval"),
        logger=False,
        enable_checkpointing=False,
    )
    model.eval()
    results = trainer.test(model, dl_test)

    metrics = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "ckpt": ckpt,
        "run_dir": str(run_dir),
        "n_test": len(ds_test),
        "test_metrics": results[0] if results else {},
    }
    metrics_path = run_dir / "eval" / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tm = results[0] if results else {}
    write_run_info(
        run_dir,
        {
            "phase": "eval",
            "ckpt": ckpt,
            "test_dice": tm.get("test_dice"),
            "test_acc": tm.get("test_acc"),
            "test_MIoU": tm.get("test_MIoU"),
            "finished_at": metrics["finished_at"],
        },
    )
    print(f"[exp] wrote {metrics_path}")

    if args.save_vis:
        device = next(model.parameters()).device
        if str(device) == "cpu" and torch.cuda.is_available():
            model = model.cuda()
            device = next(model.parameters()).device
        save_visualizations(
            model=model,
            ds=ds_test,
            dl=dl_test,
            vis_dir=vis_dir,
            vis_num=args.vis_num,
            image_size=args.image_size,
            device=device,
        )
        print(f"[exp] vis -> {vis_dir}")
