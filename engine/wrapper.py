from utils.model import LanGuideMedSeg, LanGuideMedSegStage4
from utils.model_hier import (
    LanGuideMedSegHier,
    LanGuideMedSegHierCosine,
    LanGuideMedSegHierFull,
    LanGuideMedSegHierPyramid,
)
import torch.nn.functional as F
from monai.losses import DiceCELoss
from torchmetrics import Accuracy, Dice
from torchmetrics.classification import BinaryJaccardIndex
import torch
import torch.nn as nn
import pytorch_lightning as pl
from copy import deepcopy
import pandas as pd
import sys
import numpy as np
import datetime

from engine.tb_vis import log_stage_panel, log_val_panel


class LanGuideMedSegWrapper(pl.LightningModule):

    def __init__(self, args):
        super(LanGuideMedSegWrapper, self).__init__()

        variant = str(getattr(args, "model_variant", "base") or "base").lower()
        self.model_variant = variant
        self.cosine_loss_weight = float(getattr(args, "cosine_loss_weight", 0.1) or 0.0)
        if variant in ("hier", "hierarchical"):
            self.model = LanGuideMedSegHier(
                args.bert_type, args.vision_type, args.project_dim
            )
        elif variant in ("hier_cosine", "hierarchical_cosine", "hier+cosine"):
            self.model = LanGuideMedSegHierCosine(
                args.bert_type, args.vision_type, args.project_dim
            )
        elif variant in ("hier_full", "hierarchical_full", "hier+full"):
            loc_mix = float(getattr(args, "hier_loc_mix", 0.5) or 0.5)
            self.model = LanGuideMedSegHierFull(
                args.bert_type,
                args.vision_type,
                args.project_dim,
                loc_mix=loc_mix,
            )
        elif variant in ("hier_pyramid", "hierarchical_pyramid", "hier+pyramid"):
            loc_mix = float(getattr(args, "hier_loc_mix", 0.5) or 0.5)
            self.model = LanGuideMedSegHierPyramid(
                args.bert_type,
                args.vision_type,
                args.project_dim,
                loc_mix=loc_mix,
                return_stages=True,
            )
        elif variant in ("stage4", "4stage", "guide4", "decoder4"):
            fine_sa = bool(getattr(args, "stage4_fine_self_attn", False))
            fine_scale = float(getattr(args, "stage4_fine_guide_scale_init", 0.1) or 0.1)
            self.model = LanGuideMedSegStage4(
                args.bert_type,
                args.vision_type,
                args.project_dim,
                fine_use_self_attn=fine_sa,
                fine_guide_scale_init=fine_scale,
            )
        else:
            self.model = LanGuideMedSeg(
                args.bert_type,
                args.vision_type,
                args.project_dim,
                vision_init=str(getattr(args, "vision_init", "imagenet") or "imagenet"),
                vision_init_seed=int(getattr(args, "vision_init_seed", 42) or 42),
                n_guide_decoders=int(getattr(args, "n_guide_decoders", 3) or 3),
                skip_fuse=str(getattr(args, "skip_fuse", "none") or "none"),
                disease_bias=bool(getattr(args, "disease_bias", False)),
            )
        self.lr = args.lr
        self.history = {}
        self.log_val_images = bool(getattr(args, "log_val_images", True))
        self.val_vis_num = int(getattr(args, "val_vis_num", 4) or 4)
        self.deep_sup_weights = getattr(args, "deep_sup_weights", [0.25, 0.35, 0.5])
        if isinstance(self.deep_sup_weights, str):
            self.deep_sup_weights = [
                float(x) for x in self.deep_sup_weights.split(",") if x.strip()
            ]

        self.loss_fn = DiceCELoss()
        # Exp5: same-image negative-text contrast (0 = off)
        self.text_contrast_weight = float(getattr(args, "text_contrast_weight", 0.0) or 0.0)
        self._bert_type = str(getattr(args, "bert_type", "./lib/BiomedVLP-CXR-BERT-specialized"))
        self._text_max_length = int(getattr(args, "text_max_length", 24) or 24)
        self._neg_prompts = [
            "No pneumonia or opacity.",
            "Segment pleural effusion.",
            "Segment pneumothorax.",
            "Segment cardiomegaly.",
            "No pulmonary infection.",
        ]
        self._contrast_tokenizer = None

        metrics_dict = {
            "acc": Accuracy(task="binary"),
            "dice": Dice(),
            "MIoU": BinaryJaccardIndex(),
        }
        self.train_metrics = nn.ModuleDict(metrics_dict)
        self.val_metrics = deepcopy(self.train_metrics)
        self.test_metrics = deepcopy(self.train_metrics)

        self.save_hyperparameters()

        if bool(getattr(args, "freeze_backbone", False)):
            self._freeze_backbone()

    def _freeze_backbone(self) -> None:
        enc = getattr(self.model, "encoder", None)
        if enc is not None:
            for p in enc.parameters():
                p.requires_grad = False
        txt = getattr(self.model, "text_encoder", None)
        if txt is not None:
            for p in txt.parameters():
                p.requires_grad = False
        n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in self.model.parameters())
        print(
            f"[freeze_backbone] trainable {n_train/1e6:.2f}M / {n_all/1e6:.2f}M",
            flush=True,
        )

    def configure_optimizers(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        if not params:
            params = list(self.model.parameters())
        optimizer = torch.optim.AdamW(params, lr=self.lr)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=200, eta_min=1e-6
        )
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler}

    def forward(self, x):
        return self.model.forward(x)

    def shared_step(self, batch, batch_idx):
        x, y = batch
        out = self(x)
        aux = None
        stages = None
        if isinstance(out, (tuple, list)):
            preds, aux = out[0], out[1]
            if isinstance(aux, dict) and "pred16" in aux:
                stages = aux
                aux = None
        else:
            preds = out
        loss = self.loss_fn(preds, y)
        if stages is not None:
            keys = [k for k in ("pred16", "pred8", "pred4") if k in stages]
            ws = list(self.deep_sup_weights)
            while len(ws) < len(keys):
                ws.append(0.25)
            for key, w in zip(keys, ws):
                if float(w) <= 0:
                    continue
                p = stages[key]
                y_ds = F.interpolate(y.float(), size=p.shape[-2:], mode="nearest")
                loss = loss + float(w) * self.loss_fn(p, y_ds)
        if aux is not None and self.cosine_loss_weight > 0 and self.training:
            loss = loss + self.cosine_loss_weight * aux
        ret = {"loss": loss, "preds": preds.detach(), "y": y.detach()}
        if stages is not None:
            ret["stages"] = {k: v.detach() for k, v in stages.items()}
        return ret

    def _encode_neg_batch(self, batch_size: int, device):
        """Tokenize a random instructional-negative prompt for the whole batch."""
        if self._contrast_tokenizer is None:
            from transformers import AutoTokenizer

            self._contrast_tokenizer = AutoTokenizer.from_pretrained(
                self._bert_type, trust_remote_code=True
            )
        prompt = self._neg_prompts[int(torch.randint(0, len(self._neg_prompts), (1,)).item())]
        out = self._contrast_tokenizer.encode_plus(
            prompt,
            padding="max_length",
            max_length=self._text_max_length,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        ids = out["input_ids"].to(device).repeat(batch_size, 1)
        mask = out["attention_mask"].to(device).repeat(batch_size, 1)
        return {"input_ids": ids, "attention_mask": mask}

    def training_step(self, batch, batch_idx):
        out = self.shared_step(batch, batch_idx)
        w = float(self.text_contrast_weight or 0.0)
        if w <= 0:
            return out
        # Minimal Exp5 fix: same image + negative prompt → empty GT + low overlap with pos
        x, y = batch
        image, _text = x
        neg_text = self._encode_neg_batch(image.size(0), y.device)
        preds_neg = self([image, neg_text])
        if isinstance(preds_neg, (tuple, list)):
            preds_neg = preds_neg[0]
        empty = torch.zeros_like(y)
        loss_neg = self.loss_fn(preds_neg, empty)
        # preds already sigmoid'd; discourage overlap with positive prediction
        pos = out["preds"].detach()
        overlap = (preds_neg * pos).mean()
        out["loss"] = out["loss"] + w * loss_neg + (0.5 * w) * overlap
        return out

    def validation_step(self, batch, batch_idx):
        out = self.shared_step(batch, batch_idx)
        if self.log_val_images and batch_idx == 0:
            log_val_panel(self, batch, out["preds"])
            if out.get("stages"):
                log_stage_panel(self, batch, out["stages"])
        return out

    def test_step(self, batch, batch_idx):
        return self.shared_step(batch, batch_idx)

    def predict_step(self, batch, batch_idx):
        if isinstance(batch, list) and len(batch) == 2:
            return self(batch[0])
        return self(batch)

    def shared_step_end(self, outputs, stage):
        metrics = self.train_metrics if stage == "train" else (
            self.val_metrics if stage == "val" else self.test_metrics
        )
        for name in metrics:
            step_metric = metrics[name](outputs["preds"], outputs["y"]).item()
            if stage == "train":
                self.log(name, step_metric, prog_bar=True)
        return outputs["loss"].mean()

    def training_step_end(self, outputs):
        return {"loss": self.shared_step_end(outputs, "train")}

    def validation_step_end(self, outputs):
        return {"val_loss": self.shared_step_end(outputs, "val")}

    def test_step_end(self, outputs):
        return {"test_loss": self.shared_step_end(outputs, "test")}

    def shared_epoch_end(self, outputs, stage="train"):
        metrics = self.train_metrics if stage == "train" else (
            self.val_metrics if stage == "val" else self.test_metrics
        )
        epoch = self.trainer.current_epoch
        stage_loss = torch.mean(
            torch.tensor(
                [t[(stage + "_loss").replace("train_", "")] for t in outputs]
            )
        ).item()
        dic = {"epoch": epoch, stage + "_loss": stage_loss}
        for name in metrics:
            epoch_metric = metrics[name].compute().item()
            metrics[name].reset()
            dic[stage + "_" + name] = epoch_metric
        if stage != "test":
            self.history[epoch] = dict(self.history.get(epoch, {}), **dic)
        return dic

    def training_epoch_end(self, outputs):
        dic = self.shared_epoch_end(outputs, stage="train")
        self.print(dic)
        dic.pop("epoch", None)
        self.log_dict(dic, logger=True)

    def validation_epoch_end(self, outputs):
        dic = self.shared_epoch_end(outputs, stage="val")
        self.print_bar()
        self.print(dic)
        dic.pop("epoch", None)
        self.log_dict(dic, logger=True)

        ckpt_cb = self.trainer.checkpoint_callback
        if ckpt_cb is None or not getattr(ckpt_cb, "monitor", None):
            return
        monitor = ckpt_cb.monitor
        mode = ckpt_cb.mode
        arr_scores = self.get_history()[monitor]
        best_score_idx = np.argmax(arr_scores) if mode == "max" else np.argmin(arr_scores)
        if best_score_idx == len(arr_scores) - 1:
            self.print(
                "<<<<<< reach best {0} : {1} >>>>>>".format(
                    monitor, arr_scores[best_score_idx]
                ),
                file=sys.stderr,
            )

    def test_epoch_end(self, outputs):
        dic = self.shared_epoch_end(outputs, stage="test")
        dic.pop("epoch", None)
        self.print(dic)
        self.log_dict(dic, logger=True)

    def get_history(self):
        return pd.DataFrame(self.history.values())

    def print_bar(self):
        nowtime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.print("\n" + "=" * 80 + "%s" % nowtime)
