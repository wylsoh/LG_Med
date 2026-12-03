from utils.model import LanGuideMedSeg
from utils.model_hier import (
    LanGuideMedSegHier,
    LanGuideMedSegHierCosine,
    LanGuideMedSegHierFull,
    LanGuideMedSegHierPyramid,
)
import torch.nn.functional as F
from monai.losses import DiceCELoss
from torchmetrics import Accuracy,Dice
from torchmetrics.classification import BinaryJaccardIndex
import torch
import torch.nn as nn
import pytorch_lightning as pl
from copy import deepcopy
import pandas as pd
import sys
import numpy as np
import datetime


def _fix_hw(t: torch.Tensor) -> torch.Tensor:
    """MONAI/PILReader tensors are transposed vs upright disk CXR; fix for display."""
    if t.ndim < 2:
        return t
    return t.transpose(-1, -2).contiguous()


def _to_display_rgb(image_bchw: torch.Tensor, *, upright: bool = True) -> torch.Tensor:
    """Normalize BCHW gray/multi-channel to B3HW in [0, 1] (upright CXR)."""
    x = image_bchw.detach().float().cpu()
    if upright:
        x = _fix_hw(x)
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    elif x.shape[1] > 3:
        x = x[:, :3]
    # per-image min-max for readable CXR in TB
    flat = x.flatten(2)
    lo = flat.min(-1, keepdim=True).values
    hi = flat.max(-1, keepdim=True).values
    x = (x - lo.unsqueeze(-1)) / (hi - lo + 1e-6).unsqueeze(-1)
    return x.clamp(0, 1)


def _mask_rgb(mask: torch.Tensor, color, *, upright: bool = True) -> torch.Tensor:
    """B1HW/BHW binary → B3HW tinted mask in [0, 1] (same upright as CXR)."""
    m = mask.detach().float().cpu()
    if m.ndim == 3:
        m = m.unsqueeze(1)
    if upright:
        m = _fix_hw(m)
    m = (m > 0.5).float()
    c = torch.tensor(color, dtype=torch.float32).view(1, 3, 1, 1)
    return m.repeat(1, 3, 1, 1) * c


def _overlay(image_rgb: torch.Tensor, mask_rgb: torch.Tensor, alpha: float = 0.45) -> torch.Tensor:
    return (image_rgb * (1 - alpha * (mask_rgb.sum(1, keepdim=True) > 0).float()) + mask_rgb * alpha).clamp(0, 1)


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
        else:
            self.model = LanGuideMedSeg(
                args.bert_type, args.vision_type, args.project_dim
            )
        self.lr = args.lr
        self.history = {}
        # Val panels in TensorBoard (default ON): upright input CXR + GT + Pred + overlay.
        self.log_val_images = bool(getattr(args, "log_val_images", True))
        self.val_vis_num = int(getattr(args, "val_vis_num", 4) or 4)
        # Deep supervision on 3 GuideDecoder outs: pred16, pred8, pred4 (final always 1.0)
        self.deep_sup_weights = getattr(args, "deep_sup_weights", [0.25, 0.35, 0.5])
        if isinstance(self.deep_sup_weights, str):
            self.deep_sup_weights = [
                float(x) for x in self.deep_sup_weights.split(",") if x.strip()
            ]
        
        self.loss_fn = DiceCELoss()

        metrics_dict = {"acc":Accuracy(task='binary'),"dice":Dice(),"MIoU":BinaryJaccardIndex()}
        self.train_metrics = nn.ModuleDict(metrics_dict)
        self.val_metrics = deepcopy(self.train_metrics)
        self.test_metrics = deepcopy(self.train_metrics)
        
        self.save_hyperparameters()

        # Optional: freeze vision (+ keep BERT frozen) so strong crop/swap only adapts decoders.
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
        print(f"[freeze_backbone] trainable {n_train/1e6:.2f}M / {n_all/1e6:.2f}M", flush=True)

    def configure_optimizers(self):

        params = [p for p in self.model.parameters() if p.requires_grad]
        if not params:
            params = list(self.model.parameters())
        optimizer = torch.optim.AdamW(params, lr=self.lr)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max =200, eta_min=1e-6)

        return {"optimizer":optimizer,"lr_scheduler":lr_scheduler}
        
    def forward(self,x):
       
       return self.model.forward(x)


    def shared_step(self,batch,batch_idx):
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
        # Coarse→fine deep supervision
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
        if aux is not None and self.cosine_loss_weight > 0:
            loss = loss + self.cosine_loss_weight * aux
        ret = {'loss': loss, 'preds': preds.detach(), 'y': y.detach()}
        if stages is not None:
            ret['stages'] = {k: v.detach() for k, v in stages.items()}
        return ret
    
    def training_step(self, batch, batch_idx):
        return self.shared_step(batch,batch_idx)
    
    def validation_step(self, batch, batch_idx):
        out = self.shared_step(batch, batch_idx)
        if self.log_val_images and batch_idx == 0:
            self._log_val_panel(batch, out["preds"])
            if out.get("stages"):
                self._log_stage_panel(batch, out["stages"])
        return out
    
    def test_step(self, batch, batch_idx):
        return self.shared_step(batch,batch_idx)

    def _log_val_panel(self, batch, preds):
        """Log upright input CXR | GT | Pred | overlay for first val batch → TensorBoard."""
        logger = self.logger
        if logger is None or not hasattr(logger, "experiment"):
            return
        experiment = logger.experiment
        if not hasattr(experiment, "add_image"):
            return

        x, y = batch
        image = x[0] if isinstance(x, (list, tuple)) else x
        n = min(self.val_vis_num, image.shape[0], preds.shape[0], y.shape[0])
        if n <= 0:
            return

        # upright=True: transpose H↔W so TB matches disk CXR orientation
        img = _to_display_rgb(image[:n], upright=True)
        gt = _mask_rgb(y[:n], (0.0, 0.85, 0.0), upright=True)
        pr = _mask_rgb(preds[:n], (0.95, 0.15, 0.15), upright=True)
        ov_gt = _overlay(img, gt, alpha=0.4)
        ov_both = _overlay(ov_gt, pr, alpha=0.4)

        try:
            from torchvision.utils import make_grid
        except ImportError:
            make_grid = None

        # Combined panel: rows = Input / GT / Pred / Overlay(GT+Pred); cols = samples
        rows = [img, gt, pr, ov_both]
        if make_grid is not None:
            panel = make_grid(torch.cat(rows, dim=0), nrow=n, padding=2)
            grid_in = make_grid(img, nrow=n, padding=2)
            grid_gt = make_grid(gt, nrow=n, padding=2)
            grid_pr = make_grid(pr, nrow=n, padding=2)
            grid_ov = make_grid(ov_both, nrow=n, padding=2)
        else:
            panel = torch.cat(
                [torch.cat([t[i] for i in range(n)], dim=2) for t in rows], dim=1
            )
            grid_in = torch.cat([img[i] for i in range(n)], dim=2)
            grid_gt = torch.cat([gt[i] for i in range(n)], dim=2)
            grid_pr = torch.cat([pr[i] for i in range(n)], dim=2)
            grid_ov = torch.cat([ov_both[i] for i in range(n)], dim=2)

        step = int(self.current_epoch)
        experiment.add_image("val/panel_input_gt_pred_overlay", panel, global_step=step)
        experiment.add_image("val/input_cxr", grid_in, global_step=step)
        experiment.add_image("val/gt_mask", grid_gt, global_step=step)
        experiment.add_image("val/pred_mask", grid_pr, global_step=step)
        experiment.add_image("val/overlay", grid_ov, global_step=step)

    def _log_stage_panel(self, batch, stages: dict):
        """TB panel: Input | GT | pred16 | pred8 | pred4 | final (3 GuideDecoders)."""
        logger = self.logger
        if logger is None or not hasattr(logger, "experiment"):
            return
        experiment = logger.experiment
        if not hasattr(experiment, "add_image"):
            return
        x, y = batch
        image = x[0] if isinstance(x, (list, tuple)) else x
        final = stages.get("pred_final")
        if final is None:
            return
        n = min(self.val_vis_num, image.shape[0], y.shape[0], final.shape[0])
        if n <= 0:
            return

        img = _to_display_rgb(image[:n], upright=True)
        gt = _mask_rgb(y[:n], (0.0, 0.85, 0.0), upright=True)

        def _up_mask(p, color):
            p_up = F.interpolate(p[:n].float(), size=img.shape[-2:], mode="bilinear", align_corners=False)
            return _mask_rgb(p_up, color, upright=True)

        rows = [img, gt]
        colors = {
            "pred16": (0.95, 0.55, 0.1),
            "pred8": (0.95, 0.35, 0.1),
            "pred4": (0.95, 0.2, 0.15),
        }
        for key in ("pred16", "pred8", "pred4"):
            if key in stages:
                rows.append(_up_mask(stages[key], colors[key]))
        rows.append(_mask_rgb(final[:n], (0.95, 0.15, 0.15), upright=True))
        try:
            from torchvision.utils import make_grid
            panel = make_grid(torch.cat(rows, dim=0), nrow=n, padding=2)
        except ImportError:
            panel = torch.cat(
                [torch.cat([t[i] for i in range(n)], dim=2) for t in rows], dim=1
            )
        experiment.add_image(
            "val/coarse_to_fine_3guidedecoder_input_gt_s16_s8_s4_final",
            panel,
            global_step=int(self.current_epoch),
        )

    
    def predict_step(self, batch, batch_idx):
        if isinstance(batch,list) and len(batch)==2:
            return self(batch[0])
        else:
            return self(batch)
        
    def shared_step_end(self,outputs,stage):
        metrics = self.train_metrics if stage=="train" else (
            self.val_metrics if stage=="val" else self.test_metrics)
        for name in metrics:
            step_metric = metrics[name](outputs['preds'], outputs['y']).item()
            if stage=="train":
                self.log(name,step_metric,prog_bar=True)
        return outputs["loss"].mean()
        
    def training_step_end(self, outputs):
        return {'loss':self.shared_step_end(outputs,"train")}
            
    def validation_step_end(self, outputs):
        return {'val_loss':self.shared_step_end(outputs,"val")}
            
    def test_step_end(self, outputs):
        return {'test_loss':self.shared_step_end(outputs,"test")}
            
    def shared_epoch_end(self,outputs,stage="train"):
        metrics = self.train_metrics if stage=="train" else (
            self.val_metrics if stage=="val" else self.test_metrics)
        
        epoch = self.trainer.current_epoch
        stage_loss = torch.mean(torch.tensor([t[(stage+"_loss").replace('train_','')] for t in outputs])).item()
        dic = {"epoch":epoch,stage+"_loss":stage_loss}
        
        for name in metrics:
            epoch_metric = metrics[name].compute().item() 
            metrics[name].reset()
            dic[stage+"_"+name] = epoch_metric 
        if stage!='test':
            self.history[epoch] = dict(self.history.get(epoch,{}),**dic)    
        return dic 
    
    def training_epoch_end(self, outputs):
        dic = self.shared_epoch_end(outputs,stage="train")
        self.print(dic)
        dic.pop("epoch",None)
        self.log_dict(dic, logger=True)

    def validation_epoch_end(self, outputs):
        dic = self.shared_epoch_end(outputs,stage="val")
        self.print_bar()
        self.print(dic)
        dic.pop("epoch",None)
        self.log_dict(dic, logger=True)
        
        # log when reach best score (skip if no ModelCheckpoint, e.g. standalone validate)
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
        dic = self.shared_epoch_end(outputs,stage="test")
        dic.pop("epoch",None)
        self.print(dic)
        self.log_dict(dic, logger=True)
        
    def get_history(self):
        return pd.DataFrame(self.history.values()) 
    
    def print_bar(self): 
        nowtime = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.print("\n"+"="*80 + "%s"%nowtime)