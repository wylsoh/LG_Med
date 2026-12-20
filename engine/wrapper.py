from utils.model import (
    LanGuideMedSeg,
    LanGuideMedSegAutoProto,
    LanGuideMedSegBoundPrior,
    LanGuideMedSegScopeDistill,
    LanGuideMedSegSpaLex,
    LanGuideMedSegStage4,
)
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
        elif variant in ("spalex", "spa_lex"):
            self.model = LanGuideMedSegSpaLex(
                args.bert_type,
                args.vision_type,
                args.project_dim,
                lexicon_path=getattr(args, "spalex_lexicon_path", "./data/spalex_lexicon_p64.pt"),
                use_lexicon=bool(getattr(args, "spalex_use_lexicon", True)),
                learnable_lexicon=bool(getattr(args, "spalex_learnable_lexicon", False)),
                spatial_mode=str(getattr(args, "spalex_spatial_mode", "spatial") or "spatial"),
                spalex_tau=float(getattr(args, "spalex_tau", 0.1) or 0.1),
                spalex_distill=bool(getattr(args, "spalex_distill", True)),
                spalex_cotrain_teacher=bool(getattr(args, "spalex_cotrain_teacher", False)),
                vision_init=str(getattr(args, "vision_init", "imagenet") or "imagenet"),
                vision_init_seed=int(getattr(args, "vision_init_seed", 42) or 42),
                n_guide_decoders=int(getattr(args, "n_guide_decoders", 3) or 3),
                skip_fuse=str(getattr(args, "skip_fuse", "none") or "none"),
                disease_bias=bool(getattr(args, "disease_bias", False)),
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
        elif variant in ("bound_prior", "bound"):
            self.model = LanGuideMedSegBoundPrior(
                args.bert_type,
                args.vision_type,
                args.project_dim,
                vision_init=str(getattr(args, "vision_init", "imagenet") or "imagenet"),
                vision_init_seed=int(getattr(args, "vision_init_seed", 42) or 42),
                n_guide_decoders=int(getattr(args, "n_guide_decoders", 3) or 3),
                skip_fuse=str(getattr(args, "skip_fuse", "none") or "none"),
                disease_bias=False,
            )
        elif variant in ("auto_proto", "proto"):
            pct = int(getattr(args, "train_data_pct", 100) or 100)
            self.model = LanGuideMedSegAutoProto(
                args.bert_type,
                args.vision_type,
                args.project_dim,
                cluster_path=f"./data/auto_spatial_clusters_k8_pct{pct}.pt",
                vision_init=str(getattr(args, "vision_init", "imagenet") or "imagenet"),
                vision_init_seed=int(getattr(args, "vision_init_seed", 42) or 42),
                n_guide_decoders=int(getattr(args, "n_guide_decoders", 3) or 3),
                skip_fuse=str(getattr(args, "skip_fuse", "none") or "none"),
                disease_bias=False,
            )
        elif variant in ("scope_distill", "distill"):
            pct = int(getattr(args, "train_data_pct", 100) or 100)
            default_t = (
                "./outputs/runs/1220_0818_loc_lung3_scope_pct25_bs32/checkpoints/best.ckpt"
                if pct == 25
                else "./outputs/runs/1220_0808_loc_lung3_scope_bs32/checkpoints/best.ckpt"
            )
            # Only load teacher when training (saves time/memory in evaluate.py)
            is_eval_only = hasattr(args, "_ckpt")
            t_ckpt = None if is_eval_only else default_t
            self.model = LanGuideMedSegScopeDistill(
                args.bert_type,
                args.vision_type,
                args.project_dim,
                teacher_ckpt=t_ckpt,
                vision_init=str(getattr(args, "vision_init", "imagenet") or "imagenet"),
                vision_init_seed=int(getattr(args, "vision_init_seed", 42) or 42),
                n_guide_decoders=int(getattr(args, "n_guide_decoders", 3) or 3),
                skip_fuse=str(getattr(args, "skip_fuse", "none") or "none"),
                disease_bias=False,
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
                loc_con_gate=bool(getattr(args, "loc_con_gate", False)),
                loc_gate_off=bool(getattr(args, "loc_gate_off", False)),
            )
        self.loc_con_gate = bool(getattr(args, "loc_con_gate", False))
        self.loc_gate_off = bool(getattr(args, "loc_gate_off", False))
        self.loc_con_weight = float(getattr(args, "loc_con_weight", 0.3) or 0.0)
        self.loc_gate_weight = float(getattr(args, "loc_gate_weight", 0.3) or 0.0)
        self.loc_vis_weight = float(getattr(args, "loc_vis_weight", 0.5) or 0.0)
        self.loc_wrong_weight = float(getattr(args, "loc_wrong_weight", 0.0) or 0.0)
        self.loc_con_tau = float(getattr(args, "loc_con_tau", 0.1) or 0.1)
        self.bound_loss_weight = float(getattr(args, "bound_loss_weight", 0.25) or 0.0)
        self.bound_kl_weight = float(getattr(args, "bound_kl_weight", 0.05) or 0.0)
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
        # Empty-target branch: Dice/DiceCE is nearly flat on all-zero GT (empirically
        # loss≈1 for pred=0.9 and pred=0.05). R-RIS (Wu et al., TIP'24 / robust-ref-seg)
        # uses CE on empty masks + optional existence BCE. We use BCE on probabilities.
        self.empty_bce = nn.BCELoss(reduction="mean")
        # Exp5: same-image negative-text contrast (0 = off)
        self.text_contrast_weight = float(getattr(args, "text_contrast_weight", 0.0) or 0.0)
        # Exp5 v4: same-image wrong-location contrast (0 = off)
        self.text_wrongloc_weight = float(getattr(args, "text_wrongloc_weight", 0.0) or 0.0)
        # Artifact discrimination (ReCo-style hard-FP contrast + OHEM FP penalty)
        self.artifact_fp_weight = float(getattr(args, "artifact_fp_weight", 0.0) or 0.0)
        self.artifact_fp_thr = float(getattr(args, "artifact_fp_thr", 0.5) or 0.5)
        # Delay OHEM FP penalty until current_epoch >= this (stabilize with ReCo first)
        self.artifact_fp_start_epoch = int(getattr(args, "artifact_fp_start_epoch", 0) or 0)
        self.artifact_reco_weight = float(getattr(args, "artifact_reco_weight", 0.0) or 0.0)
        self.artifact_reco_temp = float(getattr(args, "artifact_reco_temp", 0.5) or 0.5)
        self.artifact_reco_queries = int(getattr(args, "artifact_reco_queries", 128) or 128)
        self.artifact_reco_negatives = int(getattr(args, "artifact_reco_negatives", 128) or 128)
        self.artifact_hard_query_thr = float(
            getattr(args, "artifact_hard_query_thr", 0.97) or 0.97
        )
        proj_dim = int(getattr(args, "artifact_proj_dim", 64) or 64)
        self.artifact_proj = None
        if self.artifact_reco_weight > 0:
            # ReCo-style projection on decoder os1 (24-ch) — train-only head
            self.artifact_proj = nn.Sequential(
                nn.Conv2d(24, proj_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(proj_dim),
                nn.ReLU(inplace=True),
            )
        # R-RIS-style existence term on pooled FG prob (no extra head): e=0 for neg/wrongloc
        self.exist_bce_weight = float(getattr(args, "exist_bce_weight", 1.0) or 0.0)
        self._bert_type = str(getattr(args, "bert_type", "./lib/BiomedVLP-CXR-BERT-specialized"))
        self._text_max_length = int(getattr(args, "text_max_length", 24) or 24)
        # Prefer config neg_prompts (must match positive caption style). Fallback: disease-style.
        self._neg_prompts = self._parse_neg_prompts(
            getattr(args, "neg_prompts", None) or getattr(args, "neg_prompt", None)
        )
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
        if bool(getattr(args, "spalex_freeze_seg", False)):
            self._freeze_all_except_spalex()

    def _freeze_all_except_spalex(self) -> None:
        for name, p in self.model.named_parameters():
            if not name.startswith("spalex."):
                p.requires_grad = False
        n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in self.model.parameters())
        print(
            f"[spalex_freeze_seg] trainable {n_train/1e6:.2f}M / {n_all/1e6:.2f}M",
            flush=True,
        )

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
        if self.artifact_proj is not None:
            params = params + [p for p in self.artifact_proj.parameters() if p.requires_grad]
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
        need_feat = (
            self.training
            and float(self.artifact_reco_weight or 0.0) > 0
            and self.artifact_proj is not None
            and hasattr(self.model, "forward")
        )
        feat = None
        if need_feat:
            try:
                out = self.model(x, return_feat=True)
            except TypeError:
                out = self(x)
                need_feat = False
        else:
            out = self(x)
        aux = None
        stages = None
        if isinstance(out, (tuple, list)):
            if need_feat and len(out) == 2 and torch.is_tensor(out[1]) and out[1].ndim == 4:
                preds, feat = out[0], out[1]
            else:
                preds, aux = out[0], out[1]
                if isinstance(aux, dict) and "pred16" in aux:
                    stages = aux
                    aux = None
        else:
            preds = out
        loss = self._seg_loss(preds, y)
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
        if aux is not None and self.training:
            if isinstance(aux, dict) and "bound_logit_exist" in aux:
                if self.bound_loss_weight > 0:
                    loss = loss + self.bound_loss_weight * self.model.compute_bound_loss(
                        aux, y, kl_weight=self.bound_kl_weight
                    )
            elif isinstance(aux, dict) and "proto_logits" in aux:
                if self.bound_loss_weight > 0:
                    loss = loss + self.bound_loss_weight * self.model.compute_proto_loss(
                        aux, y, kl_weight=self.bound_kl_weight
                    )
            elif isinstance(aux, dict) and "scope_distill" in aux:
                if self.bound_loss_weight > 0:
                    loss = loss + self.bound_loss_weight * aux["scope_distill"]
            elif isinstance(aux, dict) and "distill" in aux:
                if self.cosine_loss_weight > 0:
                    loss = loss + self.cosine_loss_weight * aux["distill"]
                t_preds = aux.get("teacher_preds")
                has_txt = aux.get("has_txt")
                if t_preds is not None and has_txt is not None and has_txt.any():
                    loss = loss + 0.5 * self._seg_loss(t_preds[has_txt], y[has_txt])
            elif self.cosine_loss_weight > 0:
                loss = loss + self.cosine_loss_weight * aux
        if (
            self.training
            and float(self.artifact_fp_weight or 0.0) > 0
            and int(self.current_epoch) >= int(self.artifact_fp_start_epoch)
        ):
            from utils.artifact_contrast import soft_fp_penalty

            # soft p^2*(1-gt) over full map — NOT hard-FP mean-BCE (that collapsed)
            loss = loss + float(self.artifact_fp_weight) * soft_fp_penalty(preds, y)
        if (
            self.training
            and float(self.artifact_reco_weight or 0.0) > 0
            and feat is not None
            and self.artifact_proj is not None
        ):
            from utils.artifact_contrast import compute_infection_artifact_reco

            rep = self.artifact_proj(feat)
            loss = loss + float(self.artifact_reco_weight) * compute_infection_artifact_reco(
                rep,
                preds,
                y,
                fp_thr=self.artifact_fp_thr,
                hard_query_thr=self.artifact_hard_query_thr,
                temp=self.artifact_reco_temp,
                num_queries=self.artifact_reco_queries,
                num_negatives=self.artifact_reco_negatives,
            )
        ret = {"loss": loss, "preds": preds.detach(), "y": y.detach()}
        if stages is not None:
            ret["stages"] = {k: v.detach() for k, v in stages.items()}
        return ret

    def _ensure_contrast_tokenizer(self):
        if self._contrast_tokenizer is None:
            from transformers import AutoTokenizer

            self._contrast_tokenizer = AutoTokenizer.from_pretrained(
                self._bert_type, trust_remote_code=True
            )

    @staticmethod
    def _parse_neg_prompts(raw) -> list:
        default = [
            "No pneumonia or opacity.",
            "Segment pleural effusion.",
            "Segment pneumothorax.",
            "Segment cardiomegaly.",
            "No pulmonary infection.",
        ]
        if raw is None:
            return default
        if isinstance(raw, (list, tuple)):
            out = [str(x).strip() for x in raw if str(x).strip()]
            return out or default
        s = str(raw).strip()
        if not s:
            return default
        if "|" in s:
            out = [p.strip() for p in s.split("|") if p.strip()]
        else:
            out = [s]
        return out or default

    @staticmethod
    def _corrupt_location_caption(caption: str) -> str:
        """Make a location-conflicting caption; keep short-phrase style when input is short."""
        cap = (caption or "").strip()
        low = cap.lower()
        # Short gran-style: "lower left lung." / "all left lung and all right lung."
        short_style = ("pulmonary infection" not in low) and ("infected area" not in low)
        has_l = "left" in low
        has_r = "right" in low
        if has_l and has_r:
            if short_style:
                # Bilateral short phrase: left↔right swap is near-identity; force unilateral conflict.
                if "upper" in low:
                    return "lower right lung."
                if "lower" in low:
                    return "upper left lung."
                if "middle" in low:
                    return "all right lung."
                return "middle left lung."
            return "Unilateral pulmonary infection, one infected area, left upper lung."
        if has_l and not has_r:
            return (
                cap.replace("Left", "Right")
                .replace("left", "right")
                .replace("LEFT", "RIGHT")
            )
        if has_r and not has_l:
            return (
                cap.replace("Right", "Left")
                .replace("right", "left")
                .replace("RIGHT", "LEFT")
            )
        if short_style:
            return "upper right lung."
        return "Unilateral pulmonary infection, one infected area, right lower lung."

    def _encode_neg_batch(self, batch_size: int, device):
        """Per-sample instructional negatives (not one prompt repeated for the batch)."""
        self._ensure_contrast_tokenizer()
        idxs = torch.randint(0, len(self._neg_prompts), (batch_size,)).tolist()
        prompts = [self._neg_prompts[i] for i in idxs]
        out = self._contrast_tokenizer.batch_encode_plus(
            prompts,
            padding="max_length",
            max_length=self._text_max_length,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_ids": out["input_ids"].to(device),
            "attention_mask": out["attention_mask"].to(device),
        }

    def _empty_target_loss(self, preds: torch.Tensor, y_empty: torch.Tensor) -> torch.Tensor:
        """BCE on empty GT (+ optional existence BCE). See R-RIS empty-mask CE."""
        p = preds.float().clamp(1e-4, 1.0 - 1e-4)
        tgt = y_empty.float()
        loss = self.empty_bce(p, tgt)
        ew = float(self.exist_bce_weight or 0.0)
        if ew > 0:
            # pooled FG probability as soft existence score → target 0
            exist_hat = p.amax(dim=(2, 3)).clamp(1e-4, 1.0 - 1e-4)
            exist_tgt = torch.zeros_like(exist_hat)
            loss = loss + ew * self.empty_bce(exist_hat, exist_tgt)
        return loss

    def _seg_loss(self, preds: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """DiceCE on non-empty; BCE on empty (mixed batches supported)."""
        flat = y.reshape(y.size(0), -1).sum(dim=1)
        is_empty = flat < 0.5
        n_e = int(is_empty.sum().item())
        n = int(y.size(0))
        n_p = n - n_e
        if n_e == 0:
            return self.loss_fn(preds, y)
        if n_p == 0:
            return self._empty_target_loss(preds, y)
        loss_p = self.loss_fn(preds[~is_empty], y[~is_empty])
        loss_e = self._empty_target_loss(preds[is_empty], y[is_empty])
        return (n_p * loss_p + n_e * loss_e) / float(n)

    def _encode_wrongloc_batch(self, text, device):
        """Decode batch captions, corrupt location, re-tokenize."""
        self._ensure_contrast_tokenizer()
        if isinstance(text, dict) and "full" in text:
            ids = text["full"]["input_ids"]
        else:
            ids = text["input_ids"]
        caps = self._contrast_tokenizer.batch_decode(ids, skip_special_tokens=True)
        wrong = [self._corrupt_location_caption(c) for c in caps]
        out = self._contrast_tokenizer.batch_encode_plus(
            wrong,
            padding="max_length",
            max_length=self._text_max_length,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_ids": out["input_ids"].to(device),
            "attention_mask": out["attention_mask"].to(device),
        }

    @staticmethod
    def _captions_to_6bits(caps, device) -> torch.Tensor:
        import re
        zones = ("upper", "middle", "lower")
        sides = ("left", "right")
        out = torch.zeros((len(caps), 6), dtype=torch.float32, device=device)
        for idx, cap in enumerate(caps):
            c = (cap or "").lower()
            for si, side in enumerate(sides):
                for seg in re.split(r"and|,", c):
                    if side not in seg:
                        continue
                    levels = []
                    if "upper" in seg:
                        levels.append(0)
                    if "middle" in seg or "mid " in seg or seg.strip().startswith("mid"):
                        levels.append(1)
                    if "lower" in seg:
                        levels.append(2)
                    if "all" in seg:
                        levels = [0, 1, 2]
                    for zi in levels:
                        out[idx, zi * 2 + si] = 1.0
        return out

    @staticmethod
    def _zone_jaccard(bits: torch.Tensor) -> torch.Tensor:
        inter = bits @ bits.T
        sums = bits.sum(dim=1, keepdim=True)
        union = (sums + sums.T - inter).clamp_min(1.0)
        return inter / union

    @staticmethod
    def _debiased_loc_infonce(
        v_emb: torch.Tensor, t_emb: torch.Tensor, jacc: torch.Tensor, tau: float
    ) -> torch.Tensor:
        B = v_emb.size(0)
        diag = torch.eye(B, dtype=torch.bool, device=v_emb.device)
        neg_mask = (jacc <= 0.5) & (~diag)
        has_neg = neg_mask.any(dim=1)
        if not has_neg.any():
            return v_emb.sum() * 0.0
        denom_mask = diag | neg_mask
        logits = (v_emb @ t_emb.T) / max(float(tau), 1e-3)
        masked_i = logits.masked_fill(~denom_mask, -1e9)
        log_p_i = logits.diag() - torch.logsumexp(masked_i, dim=1)
        masked_t = logits.T.masked_fill(~denom_mask, -1e9)
        log_p_t = logits.diag() - torch.logsumexp(masked_t, dim=1)
        return -0.5 * (log_p_i[has_neg].mean() + log_p_t[has_neg].mean())

    @staticmethod
    def _pick_inbatch_wrong(jacc: torch.Tensor):
        B = jacc.size(0)
        j_cpu = jacc.detach().cpu().numpy()
        idxs = []
        valid = []
        for i in range(B):
            row = j_cpu[i].copy()
            row[i] = 2.0
            cand = np.where(row <= 0.34)[0]
            if len(cand) == 0:
                cand = np.where(row <= 0.5)[0]
            if len(cand) > 0:
                idxs.append(int(cand[np.random.randint(len(cand))]))
                valid.append(True)
            else:
                idxs.append(i)
                valid.append(False)
        return (
            torch.tensor(idxs, dtype=torch.long, device=jacc.device),
            torch.tensor(valid, dtype=torch.bool, device=jacc.device),
        )

    def _loc_con_gate_training_step(self, batch):
        x, y = batch
        image, text = x
        preds_pos, info = self.model(x, return_gate_info=True)
        loss = self._seg_loss(preds_pos, y)

        self._ensure_contrast_tokenizer()
        caps = self._contrast_tokenizer.batch_decode(
            text["input_ids"], skip_special_tokens=True
        )
        bits = self._captions_to_6bits(caps, y.device)
        jacc = self._zone_jaccard(bits)

        if self.loc_con_weight > 0:
            loss_con = self._debiased_loc_infonce(
                info["v_emb"], info["t_emb"], jacc, self.loc_con_tau
            )
            loss = loss + self.loc_con_weight * loss_con

        if self.loc_vis_weight > 0:
            zero_gate = torch.zeros(
                y.size(0), 1, 1, device=y.device, dtype=preds_pos.dtype
            )
            preds_vis = self.model.decode_from_features(
                info["img_feats"], info["txt"], gate=zero_gate
            )
            loss = loss + self.loc_vis_weight * self._seg_loss(preds_vis, y)

        if self.loc_wrong_weight > 0:
            wrong_idx, valid_w = self._pick_inbatch_wrong(jacc)
            if valid_w.any():
                txt_w = info["txt"][wrong_idx]
                t_emb_w = info["t_emb"][wrong_idx]
                _, gate_w = self.model.compute_gate(
                    info["v_emb"], t_emb_w, info["has_txt"][wrong_idx]
                )
                preds_w = self.model.decode_from_features(
                    info["img_feats"], txt_w, gate=gate_w
                )
                loss = loss + self.loc_wrong_weight * self._seg_loss(
                    preds_w[valid_w], y[valid_w]
                )

        if self.loc_gate_weight > 0 and not self.loc_gate_off:
            scale = F.softplus(self.model.gate_scale_raw)
            cos_mat = info["v_emb"] @ info["t_emb"].T
            gate_mat = torch.sigmoid(scale * cos_mat + self.model.gate_bias).float().clamp(1e-4, 1.0 - 1e-4)
            g_pos = gate_mat.diag()
            loss_g = F.binary_cross_entropy(g_pos, torch.ones_like(g_pos))
            neg_pair = jacc <= 0.34
            if neg_pair.any():
                g_neg = gate_mat[neg_pair]
                loss_g = 0.5 * (
                    loss_g + F.binary_cross_entropy(g_neg, torch.zeros_like(g_neg))
                )
            loss = loss + self.loc_gate_weight * loss_g

        return {"loss": loss, "preds": preds_pos.detach(), "y": y.detach()}

    def training_step(self, batch, batch_idx):
        if self.loc_con_gate:
            return self._loc_con_gate_training_step(batch)
        out = self.shared_step(batch, batch_idx)
        w = float(self.text_contrast_weight or 0.0)
        ww = float(self.text_wrongloc_weight or 0.0)
        if w <= 0 and ww <= 0:
            return out
        x, y = batch
        image, text = x
        pos = out["preds"].detach()
        empty = torch.zeros_like(y)
        if w > 0:
            # R-RIS: neg sentence → empty mask (BCE, not DiceCE)
            neg_text = self._encode_neg_batch(image.size(0), y.device)
            preds_neg = self([image, neg_text])
            if isinstance(preds_neg, (tuple, list)):
                preds_neg = preds_neg[0]
            loss_neg = self._empty_target_loss(preds_neg, empty)
            overlap = (preds_neg * pos).mean()
            out["loss"] = out["loss"] + w * loss_neg + (0.5 * w) * overlap
        if ww > 0:
            # wrong location treated as negative referring expression → empty
            wrong_text = self._encode_wrongloc_batch(text, y.device)
            preds_w = self([image, wrong_text])
            if isinstance(preds_w, (tuple, list)):
                preds_w = preds_w[0]
            loss_w = self._empty_target_loss(preds_w, empty)
            overlap_w = (preds_w * pos).mean()
            out["loss"] = out["loss"] + ww * loss_w + (0.5 * ww) * overlap_w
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
