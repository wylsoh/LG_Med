"""Hierarchical text guidance: slot → decoder stage (+ optional cosine align).

Mapping (coarse → fine):
  nature    → decoder16 (deep / low-res)
  quantity  → decoder8
  location  → decoder4 (high-res spatial)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.upsample import SubpixelUpsample

from .layers import GuideDecoder
from .model import BERTModel, VisionModel


def _encode_slot(text_encoder: BERTModel, slot: Dict[str, torch.Tensor]) -> torch.Tensor:
    out = text_encoder(slot["input_ids"], slot["attention_mask"])
    return out["feature"][-1]  # [B, L, 768]


class LanGuideMedSegHier(nn.Module):
    """Same backbone as LanGuideMedSeg; three GuideDecoders get different slots."""

    def __init__(self, bert_type, vision_type, project_dim=512):
        super().__init__()
        self.encoder = VisionModel(vision_type, project_dim)
        self.text_encoder = BERTModel(bert_type, project_dim)
        self.spatial_dim = [7, 14, 28, 56]
        feature_dim = [768, 384, 192, 96]
        self.decoder16 = GuideDecoder(feature_dim[0], feature_dim[1], self.spatial_dim[0], 24)
        self.decoder8 = GuideDecoder(feature_dim[1], feature_dim[2], self.spatial_dim[1], 12)
        self.decoder4 = GuideDecoder(feature_dim[2], feature_dim[3], self.spatial_dim[2], 9)
        self.decoder1 = SubpixelUpsample(2, feature_dim[3], 24, 4)
        self.out = UnetOutBlock(2, in_channels=24, out_channels=1)

    def _vision_tokens(self, image: torch.Tensor):
        if image.shape[1] == 1:
            image = repeat(image, "b 1 h w -> b c h w", c=3)
        image_output = self.encoder(image)
        image_features = image_output["feature"]
        if len(image_features[0].shape) == 4:
            image_features = image_features[1:]
            image_features = [
                rearrange(item, "b c h w -> b (h w) c") for item in image_features
            ]
        return image_features

    def _slot_texts(
        self, text
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Accept slotted dict or fall back to full text for all stages.

        Returns ``(nature, quantity, location, full)`` last-layer BERT features.
        """
        if isinstance(text, dict) and "nature" in text:
            t_nat = _encode_slot(self.text_encoder, text["nature"])
            t_qty = _encode_slot(self.text_encoder, text["quantity"])
            t_loc = _encode_slot(self.text_encoder, text["location"])
            if "full" in text:
                t_full = _encode_slot(self.text_encoder, text["full"])
            else:
                t_full = t_nat  # degenerate
            return t_nat, t_qty, t_loc, t_full
        # legacy single prompt
        out = self.text_encoder(text["input_ids"], text["attention_mask"])
        t = out["feature"][-1]
        return t, t, t, t

    def forward(self, data):
        image, text = data
        feats = self._vision_tokens(image)
        t_nat, t_qty, t_loc, _t_full = self._slot_texts(text)

        os32 = feats[3]
        os16 = self.decoder16(os32, feats[2], t_nat)
        os8 = self.decoder8(os16, feats[1], t_qty)
        os4 = self.decoder4(os8, feats[0], t_loc)
        os4 = rearrange(
            os4, "B (H W) C -> B C H W", H=self.spatial_dim[-1], W=self.spatial_dim[-1]
        )
        os1 = self.decoder1(os4)
        return self.out(os1).sigmoid()


def _fuse_txt(a: torch.Tensor, b: torch.Tensor, w_b: float = 0.5) -> torch.Tensor:
    """Token-wise mix of two [B,L,C] BERT features (L must match, typically 24)."""
    w = float(w_b)
    return (1.0 - w) * a + w * b


class LanGuideMedSegHierFull(LanGuideMedSegHier):
    """Hierarchical slots + full-text at the deep/shallow ends.

    Motivation: exclusive slot routing removed location from deep layers and
    underperformed vs full-text baseline. Keep mid-level quantity specialization,
    but restore full prompt where coarse/fine localization needs it.

      decoder16 (deep / first GuideDecoder): **full**
      decoder8  (mid):                         **quantity**
      decoder4  (shallow / last GuideDecoder): **mix(full, location)**
    """

    def __init__(
        self,
        bert_type,
        vision_type,
        project_dim=512,
        *,
        loc_mix: float = 0.5,
    ):
        super().__init__(bert_type, vision_type, project_dim)
        # how much location vs full at the shallow stage (0=full only, 1=location only)
        self.loc_mix = float(loc_mix)

    def forward(self, data):
        image, text = data
        feats = self._vision_tokens(image)
        _t_nat, t_qty, t_loc, t_full = self._slot_texts(text)
        t_shallow = _fuse_txt(t_full, t_loc, self.loc_mix)

        os32 = feats[3]
        os16 = self.decoder16(os32, feats[2], t_full)
        os8 = self.decoder8(os16, feats[1], t_qty)
        os4 = self.decoder4(os8, feats[0], t_shallow)
        os4 = rearrange(
            os4, "B (H W) C -> B C H W", H=self.spatial_dim[-1], W=self.spatial_dim[-1]
        )
        os1 = self.decoder1(os4)
        return self.out(os1).sigmoid()


class _StageSegHead(nn.Module):
    """Lightweight 1×1 head → sigmoid mask at a decoder stage resolution."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels // 2),
            nn.GELU(),
            nn.Conv2d(in_channels // 2, 1, kernel_size=1),
        )

    def forward(self, tokens: torch.Tensor, hw: int) -> torch.Tensor:
        x = rearrange(tokens, "B (H W) C -> B C H W", H=hw, W=hw)
        return self.proj(x).sigmoid()


class LanGuideMedSegHierPyramid(LanGuideMedSegHierFull):
    """Coarse→fine deep supervision on the paper's **3 GuideDecoders**.

    Faithful to Zhong et al.: ConvNeXt still exposes 4 encoder feature maps as
    skips, but text fusion happens only in decoder16 / decoder8 / decoder4
    (ablation Table 2). We do **not** add a 4th GuideDecoder.

    Text routing = ``hier_full`` (deep full · mid quantity · shallow full⊙loc).
    Deep supervision after each GuideDecoder::

      pred16 @ 14×14  — coarse blob / laterality
      pred8  @ 28×28  — multi-area structure
      pred4  @ 56×56  — zone boundaries
      final  @ 224    — pixel mask (SubpixelUpsample, no extra GuideDecoder)
    """

    def __init__(
        self,
        bert_type,
        vision_type,
        project_dim=512,
        *,
        loc_mix: float = 0.5,
        return_stages: bool = True,
    ):
        super().__init__(bert_type, vision_type, project_dim, loc_mix=loc_mix)
        feature_dim = [768, 384, 192, 96]
        self.head16 = _StageSegHead(feature_dim[1])  # 384 @ 14×14
        self.head8 = _StageSegHead(feature_dim[2])  # 192 @ 28×28
        self.head4 = _StageSegHead(feature_dim[3])  # 96  @ 56×56
        self.return_stages = bool(return_stages)

    def forward(self, data):
        image, text = data
        feats = self._vision_tokens(image)
        _t_nat, t_qty, t_loc, t_full = self._slot_texts(text)
        t_shallow = _fuse_txt(t_full, t_loc, self.loc_mix)

        os32 = feats[3]
        os16 = self.decoder16(os32, feats[2], t_full)  # [B, 14*14, 384]
        os8 = self.decoder8(os16, feats[1], t_qty)  # [B, 28*28, 192]
        os4_tok = self.decoder4(os8, feats[0], t_shallow)  # [B, 56*56, 96]

        pred16 = self.head16(os16, self.spatial_dim[1])  # 14
        pred8 = self.head8(os8, self.spatial_dim[2])  # 28
        pred4 = self.head4(os4_tok, self.spatial_dim[3])  # 56

        os4 = rearrange(
            os4_tok,
            "B (H W) C -> B C H W",
            H=self.spatial_dim[-1],
            W=self.spatial_dim[-1],
        )
        os1 = self.decoder1(os4)
        final = self.out(os1).sigmoid()

        if not self.return_stages:
            return final
        stages = {
            "pred16": pred16,
            "pred8": pred8,
            "pred4": pred4,
            "pred_final": final,
        }
        return final, stages


class _StageCosineAlign(nn.Module):
    """Project vis tokens + text → cosine spatial gate + batch InfoNCE."""

    def __init__(self, vis_dim: int, txt_dim: int = 768, align_dim: int = 256):
        super().__init__()
        self.vis_proj = nn.Linear(vis_dim, align_dim)
        self.txt_proj = nn.Linear(txt_dim, align_dim)
        self.vis_to_c = nn.Linear(align_dim, vis_dim)
        self.gamma = nn.Parameter(torch.tensor(0.5))
        self.tau = 0.07

    def forward(self, vis: torch.Tensor, txt: torch.Tensor):
        """
        vis: [B,N,C], txt: [B,L,768]
        returns gated_vis, nce_loss
        """
        t = txt.mean(dim=1)  # [B,768]
        t_a = F.normalize(self.txt_proj(t), dim=-1)  # [B,D]
        v_a = F.normalize(self.vis_proj(vis), dim=-1)  # [B,N,D]
        sim = torch.einsum("bnd,bd->bn", v_a, t_a)  # [B,N]
        attn = torch.softmax(sim / self.tau, dim=-1)
        # broadcast text into visual channels via align space
        t_c = self.vis_to_c(self.txt_proj(t)).unsqueeze(1)  # [B,1,C]
        gated = vis + self.gamma * attn.unsqueeze(-1) * t_c

        # InfoNCE on global pooled features
        v_g = F.normalize(self.vis_proj(vis.mean(dim=1)), dim=-1)
        logits = (v_g @ t_a.t()) / self.tau
        labels = torch.arange(vis.size(0), device=vis.device)
        nce = 0.5 * (
            F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)
        )
        return gated, nce


class LanGuideMedSegHierCosine(LanGuideMedSegHier):
    """Hier injection + per-stage cosine gate / InfoNCE auxiliary."""

    def __init__(self, bert_type, vision_type, project_dim=512):
        super().__init__(bert_type, vision_type, project_dim)
        feature_dim = [768, 384, 192, 96]
        self.align16 = _StageCosineAlign(feature_dim[0])
        self.align8 = _StageCosineAlign(feature_dim[1])
        self.align4 = _StageCosineAlign(feature_dim[2])

    def forward(self, data) -> Tuple[torch.Tensor, torch.Tensor]:
        image, text = data
        feats = self._vision_tokens(image)
        t_nat, t_qty, t_loc, _t_full = self._slot_texts(text)

        os32 = feats[3]
        os32_g, nce16 = self.align16(os32, t_nat)
        os16 = self.decoder16(os32_g, feats[2], t_nat)

        os16_g, nce8 = self.align8(os16, t_qty)
        os8 = self.decoder8(os16_g, feats[1], t_qty)

        os8_g, nce4 = self.align4(os8, t_loc)
        os4 = self.decoder4(os8_g, feats[0], t_loc)

        os4 = rearrange(
            os4, "B (H W) C -> B C H W", H=self.spatial_dim[-1], W=self.spatial_dim[-1]
        )
        os1 = self.decoder1(os4)
        out = self.out(os1).sigmoid()
        aux = (nce16 + nce8 + nce4) / 3.0
        return out, aux
