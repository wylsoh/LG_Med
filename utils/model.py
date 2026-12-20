from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from .layers import GuideDecoder
from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.upsample import SubpixelUpsample
from transformers import AutoConfig, AutoModel


def _stat_matched_reinit(module: nn.Module, seed: int = 42) -> int:
    """Re-init parameters with N(μ, σ) matching each tensor's pretrained stats.

    Destroys spatial / channel structure while preserving first- and second-order
    moments — Exp2 A3 probe for “are ImageNet weights only useful as statistics?”.
    """
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    n = 0
    with torch.no_grad():
        for p in module.parameters():
            if not torch.is_floating_point(p.data):
                continue
            flat = p.data.detach().float().cpu().view(-1)
            if flat.numel() == 0:
                continue
            mu = flat.mean()
            std = flat.std().clamp_min(1e-6)
            noise = torch.randn(flat.shape, generator=g)
            noise = (noise - noise.mean()) / noise.std().clamp_min(1e-6)
            p.data.copy_((noise * std + mu).to(dtype=p.dtype).view_as(p.data))
            n += 1
    return n


class BERTModel(nn.Module):

    def __init__(self, bert_type, project_dim):

        super(BERTModel, self).__init__()

        self.model = AutoModel.from_pretrained(bert_type,output_hidden_states=True,trust_remote_code=True)
        self.project_head = nn.Sequential(             
            nn.Linear(768, project_dim),
            nn.LayerNorm(project_dim),             
            nn.GELU(),             
            nn.Linear(project_dim, project_dim)
        )
        # freeze the parameters
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, input_ids, attention_mask):

        output = self.model(input_ids=input_ids, attention_mask=attention_mask,output_hidden_states=True,return_dict=True)
        # get 1+2+last layer
        last_hidden_states = torch.stack([output['hidden_states'][1], output['hidden_states'][2], output['hidden_states'][-1]]) # n_layer, batch, seqlen, emb_dim
        embed = last_hidden_states.permute(1,0,2,3).mean(2).mean(1) # pooling
        embed = self.project_head(embed)

        return {'feature':output['hidden_states'],'project':embed}

class VisionModel(nn.Module):

    def __init__(
        self,
        vision_type,
        project_dim,
        vision_init: str = "imagenet",
        vision_init_seed: int = 42,
    ):
        super(VisionModel, self).__init__()

        init = str(vision_init or "imagenet").lower().strip()
        seed = int(vision_init_seed if vision_init_seed is not None else 42)
        self.vision_init = init

        if init in ("random", "scratch", "none"):
            # Build architecture from local config, then apply HF weight init (no IN load).
            cfg = AutoConfig.from_pretrained(vision_type)
            torch.manual_seed(seed)
            self.model = AutoModel.from_config(cfg)
            # Some transformers builds still attach name_or_path; force module re-init.
            if hasattr(self.model, "_init_weights"):
                self.model.apply(self.model._init_weights)
            print(
                f"[vision] init=random (from_config+_init_weights) seed={seed} path={vision_type}",
                flush=True,
            )
        elif init in ("imagenet", "in", "pretrained", "default"):
            self.model = AutoModel.from_pretrained(vision_type, output_hidden_states=True)
            print(f"[vision] init=imagenet from_pretrained path={vision_type}", flush=True)
        elif init in (
            "imagenet_stat_shuffle",
            "stat_shuffle",
            "stat_reinit",
            "a3",
        ):
            self.model = AutoModel.from_pretrained(vision_type, output_hidden_states=True)
            n = _stat_matched_reinit(self.model, seed=seed)
            print(
                f"[vision] init=imagenet_stat_shuffle seed={seed} "
                f"reinitialized_tensors={n} path={vision_type}",
                flush=True,
            )
        elif init in ("medical", "radimagenet", "med"):
            raise FileNotFoundError(
                "vision_init=medical requested but no ConvNeXt-Tiny medical "
                "checkpoint is wired. See experiments/EXP2_VISION_INIT.md (A2 skipped)."
            )
        else:
            raise ValueError(f"Unknown vision_init={vision_init!r}")

        self.project_head = nn.Linear(768, project_dim)
        self.spatial_dim = 768

    def forward(self, x):

        output = self.model(x, output_hidden_states=True)
        embeds = output['pooler_output'].squeeze()
        project = self.project_head(embeds)

        return {"feature":output['hidden_states'], "project":project}


class DiseasePromptBias(nn.Module):
    """Lightweight additive bias for pneumonia vs opacity prompts.

    Does not change the public forward signature: inspects ``input_ids`` for
    known subword pieces and adds a learnable [B,1,C] shift to the last-layer
    text hidden states. Missing keywords → zero contribution.
    """

    def __init__(self, bert_type: str, hidden_dim: int = 768):
        super().__init__()
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(bert_type, trust_remote_code=True)
        pneu, opac = set(), set()
        for w in ("pneumonia", "Pneumonia", "pneu"):
            pneu.update(tok.encode(w, add_special_tokens=False))
        for w in ("opacity", "Opacity", "opacities"):
            opac.update(tok.encode(w, add_special_tokens=False))
        self.register_buffer(
            "pneumonia_ids", torch.tensor(sorted(pneu), dtype=torch.long)
        )
        self.register_buffer(
            "opacity_ids", torch.tensor(sorted(opac), dtype=torch.long)
        )
        self.bias = nn.Parameter(torch.zeros(2, hidden_dim))
        nn.init.normal_(self.bias, std=0.01)

    def forward(self, text_hidden: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        # text_hidden: [B, L, C] (last BERT layer)
        def _hit(ids_buf: torch.Tensor) -> torch.Tensor:
            hits = torch.zeros(input_ids.size(0), device=input_ids.device, dtype=torch.bool)
            if ids_buf.numel() == 0:
                return hits.float()
            for tid in ids_buf.tolist():
                hits |= (input_ids == int(tid)).any(dim=1)
            return hits.float()

        p = _hit(self.pneumonia_ids).unsqueeze(-1).unsqueeze(-1)  # B,1,1
        o = _hit(self.opacity_ids).unsqueeze(-1).unsqueeze(-1)
        shift = p * self.bias[0].view(1, 1, -1) + o * self.bias[1].view(1, 1, -1)
        return text_hidden + shift


class LanGuideMedSeg(nn.Module):

    def __init__(
        self,
        bert_type,
        vision_type,
        project_dim=512,
        vision_init: str = "imagenet",
        vision_init_seed: int = 42,
        n_guide_decoders: int = 3,
        skip_fuse: str = "none",
        disease_bias: bool = False,
        loc_con_gate: bool = False,
        loc_con_dim: int = 256,
        loc_gate_off: bool = False,
    ):

        super(LanGuideMedSeg, self).__init__()

        n = int(n_guide_decoders)
        if n not in (1, 2, 3):
            raise ValueError(f"n_guide_decoders must be 1/2/3, got {n_guide_decoders}")
        self.n_guide_decoders = n
        self.skip_fuse = str(skip_fuse or "none").lower().strip()
        self.disease_bias_enabled = bool(disease_bias)

        self.encoder = VisionModel(
            vision_type,
            project_dim,
            vision_init=vision_init,
            vision_init_seed=vision_init_seed,
        )
        self.text_encoder = BERTModel(bert_type, project_dim)

        self.spatial_dim = [7,14,28,56]    # 224*224
        feature_dim = [768,384,192,96]

        # Paper Table-2 style: guide the finest N stages; deeper stages stay UnetrUp-only.
        # n=3 → all guided; n=2 → decoder8+4; n=1 → decoder4 only.
        guide16 = n >= 3
        guide8 = n >= 2
        guide4 = n >= 1
        # apply deep skip-fuse on the finest guided stage(s) for boundary detail
        fuse16 = self.skip_fuse if guide16 else "none"
        fuse8 = self.skip_fuse if guide8 else "none"
        fuse4 = self.skip_fuse if guide4 else "none"

        self.decoder16 = GuideDecoder(
            feature_dim[0], feature_dim[1], self.spatial_dim[0], 24,
            use_guide=guide16, skip_fuse=fuse16,
        )
        self.decoder8 = GuideDecoder(
            feature_dim[1], feature_dim[2], self.spatial_dim[1], 12,
            use_guide=guide8, skip_fuse=fuse8,
        )
        self.decoder4 = GuideDecoder(
            feature_dim[2], feature_dim[3], self.spatial_dim[2], 9,
            use_guide=guide4, skip_fuse=fuse4,
        )
        self.decoder1 = SubpixelUpsample(2,feature_dim[3],24,4)
        self.out = UnetOutBlock(2, in_channels=24, out_channels=1)

        self.disease_bias = (
            DiseasePromptBias(bert_type, hidden_dim=768) if self.disease_bias_enabled else None
        )
        self.loc_con_gate = bool(loc_con_gate)
        self.loc_gate_off = bool(loc_gate_off)
        if self.loc_con_gate:
            d = int(loc_con_dim or 256)
            # 3x3 grid preserves left/right & upper/middle/lower and is symmetric under .T
            self.zone_vis_conv = nn.Sequential(
                nn.Conv2d(feature_dim[0], 128, kernel_size=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
            )
            self.zone_vis_pool = nn.AdaptiveAvgPool2d((3, 3))
            self.zone_vis_mlp = nn.Sequential(
                nn.Linear(128 * 9, d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Linear(d, d),
            )
            self.zone_txt_mlp = nn.Sequential(
                nn.Linear(768, d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Linear(d, d),
            )
            # Monotonic similarity gate: sigmoid(softplus(scale_raw) * cos + bias)
            self.gate_scale_raw = nn.Parameter(torch.tensor(5.0))
            self.gate_bias = nn.Parameter(torch.tensor(0.0))
        print(
            f"[decoder] n_guide={n} skip_fuse={self.skip_fuse} "
            f"disease_bias={self.disease_bias_enabled} "
            f"loc_con_gate={self.loc_con_gate} gate_off={self.loc_gate_off}",
            flush=True,
        )

    def _encode_zone_visual(self, f4_map: torch.Tensor) -> torch.Tensor:
        z = self.zone_vis_pool(self.zone_vis_conv(f4_map)).flatten(1)
        return F.normalize(self.zone_vis_mlp(z), dim=-1)

    def _encode_zone_text(self, txt: torch.Tensor, attn_mask: torch.Tensor):
        # Content tokens only (exclude [CLS] at 0 and trailing [SEP] at last active pos)
        lengths = attn_mask.sum(dim=1)
        has_txt = lengths > 2
        B, L, _ = txt.shape
        pos = torch.arange(L, device=txt.device).unsqueeze(0)
        content_mask = (pos > 0) & (pos < (lengths.unsqueeze(1) - 1)) & (attn_mask > 0)
        denom = content_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
        pooled = (txt * content_mask.unsqueeze(-1).float()).sum(dim=1) / denom
        t_emb = F.normalize(self.zone_txt_mlp(pooled), dim=-1)
        return t_emb, has_txt

    def compute_gate(
        self, v_emb: torch.Tensor, t_emb: torch.Tensor, has_txt: torch.Tensor
    ):
        cos = (v_emb * t_emb).sum(dim=-1)
        if self.loc_gate_off:
            gate = has_txt.float()
            return cos, gate.view(-1, 1, 1)
        scale = F.softplus(self.gate_scale_raw)
        gate_raw = torch.sigmoid(scale * cos + self.gate_bias)
        gate = gate_raw * has_txt.float()
        return cos, gate.view(-1, 1, 1)

    def decode_from_features(
        self,
        image_features,
        txt: torch.Tensor,
        gate: Optional[torch.Tensor] = None,
        return_feat: bool = False,
    ):
        os32 = image_features[3]
        os16 = self.decoder16(os32, image_features[2], txt, gate=gate)
        os8 = self.decoder8(os16, image_features[1], txt, gate=gate)
        os4 = self.decoder4(os8, image_features[0], txt, gate=gate)
        os4 = rearrange(
            os4, 'B (H W) C -> B C H W', H=self.spatial_dim[-1], W=self.spatial_dim[-1]
        )
        os1 = self.decoder1(os4)
        out = self.out(os1).sigmoid()
        if return_feat:
            return out, os1
        return out

    def forward(self, data, return_feat: bool = False, return_gate_info: bool = False):

        image, text = data
        if image.shape[1] == 1:   
            image = repeat(image,'b 1 h w -> b c h w',c=3)

        image_output = self.encoder(image)
        image_features, image_project = image_output['feature'], image_output['project']
        text_output = self.text_encoder(text['input_ids'],text['attention_mask'])
        text_embeds, text_project = text_output['feature'],text_output['project']

        txt = text_embeds[-1]
        if self.disease_bias is not None:
            txt = self.disease_bias(txt, text['input_ids'])

        f4_map = image_features[-1] if len(image_features[0].shape) == 4 else None
        if len(image_features[0].shape) == 4: 
            image_features = image_features[1:]  # 4 8 16 32   convnext: Embedding + 4 layers feature map
            image_features = [rearrange(item,'b c h w -> b (h w) c') for item in image_features] 

        if self.loc_con_gate:
            v_emb = self._encode_zone_visual(f4_map)
            t_emb, has_txt = self._encode_zone_text(txt, text['attention_mask'])
            cos, gate = self.compute_gate(v_emb, t_emb, has_txt)
            dec = self.decode_from_features(image_features, txt, gate=gate, return_feat=return_feat)
            if return_gate_info:
                out = dec[0] if return_feat else dec
                info = {
                    "v_emb": v_emb,
                    "t_emb": t_emb,
                    "cos": cos,
                    "gate": gate.view(-1),
                    "has_txt": has_txt,
                    "img_feats": image_features,
                    "txt": txt,
                }
                return out, info
            return dec

        return self.decode_from_features(image_features, txt, gate=None, return_feat=return_feat)


class LanGuideMedSegStage4(nn.Module):
    """Paper LanGuide + a 4th GuideDecoder at 56→112 before the final upsample.

    Motivation: hard cases are tiny focal lesions; the stock model drops text
    guidance after 56×56 and jumps ×4 with SubpixelUpsample only. An extra
    text-conditioned stage at 112×112 keeps language–vision fusion closer to
    pixel scale. ConvNeXt has no native 112 skip → bilinear-upsample the 56
    stem map and 1×1-project channels.

    Safeguards vs naive 4th stage:
      - fine GuideDecoder **disables self-attn** (56² tokens would be ~16× cost
        of paper's finest stage); keeps cheap text cross-attn only
      - ``guide_scale_init`` near 0 so text does not dominate early training
      - prefer ``init_ckpt`` of a 3-stage run (shared encoder/decoders) + smaller bs
    """

    def __init__(
        self,
        bert_type,
        vision_type,
        project_dim=512,
        *,
        fine_use_self_attn: bool = False,
        fine_guide_scale_init: float = 0.1,
    ):
        super().__init__()

        self.encoder = VisionModel(vision_type, project_dim)
        self.text_encoder = BERTModel(bert_type, project_dim)

        # 7 → 14 → 28 → 56 → 112 → 224
        self.spatial_dim = [7, 14, 28, 56, 112]
        feature_dim = [768, 384, 192, 96, 48]

        self.decoder16 = GuideDecoder(feature_dim[0], feature_dim[1], self.spatial_dim[0], 24)
        self.decoder8 = GuideDecoder(feature_dim[1], feature_dim[2], self.spatial_dim[1], 12)
        self.decoder4 = GuideDecoder(feature_dim[2], feature_dim[3], self.spatial_dim[2], 9)
        # NEW stage: 56 (96ch) → 112 (48ch); soft text gate, no self-attn by default
        self.decoder2 = GuideDecoder(
            feature_dim[3],
            feature_dim[4],
            self.spatial_dim[3],
            9,
            use_self_attn=fine_use_self_attn,
            guide_scale_init=fine_guide_scale_init,
        )
        self.skip112_proj = nn.Conv2d(feature_dim[3], feature_dim[4], kernel_size=1)
        # zero-init skip proj → start as "no extra high-res skip signal"
        nn.init.zeros_(self.skip112_proj.weight)
        nn.init.zeros_(self.skip112_proj.bias)
        # 112 → 224 (×2), was ×4 from 56 in the 3-stage paper model
        self.decoder1 = SubpixelUpsample(2, feature_dim[4], 24, 2)
        self.out = UnetOutBlock(2, in_channels=24, out_channels=1)

    def forward(self, data):
        image, text = data
        if image.shape[1] == 1:
            image = repeat(image, "b 1 h w -> b c h w", c=3)

        image_output = self.encoder(image)
        image_features = image_output["feature"]
        text_output = self.text_encoder(text["input_ids"], text["attention_mask"])
        text_embeds = text_output["feature"]

        if len(image_features[0].shape) == 4:
            image_features = image_features[1:]
            image_features = [rearrange(item, "b c h w -> b (h w) c") for item in image_features]

        txt = text_embeds[-1]
        os32 = image_features[3]
        os16 = self.decoder16(os32, image_features[2], txt)
        os8 = self.decoder8(os16, image_features[1], txt)
        os4 = self.decoder4(os8, image_features[0], txt)

        # synthetic 112 skip from 56 stem
        skip56 = rearrange(
            image_features[0],
            "B (H W) C -> B C H W",
            H=self.spatial_dim[3],
            W=self.spatial_dim[3],
        )
        skip112 = F.interpolate(skip56, scale_factor=2, mode="bilinear", align_corners=False)
        skip112 = self.skip112_proj(skip112)
        skip112 = rearrange(skip112, "B C H W -> B (H W) C")

        os2 = self.decoder2(os4, skip112, txt)
        os2 = rearrange(
            os2,
            "B (H W) C -> B C H W",
            H=self.spatial_dim[4],
            W=self.spatial_dim[4],
        )
        os1 = self.decoder1(os2)
        return self.out(os1).sigmoid()


class SpaLexHallucinator(nn.Module):
    """Spatial-to-Lexicon Semantic Hallucinator for text-free inference.

    Extracts M=24 semantic token slots from spatial visual features via
    cross-attention (preserving multi-lesion spatial layout, unlike global-pool
    retrieval) and grounds each slot as a soft combination of an offline
    CXR-BERT token-level lexicon D [P, 768].
    """

    def __init__(
        self,
        num_tokens: int = 24,
        dim: int = 768,
        num_heads: int = 8,
        spatial_hw: int = 7,
        lexicon_path: Optional[str] = None,
        use_lexicon: bool = True,
        learnable_lexicon: bool = False,
        spatial_mode: str = "spatial",
        tau: float = 0.1,
    ):
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.dim = int(dim)
        self.spatial_hw = int(spatial_hw)
        self.use_lexicon = bool(use_lexicon)
        self.spatial_mode = str(spatial_mode or "spatial").lower().strip()
        self.tau = float(tau)

        self.queries = nn.Parameter(torch.randn(1, self.num_tokens, self.dim) * 0.02)
        self.pos_2d = nn.Parameter(
            torch.randn(1, self.spatial_hw * self.spatial_hw, self.dim) * 0.02
        )
        self.norm_q = nn.LayerNorm(self.dim)
        self.norm_kv = nn.LayerNorm(self.dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.dim, num_heads=int(num_heads), batch_first=True
        )
        self.norm_ffn = nn.LayerNorm(self.dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim),
        )

        self.lex_proj = nn.Linear(self.dim, self.dim) if self.use_lexicon else None
        if self.use_lexicon:
            if lexicon_path:
                blob = torch.load(lexicon_path, map_location="cpu")
                lex = blob["lexicon"] if isinstance(blob, dict) and "lexicon" in blob else blob
                lex = lex.float()
            else:
                lex = torch.randn(64, self.dim) * 0.02
            if learnable_lexicon:
                self.lexicon = nn.Parameter(lex)
            else:
                self.register_buffer("lexicon", lex)
        else:
            self.lexicon = None

    def forward(self, vis_tokens: torch.Tensor, return_attn: bool = False):
        # vis_tokens: [B, N, C] where N=H*W (default 49), C=768
        B, N, C = vis_tokens.shape
        if self.spatial_mode == "global":
            kv = vis_tokens.mean(dim=1, keepdim=True)
        else:
            if N == self.pos_2d.size(1):
                pos = self.pos_2d
            else:
                hw = int(round(N ** 0.5))
                pos_map = rearrange(
                    self.pos_2d, "1 (h w) c -> 1 c h w", h=self.spatial_hw, w=self.spatial_hw
                )
                pos_map = F.interpolate(pos_map, size=(hw, hw), mode="bilinear", align_corners=False)
                pos = rearrange(pos_map, "1 c h w -> 1 (h w) c")
            kv = vis_tokens + pos

        q = self.queries.expand(B, -1, -1)
        q_n = self.norm_q(q)
        kv_n = self.norm_kv(kv)
        h = q + self.cross_attn(q_n, kv_n, kv_n, need_weights=False)[0]
        h = h + self.ffn(self.norm_ffn(h))

        if not self.use_lexicon or self.lexicon is None:
            return (h, None) if return_attn else h

        q_lex = F.normalize(self.lex_proj(h), dim=-1)
        d_norm = F.normalize(self.lexicon, dim=-1)
        attn = F.softmax((q_lex @ d_norm.t()) / self.tau, dim=-1)
        t_hat = attn @ self.lexicon
        return (t_hat, attn) if return_attn else t_hat


class LanGuideMedSegSpaLex(LanGuideMedSeg):
    """LanGuideMedSeg + SpaLex for text-free inference & privileged-text training.

    - Eval/test: strictly image-only single forward (ignores text completely).
    - Train: runs image-only student path; if privileged GT text is present and
      distill is enabled, computes stop-grad teacher decoder behavior & semantic
      manifold alignment loss returned as aux scalar.
    """

    def __init__(
        self,
        bert_type,
        vision_type,
        project_dim=768,
        *,
        lexicon_path: Optional[str] = "./data/spalex_lexicon_p64.pt",
        use_lexicon: bool = True,
        learnable_lexicon: bool = False,
        spatial_mode: str = "spatial",
        spalex_tau: float = 0.1,
        spalex_distill: bool = True,
        spalex_cotrain_teacher: bool = False,
        **kwargs,
    ):
        super().__init__(bert_type, vision_type, project_dim, **kwargs)
        self.spalex = SpaLexHallucinator(
            num_tokens=24,
            dim=768,
            num_heads=8,
            spatial_hw=self.spatial_dim[0],
            lexicon_path=lexicon_path,
            use_lexicon=use_lexicon,
            learnable_lexicon=learnable_lexicon,
            spatial_mode=spatial_mode,
            tau=spalex_tau,
        )
        self.spalex_distill = bool(spalex_distill)
        self.spalex_cotrain_teacher = bool(spalex_cotrain_teacher)
        print(
            f"[spalex] use_lexicon={use_lexicon} learnable={learnable_lexicon} "
            f"spatial_mode={spatial_mode} tau={spalex_tau} distill={self.spalex_distill} "
            f"cotrain_teacher={self.spalex_cotrain_teacher} lexicon_path={lexicon_path}",
            flush=True,
        )

    def _decode(self, image_features, txt):
        os32 = image_features[3]
        os16 = self.decoder16(os32, image_features[2], txt)
        os8 = self.decoder8(os16, image_features[1], txt)
        os4 = self.decoder4(os8, image_features[0], txt)
        os4_map = rearrange(
            os4, "B (H W) C -> B C H W", H=self.spatial_dim[-1], W=self.spatial_dim[-1]
        )
        os1 = self.decoder1(os4_map)
        out = self.out(os1).sigmoid()
        return out, (os16, os8, os4), os1

    def forward(self, data, return_feat: bool = False):
        image, text = data
        if image.shape[1] == 1:
            image = repeat(image, "b 1 h w -> b c h w", c=3)

        image_output = self.encoder(image)
        image_features = image_output["feature"]
        if len(image_features[0].shape) == 4:
            image_features = image_features[1:]
            image_features = [rearrange(item, "b c h w -> b (h w) c") for item in image_features]

        # Student (text-free) path — identical at train & test
        t_hat, lex_attn = self.spalex(image_features[3], return_attn=True)
        out_s, (os16_s, os8_s, os4_s), os1_s = self._decode(image_features, t_hat)

        if not self.training or not self.spalex_distill or text is None:
            if return_feat:
                return out_s, os1_s
            return out_s

        # Privileged-text behavioral + permutation-invariant token-set distillation
        attn_mask = text["attention_mask"]
        has_txt = attn_mask.sum(dim=1) > 2  # non-empty caption has >= [CLS] word [SEP]
        if not has_txt.any():
            aux = out_s.new_tensor(0.0)
            return (out_s, aux)

        with torch.no_grad():
            text_output = self.text_encoder(text["input_ids"], attn_mask)
            t_gt = text_output["feature"][-1]
            if self.disease_bias is not None:
                t_gt = self.disease_bias(t_gt, text["input_ids"])

            # Valid content tokens mask (exclude [CLS], [SEP], [PAD])
            content_mask = attn_mask.clone().bool()
            content_mask[:, 0] = False
            lengths = attn_mask.sum(dim=1).long().clamp_min(1) - 1
            content_mask[torch.arange(content_mask.size(0), device=content_mask.device), lengths] = False

        if self.spalex_cotrain_teacher:
            # Co-train shared encoder + GuideDecoder on privileged GT text too
            out_t, (os16_t, os8_t, os4_t), _ = self._decode(image_features, t_gt)
        else:
            with torch.no_grad():
                out_t, (os16_t, os8_t, os4_t), _ = self._decode(image_features, t_gt)

        m = has_txt
        # 1. Permutation-invariant bidirectional Chamfer token-set alignment
        th_n = F.normalize(t_hat[m], dim=-1)          # [Bm, 24, 768]
        tg_n = F.normalize(t_gt[m], dim=-1)           # [Bm, L, 768]
        cm = content_mask[m]                          # [Bm, L] bool
        sim = torch.bmm(th_n, tg_n.transpose(1, 2))   # [Bm, 24, L]
        # Recall: every valid GT token must be covered by at least one predicted slot
        sim_recall = sim.max(dim=1).values            # [Bm, L]
        l_recall = ((1.0 - sim_recall) * cm.float()).sum(dim=1) / cm.float().sum(dim=1).clamp_min(1.0)
        # Precision: every predicted slot must match at least one valid GT token
        sim_prec = sim.masked_fill(~cm.unsqueeze(1), -1e4).max(dim=2).values  # [Bm, 24]
        l_prec = (1.0 - sim_prec).mean(dim=1)
        l_set = (l_recall + l_prec).mean()

        # 2. Slot diversity regularizer on lexicon attention (prevents prototype collapse)
        if lex_attn is not None:
            a_n = F.normalize(lex_attn[m], dim=-1)    # [Bm, 24, P]
            gram = torch.bmm(a_n, a_n.transpose(1, 2))  # [Bm, 24, 24]
            eye = torch.eye(gram.size(1), device=gram.device, dtype=gram.dtype).unsqueeze(0)
            off_diag = (gram - eye).clamp_min(0.0)
            l_div = (off_diag * off_diag).mean()
        else:
            l_div = out_s.new_tensor(0.0)

        # 3. Multi-scale GuideDecoder behavioral distillation (stop-grad teacher)
        l_feat = (
            (1.0 - F.cosine_similarity(os16_s[m], os16_t[m].detach(), dim=-1)).mean()
            + (1.0 - F.cosine_similarity(os8_s[m], os8_t[m].detach(), dim=-1)).mean()
            + (1.0 - F.cosine_similarity(os4_s[m], os4_t[m].detach(), dim=-1)).mean()
        ) / 3.0
        l_pred = F.binary_cross_entropy(
            out_s[m].clamp(1e-5, 1.0 - 1e-5), out_t[m].detach().clamp(1e-5, 1.0 - 1e-5)
        )
        aux = 1.0 * l_set + 0.5 * l_div + 1.0 * l_feat + 0.5 * l_pred
        if self.spalex_cotrain_teacher:
            return out_s, {"distill": aux, "teacher_preds": out_t, "has_txt": has_txt}
        return out_s, aux


class LanGuideMedSegBoundPrior(LanGuideMedSeg):
    """Text-free segmentation with continuous side-wise bound regression & Logit-Normal MAP prior.

    Note on QaTa MONAI tensor axes [B, C, H_m, W_m]:
      - dim 2 (H_m): horizontal (0..H/2-1 viewer-left, H/2..H-1 viewer-right)
      - dim 3 (W_m): vertical   (0 top .. W-1 bottom)
    """

    def __init__(self, bert_type, vision_type, project_dim=768, **kwargs):
        super().__init__(bert_type, vision_type, project_dim, **kwargs)
        for p in self.text_encoder.parameters():
            p.requires_grad = False

        self.bound_fuse = nn.Sequential(
            nn.Conv2d(192 + 384 + 768, 128, kernel_size=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.vert_pos = nn.Parameter(torch.randn(1, 256, 28) * 0.02)
        self.side_emb = nn.Parameter(torch.randn(2, 256, 1) * 0.02)
        self.vert_conv1 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 256),
            nn.GELU(),
        )
        self.vert_conv2 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 256),
            nn.GELU(),
        )
        self.vert_attn = nn.Conv1d(256, 1, kernel_size=1)
        self.bound_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 5),
        )
        with torch.no_grad():
            self.bound_head[-1].weight.mul_(0.01)
            # [logit_exist, mu_zc, mu_zs, logvar_zc, logvar_zs] initialized at QaTa empirical prior
            self.bound_head[-1].bias.copy_(
                torch.tensor([2.29, -0.0059, -0.5236, -1.27, -0.36])
            )

        self.token_pool = nn.AdaptiveAvgPool1d(12)
        self.token_proj = nn.Sequential(
            nn.Linear(256 + 7, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Linear(768, 768),
        )
        self.feat_prior_scale = nn.Parameter(torch.tensor(0.0))
        self.map_lambda_raw = nn.Parameter(torch.tensor(-1.5))

        prior_mu = torch.tensor([-0.0059, -0.5236], dtype=torch.float32)
        prior_cov = torch.tensor(
            [[0.2806, -0.1454], [-0.1454, 0.6958]], dtype=torch.float32
        )
        self.register_buffer("prior_mu", prior_mu)
        self.register_buffer("prior_prec", torch.linalg.inv(prior_cov))
        self.register_buffer("prior_logdet", torch.linalg.slogdet(prior_cov)[1])
        print("[bound_prior] text-free side-bound Logit-Normal + MAP prior enabled", flush=True)

    def _predict_bounds_and_prior(self, raw_feats, hw=(224, 224)):
        f28 = raw_feats[2]
        f14 = F.interpolate(raw_feats[3], size=(28, 28), mode="bilinear", align_corners=False)
        f7 = F.interpolate(raw_feats[4], size=(28, 28), mode="bilinear", align_corners=False)
        fused = self.bound_fuse(torch.cat([f28, f14, f7], dim=1))  # [B, 128, 28, 28]

        B = fused.size(0)
        sides_2d = (fused[:, :, :14, :], fused[:, :, 14:, :])
        logit_exists, mus, logvars, token_list = [], [], [], []
        profs = []

        w_grid = torch.linspace(0.0, 1.0, hw[1], device=fused.device, dtype=fused.dtype).view(1, -1)
        for s_idx, f_s in enumerate(sides_2d):
            v = torch.cat([f_s.mean(dim=2), f_s.amax(dim=2)], dim=1)  # [B, 256, 28]
            v = v + self.vert_pos + self.side_emb[s_idx : s_idx + 1]
            v = v + self.vert_conv1(v)
            h = v + self.vert_conv2(v)
            attn = F.softmax(self.vert_attn(h), dim=-1)
            g = (h * attn).sum(dim=-1) + h.mean(dim=-1)
            raw = self.bound_head(g)  # [B, 5]

            le = raw[:, 0]
            mu = raw[:, 1:3]
            lv = raw[:, 3:5].clamp(-6.0, 2.0)
            logit_exists.append(le)
            mus.append(mu)
            logvars.append(lv)

            p_e = torch.sigmoid(le)
            c = torch.sigmoid(mu[:, 0])
            sp = torch.sigmoid(mu[:, 1])
            y_top = (c - 0.5 * sp).clamp(0.0, 1.0)
            y_bot = (c + 0.5 * sp).clamp(0.0, 1.0)
            std = torch.exp(0.5 * lv)
            tau = (0.025 + 0.04 * std.mean(dim=-1).clamp(0.05, 1.5)).view(B, 1)

            prof = (
                p_e.view(B, 1)
                * torch.sigmoid((w_grid - y_top.view(B, 1)) / tau)
                * torch.sigmoid((y_bot.view(B, 1) - w_grid) / tau)
            )
            profs.append(prof)

            h12 = self.token_pool(h).transpose(1, 2)  # [B, 12, 256]
            geo = torch.stack([p_e, c, sp, y_top, y_bot, std[:, 0], std[:, 1]], dim=-1)
            geo12 = geo.unsqueeze(1).expand(-1, 12, -1)
            token_list.append(self.token_proj(torch.cat([h12, geo12], dim=-1)))

        h_grid = torch.linspace(0.0, 1.0, hw[0], device=fused.device, dtype=fused.dtype).view(1, -1, 1)
        right_w = torch.sigmoid((h_grid - 0.5) / 0.02)
        prior_map = ((1.0 - right_w) * profs[0].unsqueeze(1) + right_w * profs[1].unsqueeze(1)).unsqueeze(1)
        t_bound = torch.cat(token_list, dim=1)  # [B, 24, 768]

        info = {
            "bound_logit_exist": torch.stack(logit_exists, dim=1),  # [B, 2]
            "bound_mu": torch.stack(mus, dim=1),                    # [B, 2, 2]
            "bound_logvar": torch.stack(logvars, dim=1),            # [B, 2, 2]
            "prior_map": prior_map,
        }
        return t_bound, prior_map, info

    def compute_bound_loss(self, info: dict, y: torch.Tensor, kl_weight: float = 0.05) -> torch.Tensor:
        logit_exist = info["bound_logit_exist"]
        mu = info["bound_mu"]
        logvar = info["bound_logvar"]

        H_m, W_m = y.shape[-2], y.shape[-1]
        half = H_m // 2
        y_sides = (y[:, 0, :half, :], y[:, 0, half:, :])
        denom_w = float(max(W_m - 1, 1))

        total = y.new_tensor(0.0)
        for s_idx, y_s in enumerate(y_sides):
            mass_w = (y_s > 0.5).float().sum(dim=1)  # [B, W_m]
            area = mass_w.sum(dim=1)
            pos = area >= 10.0
            gt_exist = pos.float()
            l_exist = F.binary_cross_entropy_with_logits(logit_exist[:, s_idx], gt_exist)
            side_loss = l_exist

            if pos.any():
                cdf = mass_w[pos].cumsum(dim=1) / area[pos].unsqueeze(1)
                gt_top = (cdf < 0.02).float().sum(dim=1) / denom_w
                gt_bot = (cdf < 0.98).float().sum(dim=1) / denom_w
                gt_c = (0.5 * (gt_top + gt_bot)).clamp(1e-3, 1.0 - 1e-3)
                gt_sp = (gt_bot - gt_top).clamp(0.02, 1.0 - 1e-3)
                z_gt = torch.stack([torch.logit(gt_c), torch.logit(gt_sp)], dim=-1)

                mu_p = mu[pos, s_idx]
                lv_p = logvar[pos, s_idx]
                var_p = torch.exp(lv_p)
                l_nll = 0.5 * ((z_gt - mu_p).pow(2) / var_p + lv_p).mean()

                pred_c = torch.sigmoid(mu_p[:, 0])
                pred_sp = torch.sigmoid(mu_p[:, 1])
                pred_top = (pred_c - 0.5 * pred_sp).clamp(0.0, 1.0)
                pred_bot = (pred_c + 0.5 * pred_sp).clamp(0.0, 1.0)
                l_box = (
                    F.smooth_l1_loss(pred_top, gt_top, beta=0.05)
                    + F.smooth_l1_loss(pred_bot, gt_bot, beta=0.05)
                )

                diff = mu_p - self.prior_mu
                tr_term = (var_p * self.prior_prec.diag()).sum(dim=-1)
                quad_term = torch.einsum("bi,ij,bj->b", diff, self.prior_prec, diff)
                l_kl = 0.5 * (
                    tr_term + quad_term - 2.0 + self.prior_logdet - lv_p.sum(dim=-1)
                ).mean()

                side_loss = side_loss + 0.5 * l_nll + 2.0 * l_box + float(kl_weight) * l_kl
            total = total + 0.5 * side_loss
        return total

    def forward(self, data, return_feat: bool = False):
        image, _text = data
        if image.shape[1] == 1:
            image = repeat(image, "b 1 h w -> b c h w", c=3)

        hw = (image.shape[-2], image.shape[-1])
        image_output = self.encoder(image)
        raw_feats = image_output["feature"]
        t_bound, prior_map, info = self._predict_bounds_and_prior(raw_feats, hw=hw)

        image_features = [rearrange(item, "b c h w -> b (h w) c") for item in raw_feats[1:]]
        os32 = image_features[3]
        os16 = self.decoder16(os32, image_features[2], t_bound)
        os8 = self.decoder8(os16, image_features[1], t_bound)
        os4 = self.decoder4(os8, image_features[0], t_bound)
        os4_map = rearrange(
            os4, "B (H W) C -> B C H W", H=self.spatial_dim[-1], W=self.spatial_dim[-1]
        )

        m_det = prior_map.detach()
        m56 = F.interpolate(m_det, size=os4_map.shape[-2:], mode="bilinear", align_corners=False)
        os4_map = os4_map * (1.0 + torch.tanh(self.feat_prior_scale) * (m56 - 0.5))

        os1 = self.decoder1(os4_map)
        seg_logits = self.out(os1)
        log_prior = torch.log(m_det.clamp(0.05, 0.99) / 0.35)
        out = torch.sigmoid(seg_logits + F.softplus(self.map_lambda_raw) * log_prior)

        if self.training:
            if return_feat:
                return out, os1
            return out, info
        if return_feat:
            return out, os1
        return out


class LanGuideMedSegAutoProto(LanGuideMedSeg):
    """Text-free segmentation with auto-clustered GT spatial prototypes (Plan A).

    Offline k-means++ (zero manual thresholds) discovers K=8 per-side spatial states
    from train GT masks (0 = empty, 1..7 = vertical shape clusters). At train & test,
    a position-preserving side classifier predicts soft cluster probs p_{b,s} over K
    states, mixing K learnable GuideDecoder token prototypes + K empirical vertical
    prior profiles. Privileged GT cluster supervision is used only during training.
    """

    def __init__(
        self,
        bert_type,
        vision_type,
        project_dim=768,
        *,
        cluster_path: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(bert_type, vision_type, project_dim, **kwargs)
        for p in self.text_encoder.parameters():
            p.requires_grad = False

        import os

        cpath = cluster_path or "./data/auto_spatial_clusters_k8_pct100.pt"
        if not os.path.exists(cpath):
            cpath = "./data/auto_spatial_clusters_k8_pct100.pt"
        blob = torch.load(cpath, map_location="cpu")
        K = int(blob["K"])
        self.num_clusters = K

        self.register_buffer("cluster_centers", blob["centers"].float())   # [K-1, 49]
        self.register_buffer("proto_V224", blob["V224"].float())           # [K, 224]
        self.register_buffer("proto_V24", blob["V24"].float())             # [K, 24]
        self.register_buffer("cluster_prior", blob["prior_pi"].float())    # [K]

        self.proto_fuse = nn.Sequential(
            nn.Conv2d(192 + 384 + 768, 128, kernel_size=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.side_emb = nn.Parameter(torch.randn(2, 256, 1) * 0.02)
        self.vert_pos = nn.Parameter(torch.randn(1, 256, 28) * 0.02)
        self.vert_conv = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        # Flatten 8 ordered vertical strips (apex -> base) to preserve vertical position
        self.cls_head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(128 * 8, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, K),
        )
        with torch.no_grad():
            self.cls_head[-1].weight.mul_(0.02)
            self.cls_head[-1].bias.copy_(blob["prior_pi"].float().clamp_min(1e-4).log())

        # Per-side learnable prototype tokens [side=2, K, 12_tokens, 768]
        self.proto_bank = nn.Parameter(torch.randn(2, K, 12, project_dim) * 0.02)
        self.feat_prior_scale = nn.Parameter(torch.tensor(0.0))
        self.map_lambda_raw = nn.Parameter(torch.tensor(-2.0))
        print(f"[auto_proto] K={K} cluster_path={cpath}", flush=True)

    def _predict_proto(self, raw_feats, hw=(224, 224)):
        f28 = raw_feats[2]
        f14 = F.interpolate(raw_feats[3], size=(28, 28), mode="bilinear", align_corners=False)
        f7 = F.interpolate(raw_feats[4], size=(28, 28), mode="bilinear", align_corners=False)
        fused = self.proto_fuse(torch.cat([f28, f14, f7], dim=1))  # [B, 128, 28, 28]

        sides = (fused[:, :, :14, :], fused[:, :, 14:, :])
        logits_list, tok_list, prof_list = [], [], []
        for s_idx, f_s in enumerate(sides):
            v = torch.cat([f_s.mean(dim=2), f_s.amax(dim=2)], dim=1)  # [B, 256, 28]
            v = v + self.vert_pos + self.side_emb[s_idx : s_idx + 1]
            h = self.vert_conv(v)  # [B, 128, 28]
            strips = F.adaptive_avg_pool1d(h, 8).flatten(1)  # [B, 1024]
            lg = self.cls_head(strips)  # [B, K]
            pr = F.softmax(lg, dim=-1)
            logits_list.append(lg)
            tok_list.append(torch.einsum("bk,kmc->bmc", pr, self.proto_bank[s_idx]))
            prof_list.append(pr @ self.proto_V224)  # [B, 224]

        logits = torch.stack(logits_list, dim=1)  # [B, 2, K]
        probs = F.softmax(logits, dim=-1)
        proto_delta = torch.cat(tok_list, dim=1)  # [B, 24, 768]

        h_grid = torch.linspace(0.0, 1.0, 224, device=fused.device, dtype=fused.dtype).view(1, 224, 1)
        right_w = torch.sigmoid((h_grid - 0.5) / 0.02)
        prior_224 = ((1.0 - right_w) * prof_list[0].unsqueeze(1) + right_w * prof_list[1].unsqueeze(1)).unsqueeze(1)
        if hw != (224, 224):
            prior_map = F.interpolate(prior_224, size=hw, mode="bilinear", align_corners=False)
        else:
            prior_map = prior_224

        return proto_delta, prior_map, {"proto_logits": logits, "proto_probs": probs}

    def compute_proto_loss(self, info: dict, y: torch.Tensor, kl_weight: float = 0.05) -> torch.Tensor:
        logits = info["proto_logits"]  # [B, 2, K]
        probs = info["proto_probs"]    # [B, 2, K]
        B = y.size(0)
        H_m, W_m = y.shape[-2], y.shape[-1]
        half = H_m // 2

        with torch.no_grad():
            yf = (y > 0.5).float()[:, 0]
            sides = torch.stack([yf[:, :half, :], yf[:, half:, :]], dim=1)  # [B, 2, half, W_m]
            row_any = (sides > 0).float().amax(dim=2)  # [B, 2, W_m]
            v24 = F.adaptive_avg_pool1d(row_any.reshape(B * 2, 1, W_m), 24).view(B, 2, 24)
            mass = sides.sum(dim=2)
            m24 = F.adaptive_avg_pool1d(mass.reshape(B * 2, 1, W_m), 24).view(B, 2, 24)
            m24_norm = m24 / m24.sum(dim=-1, keepdim=True).clamp_min(1e-6) * 3.0
            span = row_any.mean(dim=-1, keepdim=True) * 2.0
            desc = torch.cat([v24, m24_norm, span], dim=-1)  # [B, 2, 49]
            empty = sides.sum(dim=(2, 3)) == 0
            dist = torch.cdist(desc.reshape(B * 2, 49), self.cluster_centers)
            tgt = torch.zeros(B * 2, dtype=torch.long, device=y.device)
            pos = ~empty.reshape(-1)
            if pos.any():
                tgt[pos] = 1 + dist[pos].argmin(dim=-1)

        l_ce = F.cross_entropy(logits.reshape(B * 2, self.num_clusters), tgt, label_smoothing=0.03)
        pred_v24 = (probs @ self.proto_V24).clamp(1e-4, 1.0 - 1e-4)
        l_prof = F.binary_cross_entropy(pred_v24, v24)
        p_bar = probs.reshape(B * 2, self.num_clusters).mean(dim=0).clamp(1e-5, 1.0)
        pi = self.cluster_prior.clamp(1e-5, 1.0)
        l_kl = (p_bar * (p_bar.log() - pi.log())).sum()
        return l_ce + 0.5 * l_prof + float(kl_weight) * l_kl

    def forward(self, data, return_feat: bool = False):
        image, text = data
        if image.shape[1] == 1:
            image = repeat(image, "b 1 h w -> b c h w", c=3)

        hw = (image.shape[-2], image.shape[-1])
        with torch.no_grad():
            base_txt = self.text_encoder(text["input_ids"], text["attention_mask"])["feature"][-1]

        image_output = self.encoder(image)
        raw_feats = image_output["feature"]
        proto_delta, prior_map, info = self._predict_proto(raw_feats, hw=hw)
        txt = base_txt + proto_delta

        image_features = [rearrange(item, "b c h w -> b (h w) c") for item in raw_feats[1:]]
        os32 = image_features[3]
        os16 = self.decoder16(os32, image_features[2], txt)
        os8 = self.decoder8(os16, image_features[1], txt)
        os4 = self.decoder4(os8, image_features[0], txt)
        os4_map = rearrange(
            os4, "B (H W) C -> B C H W", H=self.spatial_dim[-1], W=self.spatial_dim[-1]
        )

        m56 = F.interpolate(prior_map, size=os4_map.shape[-2:], mode="bilinear", align_corners=False)
        os4_map = os4_map * (1.0 + torch.tanh(self.feat_prior_scale) * (m56 - 0.5))

        os1 = self.decoder1(os4_map)
        seg_logits = self.out(os1)
        log_prior = torch.log(prior_map.clamp(0.05, 0.99) / 0.35)
        out = torch.sigmoid(seg_logits + F.softplus(self.map_lambda_raw) * log_prior)

        if self.training:
            if return_feat:
                return out, os1
            return out, info
        if return_feat:
            return out, os1
        return out


class LanGuideMedSegScopeDistill(LanGuideMedSeg):
    """Plan B: Cross-modal privileged distillation from frozen GT-text teacher into a text-free student.

    - Student never reads text (neither in train nor in eval): generates 24 pseudo-text tokens
      directly from position-preserving left/right vertical visual features on top of frozen
      empty-prompt tokens.
    - Frozen teacher (loc_lung3_scope, kept outside state_dict) runs only during training on
      (image, scope_caption) to supervise pseudo-text tokens, encoder features, GuideDecoder
      multi-scale features, and soft output logits.
    """

    def __init__(
        self,
        bert_type,
        vision_type,
        project_dim=768,
        *,
        teacher_ckpt: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(bert_type, vision_type, project_dim, **kwargs)
        for p in self.text_encoder.parameters():
            p.requires_grad = False

        with torch.no_grad():
            ids = torch.zeros(1, 24, dtype=torch.long)
            ids[0, 0], ids[0, 1] = 2, 3  # [CLS], [SEP], [PAD]...
            am = torch.zeros(1, 24, dtype=torch.long)
            am[0, :2] = 1
            empty_txt = self.text_encoder(ids, am)["feature"][-1].clone()
        self.register_buffer("empty_txt", empty_txt)  # [1, 24, 768]

        self.prompt_fuse = nn.Sequential(
            nn.Conv2d(192 + 384 + 768, 128, kernel_size=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.side_emb = nn.Parameter(torch.randn(2, 256, 1) * 0.02)
        self.vert_pos = nn.Parameter(torch.randn(1, 256, 28) * 0.02)
        self.vert_conv = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.tok_proj = nn.Sequential(
            nn.LayerNorm(128),
            nn.Dropout(0.2),
            nn.Linear(128, project_dim),
        )
        with torch.no_grad():
            self.tok_proj[-1].weight.mul_(0.02)
            self.tok_proj[-1].bias.zero_()

        import os

        self._teacher_holder = []
        if teacher_ckpt and os.path.exists(teacher_ckpt):
            teacher = LanGuideMedSeg(
                bert_type, vision_type, project_dim,
                vision_init="imagenet", n_guide_decoders=self.n_guide_decoders,
                skip_fuse=self.skip_fuse, disease_bias=False,
            )
            blob = torch.load(teacher_ckpt, map_location="cpu")
            sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
            clean_sd = {k[6:] if k.startswith("model.") else k: v for k, v in sd.items()}
            teacher.load_state_dict(clean_sd, strict=True)
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            self._teacher_holder.append(teacher)
            print(f"[scope_distill] loaded frozen teacher from {teacher_ckpt}", flush=True)
        else:
            print(f"[scope_distill] pure student mode (no teacher loaded: {teacher_ckpt})", flush=True)

    def _visual_prompt(self, raw_feats) -> torch.Tensor:
        f28 = raw_feats[2]
        f14 = F.interpolate(raw_feats[3], size=(28, 28), mode="bilinear", align_corners=False)
        f7 = F.interpolate(raw_feats[4], size=(28, 28), mode="bilinear", align_corners=False)
        fused = self.prompt_fuse(torch.cat([f28, f14, f7], dim=1))  # [B, 128, 28, 28]

        toks = []
        for s_idx, f_s in enumerate((fused[:, :, :14, :], fused[:, :, 14:, :])):
            v = torch.cat([f_s.mean(dim=2), f_s.amax(dim=2)], dim=1)  # [B, 256, 28]
            v = v + self.vert_pos + self.side_emb[s_idx : s_idx + 1]
            h = self.vert_conv(v)  # [B, 128, 28]
            h12 = F.adaptive_avg_pool1d(h, 12).transpose(1, 2)  # [B, 12, 128]
            toks.append(self.tok_proj(h12))  # [B, 12, 768]
        delta = torch.cat(toks, dim=1)  # [B, 24, 768]
        return self.empty_txt + delta

    @torch.no_grad()
    def _teacher_forward(self, image: torch.Tensor, text: dict):
        t_mod = self._teacher_holder[0]
        if next(t_mod.parameters()).device != image.device:
            t_mod.to(image.device)
        t_mod.eval()
        raw_t = t_mod.encoder(image)["feature"]
        f7_t = raw_t[4]
        feats_t = [rearrange(item, "b c h w -> b (h w) c") for item in raw_t[1:]]
        txt_t = t_mod.text_encoder(text["input_ids"], text["attention_mask"])["feature"][-1]
        os16_t = t_mod.decoder16(feats_t[3], feats_t[2], txt_t)
        os8_t = t_mod.decoder8(os16_t, feats_t[1], txt_t)
        os4_t = t_mod.decoder4(os8_t, feats_t[0], txt_t)
        os4_map_t = rearrange(
            os4_t, "B (H W) C -> B C H W", H=t_mod.spatial_dim[-1], W=t_mod.spatial_dim[-1]
        )
        logits_t = t_mod.out(t_mod.decoder1(os4_map_t))
        return f7_t, txt_t, (os16_t, os8_t, os4_t), logits_t

    def forward(self, data, return_feat: bool = False):
        image, text = data
        if image.shape[1] == 1:
            image = repeat(image, "b 1 h w -> b c h w", c=3)

        raw_s = self.encoder(image)["feature"]
        t_hat = self._visual_prompt(raw_s)
        feats_s = [rearrange(item, "b c h w -> b (h w) c") for item in raw_s[1:]]
        os16_s = self.decoder16(feats_s[3], feats_s[2], t_hat)
        os8_s = self.decoder8(os16_s, feats_s[1], t_hat)
        os4_s = self.decoder4(os8_s, feats_s[0], t_hat)
        os4_map_s = rearrange(
            os4_s, "B (H W) C -> B C H W", H=self.spatial_dim[-1], W=self.spatial_dim[-1]
        )
        os1_s = self.decoder1(os4_map_s)
        logits_s = self.out(os1_s)
        out_s = torch.sigmoid(logits_s)

        if not self.training or not self._teacher_holder or text is None:
            if return_feat:
                return out_s, os1_s
            return out_s

        f7_t, txt_t, (os16_t, os8_t, os4_t), logits_t = self._teacher_forward(image, text)

        p_t = torch.sigmoid(logits_t)
        inter = (out_s * p_t).sum(dim=(1, 2, 3))
        l_sdice = (1.0 - (2.0 * inter + 1.0) / (out_s.sum(dim=(1, 2, 3)) + p_t.sum(dim=(1, 2, 3)) + 1.0)).mean()
        T = 2.0
        l_kd_bce = F.binary_cross_entropy_with_logits(logits_s / T, torch.sigmoid(logits_t / T)) * (T * T)
        l_out = 0.5 * l_sdice + 0.5 * l_kd_bce

        l_dec = (
            (1.0 - F.cosine_similarity(os16_s, os16_t, dim=-1)).mean()
            + (1.0 - F.cosine_similarity(os8_s, os8_t, dim=-1)).mean()
            + (1.0 - F.cosine_similarity(os4_s, os4_t, dim=-1)).mean()
        ) / 3.0
        l_enc = (1.0 - F.cosine_similarity(raw_s[4].flatten(2), f7_t.flatten(2), dim=1)).mean()

        am = text["attention_mask"]
        lengths = am.sum(dim=1).long().clamp_min(1) - 1
        cm = am.clone().bool()
        cm[:, 0] = False
        cm[torch.arange(cm.size(0), device=cm.device), lengths] = False
        has_tok = cm.any(dim=1)
        if has_tok.any():
            sim = torch.bmm(
                F.normalize(t_hat[has_tok], dim=-1),
                F.normalize(txt_t[has_tok], dim=-1).transpose(1, 2),
            )
            cm_f = cm[has_tok].float()
            l_rec = ((1.0 - sim.max(dim=1).values) * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp_min(1.0)
            mean_t = (txt_t[has_tok] * cm_f.unsqueeze(-1)).sum(dim=1) / cm_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            l_sent = 1.0 - F.cosine_similarity(t_hat[has_tok].mean(dim=1), mean_t, dim=-1)
            l_tok = 0.5 * l_rec.mean() + 0.5 * l_sent.mean()
        else:
            l_tok = out_s.new_tensor(0.0)

        distill = 0.5 * l_out + 0.5 * l_dec + 0.25 * l_enc + 0.25 * l_tok
        if return_feat:
            return out_s, os1_s
        return out_s, {"scope_distill": distill}



