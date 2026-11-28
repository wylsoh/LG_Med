"""Optional bridge from the prompt agent to LanGuideMedSeg.

Requires the project training dependencies (torch, transformers, monai, ...).
Kept separate so ``demo_agent_loop.py`` stays runnable with stdlib + numpy only.
"""

from __future__ import annotations

from typing import Any, Optional


def build_segment_fn(
    checkpoint: str,
    bert_type: str,
    vision_type: str,
    project_dim: int = 768,
    device: str = "cpu",
):
    """Return ``(image_ndarray, prompt_str) -> mask_ndarray`` for AgentPromptLoop.

    Example::

        from agent_prompt.loop import AgentPromptLoop, LoopConfig
        from agent_prompt.langguide_bridge import build_segment_fn

        seg = build_segment_fn(
            checkpoint="./save_model/medseg.ckpt",
            bert_type="./lib/BiomedVLP-CXR-BERT-specialized",
            vision_type="./lib/convnext-tiny-224",
        )
        loop = AgentPromptLoop(LoopConfig(max_rounds=2), segment_fn=seg)
    """
    import numpy as np
    import torch
    from einops import rearrange
    from transformers import AutoTokenizer

    from engine.wrapper import LanGuideMedSegWrapper

    class _Args:
        pass

    args = _Args()
    args.bert_type = bert_type
    args.vision_type = vision_type
    args.project_dim = project_dim
    args.lr = 3e-4

    model = LanGuideMedSegWrapper(args)
    ckpt = torch.load(checkpoint, map_location="cpu")
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    model.to(device)

    tokenizer = AutoTokenizer.from_pretrained(bert_type, trust_remote_code=True)

    @torch.no_grad()
    def segment_fn(image: Any, prompt: str):
        img = np.asarray(image, dtype=np.float32)
        if img.ndim == 2:
            img = img[None, ...]
        if img.ndim == 3 and img.shape[-1] in (1, 3):
            img = np.transpose(img, (2, 0, 1))
        if img.max() > 1.5:
            img = img / 255.0
        # ensure 3-channel
        if img.shape[0] == 1:
            img = np.repeat(img, 3, axis=0)
        tensor = torch.from_numpy(img).unsqueeze(0).float().to(device)

        tok = tokenizer.encode_plus(
            prompt,
            padding="max_length",
            max_length=24,
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text = {
            "input_ids": tok["input_ids"].to(device),
            "attention_mask": tok["attention_mask"].to(device),
        }
        pred = model.model([tensor, text])
        mask = pred.squeeze().detach().cpu().numpy()
        return mask

    return segment_fn
