#!/usr/bin/env python3
"""Train ECMA on text/official-visual-prompt alignment before decoder tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from matsam3 import ECMA


def encode_visual(model, processor, image, box):
    from scripts.run_emps_baseline import encode_official_visual_exemplar
    return encode_official_visual_exemplar(model, processor, image, box)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--max-samples", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    model = build_sam3_image_model(checkpoint_path=str(args.checkpoint), load_from_HF=False, device="cuda", eval_mode=True)
    processor = Sam3Processor(model, confidence_threshold=0.1)
    adapter = ECMA().cuda().train()
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=1e-4)
    with args.manifest.open(encoding="utf-8") as f:
        samples = [json.loads(x) for x in f if x.strip()][: args.max_samples]

    pairs = []
    for sample in samples:
        image = Image.open(sample["image"]).convert("RGB")
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            text = model.backbone.forward_text([sample["class_name"]], device="cuda")
            visual = encode_visual(model, processor, image, sample["exemplar_box"])
            lf = text["language_features"]
            print("raw_language_shape", tuple(lf.shape))
            # SAM3 language memory is [L,B,D] in the released model. Keep the
            # prompt/batch axis and pool only token axis; assert the 256-d
            # interface before constructing ECMA pairs.
            if lf.ndim != 3:
                raise ValueError(f"unexpected language feature shape: {tuple(lf.shape)}")
            if lf.shape[-1] == 256:
                # [L, B, D] -> [B, D]; retain the batch axis so that a
                # one-sample pair is still concatenated as [N, D].
                text_vec = lf.mean(dim=0)
            elif lf.shape[1] == 256:
                # [L, D, B] -> [D, B] is not the released layout, but keep a
                # defensive path and normalize it to [B, D].
                text_vec = lf.mean(dim=0).transpose(0, 1)
            else:
                raise ValueError(f"cannot find 256-d language axis in {tuple(lf.shape)}")
            visual_vec = visual if visual.ndim == 2 else visual.unsqueeze(0)
            if text_vec.ndim != 2 or text_vec.shape[-1] != 256:
                raise ValueError(f"normalized text pair must be [B,256], got {tuple(text_vec.shape)}")
            if visual_vec.ndim != 2 or visual_vec.shape[-1] != 256:
                raise ValueError(f"normalized visual pair must be [B,256], got {tuple(visual_vec.shape)}")
            print("pair_shapes", tuple(lf.shape), tuple(text_vec.shape), tuple(visual_vec.shape))
            pairs.append((text_vec.float(), visual_vec.float()))

    history = []
    for step in range(args.steps):
        text = torch.cat([x[0] for x in pairs], dim=0)
        visual = torch.cat([x[1] for x in pairs], dim=0)
        aligned = adapter(text.unsqueeze(1), visual.unsqueeze(1)).squeeze(1)
        z = F.normalize(aligned, dim=-1)
        target = F.normalize(visual, dim=-1)
        logits = z @ target.t() / 0.07
        labels = torch.arange(logits.shape[0], device=logits.device)
        loss = F.cross_entropy(logits, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        history.append(float(loss))
        if step == 0 or (step + 1) % 5 == 0:
            print(f"step={step + 1} loss={loss.item():.5f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": adapter.state_dict(), "history": history}, args.output)
    print("saved", args.output, "initial_loss", history[0], "final_loss", history[-1])


if __name__ == "__main__":
    main()
