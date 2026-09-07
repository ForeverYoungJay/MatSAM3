#!/usr/bin/env python3
"""Run reproducible SAM3 zero-shot baselines on EMPS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from matsam3 import (
    DensePrototypeProposer,
    MaterialPromptTranslator,
    MultiScalePrototype,
    SAM3ECMABridge,
    deduplicate_proposals,
    generate_structure_proposals,
    consensus_masks,
)


def binary_iou(pred: np.ndarray, target: np.ndarray) -> float:
    union = np.logical_or(pred, target).sum()
    return float(np.logical_and(pred, target).sum() / union) if union else 1.0


def first_instance_box(instance_map: np.ndarray) -> list[float]:
    labels, counts = np.unique(instance_map[instance_map > 0], return_counts=True)
    if len(labels) == 0:
        raise ValueError("ground-truth instance map is empty")
    label = labels[np.argmax(counts)]
    ys, xs = np.where(instance_map == label)
    h, w = instance_map.shape
    x0, x1 = xs.min() / w, (xs.max() + 1) / w
    y0, y1 = ys.min() / h, (ys.max() + 1) / h
    return [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]


def union_masks(masks: torch.Tensor, height: int, width: int) -> np.ndarray:
    if masks.numel() == 0:
        return np.zeros((height, width), dtype=bool)
    array = masks.detach().cpu().numpy()
    return array.reshape((-1, height, width)).any(axis=0)


def filter_proposals(boxes: torch.Tensor, scores: torch.Tensor, score_threshold: float,
                     iou_threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Score-filter and greedy NMS for normalized cxcywh proposals."""
    if boxes.ndim != 3 or scores.ndim != 2 or boxes.shape[:2] != scores.shape:
        raise ValueError("boxes must be [B,K,4] and scores [B,K]")
    kept_boxes, kept_scores = [], []
    for b in range(boxes.shape[0]):
        order = torch.argsort(scores[b], descending=True)
        order = order[scores[b][order] >= score_threshold]
        if order.numel() == 0:
            order = torch.argmax(scores[b]).view(1)
        selected = []
        while order.numel():
            i = order[0]
            selected.append(i)
            if order.numel() == 1:
                break
            rest = order[1:]
            a = boxes[b, i]
            c1, y1, w1, h1 = a.unbind()
            a_xy = torch.stack((c1 - w1 / 2, y1 - h1 / 2, c1 + w1 / 2, y1 + h1 / 2))
            r = boxes[b, rest]
            rcx, rcy, rw, rh = r.unbind(-1)
            r_xy = torch.stack((rcx - rw / 2, rcy - rh / 2, rcx + rw / 2, rcy + rh / 2), -1)
            inter = (torch.minimum(a_xy[2:], r_xy[:, 2:]) - torch.maximum(a_xy[:2], r_xy[:, :2])).clamp_min(0)
            inter_area = inter[:, 0] * inter[:, 1]
            area_a = w1 * h1
            area_r = rw * rh
            iou = inter_area / (area_a + area_r - inter_area).clamp_min(1e-8)
            order = rest[iou <= iou_threshold]
        idx = torch.stack(selected)
        kept_boxes.append(boxes[b, idx])
        kept_scores.append(scores[b, idx])
    max_k = max(x.shape[0] for x in kept_boxes)
    # Batch size is one in the current SAM3 image processor; pad defensively.
    out_b = boxes.new_zeros((boxes.shape[0], max_k, 4))
    out_s = scores.new_full((scores.shape[0], max_k), -1.0)
    for b, (bb, ss) in enumerate(zip(kept_boxes, kept_scores)):
        out_b[b, :bb.shape[0]] = bb
        out_s[b, :ss.shape[0]] = ss
    return out_b, out_s


def encode_official_visual_exemplar(model, processor, image: Image.Image, box: list[float]) -> torch.Tensor:
    """Use SAM3's own ROIAlign/box-pool visual prompt encoder."""
    ex_state = processor.set_image(crop_from_box(image, box))
    geo_prompt = model._get_dummy_prompt()
    boxes = torch.tensor([[[0.5, 0.5, 1.0, 1.0]]], device="cuda", dtype=torch.float32)
    labels = torch.ones((1, 1), device="cuda", dtype=torch.bool)
    geo_prompt.append_boxes(boxes, labels)
    _, img_feats, img_pos, sizes = model._get_img_feats(
        ex_state["backbone_out"], processor.find_stage.img_ids
    )
    geo_feats, _ = model.geometry_encoder(geo_prompt, img_feats, sizes, img_pos)
    return geo_feats.mean(dim=0)  # [B,256], official visual-prompt space


def crop_from_box(image: Image.Image, box: list[float]) -> Image.Image:
    cx, cy, w, h = box
    px = [int((cx - w / 2) * image.width), int((cy - h / 2) * image.height), int((cx + w / 2) * image.width), int((cy + h / 2) * image.height)]
    return image.crop(tuple(px))


def forward_with_visual_prompt(model, processor, state, visual_embed, visual_mask):
    """Run released SAM3 internals while supplying its supported visual token.

    ``SAM3Image._encode_prompt`` exposes ``visual_prompt_embed`` but the public
    ``forward_grounding`` wrapper currently does not forward that argument.
    Keeping this small adapter here avoids modifying the upstream checkout.
    """
    prompt, prompt_mask, backbone_out = model._encode_prompt(
        state["backbone_out"],
        processor.find_stage,
        state["geometric_prompt"],
        visual_prompt_embed=visual_embed,
        visual_prompt_mask=visual_mask,
    )
    backbone_out, encoder_out, _ = model._run_encoder(
        backbone_out, processor.find_stage, prompt, prompt_mask
    )
    out = {
        "encoder_hidden_states": encoder_out["encoder_hidden_states"],
        "prev_encoder_out": {"encoder_out": encoder_out, "backbone_out": backbone_out},
    }
    out, hs = model._run_decoder(
        memory=out["encoder_hidden_states"],
        pos_embed=encoder_out["pos_embed"],
        src_mask=encoder_out["padding_mask"],
        out=out,
        prompt=prompt,
        prompt_mask=prompt_mask,
        encoder_out=encoder_out,
    )
    model._run_segmentation_heads(
        out=out,
        backbone_out=backbone_out,
        img_ids=processor.find_stage.img_ids,
        vis_feat_sizes=encoder_out["vis_feat_sizes"],
        encoder_hidden_states=out["encoder_hidden_states"],
        prompt=prompt,
        prompt_mask=prompt_mask,
        hs=hs,
    )

    probs = (out["pred_logits"].sigmoid() * out["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)
    keep = probs > processor.confidence_threshold
    masks = out["pred_masks"][keep]
    boxes = out["pred_boxes"][keep]
    probs = probs[keep]
    cx, cy, w, h = boxes.unbind(-1)
    boxes = torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), dim=-1)
    scale = torch.tensor(
        [state["original_width"], state["original_height"]] * 2,
        device=boxes.device,
    )
    boxes = boxes * scale
    masks = torch.nn.functional.interpolate(
        masks.unsqueeze(1),
        (state["original_height"], state["original_width"]),
        mode="bilinear",
        align_corners=False,
    ).sigmoid()
    state.update(
        masks_logits=masks,
        masks=masks > 0.5,
        boxes=boxes,
        scores=probs,
    )
    return state


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("text", "visual-oracle", "sam2-box", "structure-ensemble", "ecma-oracle", "prototype-oracle"), default="text")
    p.add_argument("--ecma-checkpoint", type=Path, default=None,
                   help="Optional trained ECMA state_dict checkpoint")
    p.add_argument("--prompt", default="particle")
    p.add_argument("--material-concept", default=None,
                   help="Translate a materials term into a SAM3 visual prompt")
    p.add_argument("--prompt-variant", type=int, default=0)
    p.add_argument("--ensemble-prompts", default="",
                   help="Comma-separated additional visual prompts; masks are concatenated")
    p.add_argument("--llm-manifest", type=Path, default=None,
                   help="JSONL generated by generate_material_prompts.py")
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--max-samples", type=int, default=1)
    p.add_argument("--split", choices=("train", "val", "test"), default=None)
    p.add_argument("--proposal-topk", type=int, default=1)
    p.add_argument("--proposal-box-size", type=float, default=0.08)
    p.add_argument("--proposal-score-threshold", type=float, default=-1.0)
    p.add_argument("--proposal-nms-iou", type=float, default=1.0)
    p.add_argument("--structure-category", choices=("polycrystalline", "multiphase"), default="multiphase")
    p.add_argument("--structure-grid-side", type=int, default=3)
    p.add_argument("--structure-max-regions", type=int, default=8)
    p.add_argument("--structure-min-area-fraction", type=float, default=0.002)
    p.add_argument("--include-structure-proposals", action="store_true",
                   help="Fuse MatSAM-style geometric proposals with text/LLM prompts")
    p.add_argument("--consensus-iou", type=float, default=0.5,
                   help="Mask IoU threshold for prompt-ensemble clustering")
    p.add_argument("--consensus-min-support", type=int, default=1,
                   help="Minimum number of supporting masks per consensus instance")
    p.add_argument("--consensus-score-threshold", type=float, default=0.0)
    p.add_argument("--consensus-min-area-fraction", type=float, default=1e-4)
    p.add_argument("--consensus-max-area-fraction", type=float, default=0.35)
    args = p.parse_args()
    if args.material_concept:
        translated = MaterialPromptTranslator().translate(
            args.material_concept, variant=args.prompt_variant
        )
        args.prompt = translated.visual_prompt
        print(json.dumps({"material_prompt_translation": translated.to_dict()}))

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = build_sam3_image_model(
        checkpoint_path=str(args.checkpoint),
        load_from_HF=False,
        device="cuda",
        eval_mode=True,
        enable_inst_interactivity=args.mode == "sam2-box",
        compile=False,
    )
    processor = Sam3Processor(model, confidence_threshold=args.threshold)
    bridge = SAM3ECMABridge().cuda().eval() if args.mode == "ecma-oracle" else None
    prototype = MultiScalePrototype().cuda().eval() if args.mode == "prototype-oracle" else None
    proposer = DensePrototypeProposer().cuda().eval() if args.mode == "prototype-oracle" else None
    if bridge is not None and args.ecma_checkpoint is not None:
        payload = torch.load(args.ecma_checkpoint, map_location="cuda")
        bridge.ecma.load_state_dict(payload.get("state_dict", payload), strict=True)
        print(f"loaded ECMA checkpoint: {args.ecma_checkpoint}")

    results = []
    llm_rows = {}
    if args.llm_manifest is not None:
        with args.llm_manifest.open(encoding="utf-8") as f:
            llm_rows = {x["sample_id"]: x for x in (json.loads(line) for line in f if line.strip())}
    with args.manifest.open(encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
    if args.split is not None:
        samples = [s for s in samples if s.get("split") == args.split]
    samples = samples[: args.max_samples]

    for sample in samples:
        image = Image.open(sample["image"]).convert("RGB")
        gt_instances = np.asarray(Image.open(sample["mask"]))
        if sample.get("crop_bottom"):
            crop_bottom = int(sample["crop_bottom"])
            image = image.crop((0, 0, image.width, image.height - crop_bottom))
        # Some datasets store a raw image with a scale-bar strip but already
        # provide a cropped label. Align only when the label is actually
        # larger; never apply crop metadata twice.
        if gt_instances.shape[:2] != (image.height, image.width):
            if gt_instances.shape[0] >= image.height and gt_instances.shape[1] >= image.width:
                gt_instances = gt_instances[: image.height, : image.width]
            else:
                gt_instances = np.asarray(
                    Image.fromarray(gt_instances).resize((image.width, image.height), Image.Resampling.NEAREST)
                )
        # SAM3's released inference configs use BF16 on Ampere. Keeping the
        # whole processor call inside autocast avoids mixed BF16/FP32 matmul
        # errors with older PyTorch builds on Raven.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            state = processor.set_image(image)
            if args.mode == "text":
                llm_visual = llm_rows.get(sample["sample_id"], {}).get("visual", {}).get("visual_descriptions", [])
                prompts = llm_visual or ([args.prompt] + [x.strip() for x in args.ensemble_prompts.split(",") if x.strip()])
                if len(prompts) == 1:
                    output = processor.set_text_prompt(args.prompt, state)
                else:
                    outs = []
                    for prompt in prompts:
                        s = processor.set_image(image)
                        outs.append(processor.set_text_prompt(prompt, s))
                    output = {
                        "masks": torch.cat([x["masks"] for x in outs], dim=0),
                        "scores": torch.cat([x["scores"] for x in outs], dim=0),
                    }
                if args.include_structure_proposals:
                    proposals = deduplicate_proposals(generate_structure_proposals(
                        np.asarray(image),
                        category=args.structure_category,
                        grid_side=args.structure_grid_side,
                        max_regions=args.structure_max_regions,
                        min_area_fraction=args.structure_min_area_fraction,
                    ), iou_threshold=0.85)
                    geometric = []
                    for proposal in proposals:
                        s = processor.set_image(image)
                        geometric.append(processor.add_geometric_prompt(proposal.box, True, s))
                    if geometric:
                        output["masks"] = torch.cat([output["masks"]] + [x["masks"] for x in geometric], dim=0)
                        output["scores"] = torch.cat([output["scores"]] + [x["scores"] for x in geometric], dim=0)
                    print(json.dumps({"structure_proposals": [x.to_dict() for x in proposals]}))
            elif args.mode == "visual-oracle":
                box = sample.get("exemplar_box", first_instance_box(gt_instances))
                output = processor.add_geometric_prompt(box, True, state)
            elif args.mode == "sam2-box":
                box = sample.get("exemplar_box", first_instance_box(gt_instances))
                cx, cy, bw, bh = box
                box_xyxy = np.asarray([
                    (cx - bw / 2) * image.width,
                    (cy - bh / 2) * image.height,
                    (cx + bw / 2) * image.width,
                    (cy + bh / 2) * image.height,
                ], dtype=np.float32)
                masks, quality, _ = model.predict_inst(
                    state,
                    box=box_xyxy,
                    multimask_output=True,
                )
                best = int(np.argmax(quality))
                output = {
                    "masks": torch.as_tensor(masks[best:best + 1], device="cuda"),
                    "scores": torch.as_tensor(quality[best:best + 1], device="cuda"),
                }
            elif args.mode == "structure-ensemble":
                # MatSAM-inspired proposal ensemble: classical microscopy
                # priors provide candidate boxes, while SAM3 still performs
                # the actual segmentation.  This avoids relying on a single
                # arbitrary text prompt for dense/dispersed structures.
                proposals = generate_structure_proposals(
                    np.asarray(image),
                    category=args.structure_category,
                    grid_side=args.structure_grid_side,
                    max_regions=args.structure_max_regions,
                    min_area_fraction=args.structure_min_area_fraction,
                )
                proposals = deduplicate_proposals(proposals, iou_threshold=0.85)
                outs = []
                for proposal in proposals:
                    s = processor.set_image(image)
                    outs.append(processor.add_geometric_prompt(proposal.box, True, s))
                if not outs:
                    raise RuntimeError("structure prompt generation returned no proposals")
                output = {
                    "masks": torch.cat([x["masks"] for x in outs], dim=0),
                    "scores": torch.cat([x["scores"] for x in outs], dim=0),
                }
                print(json.dumps({"structure_proposals": [x.to_dict() for x in proposals]}))
            elif args.mode == "prototype-oracle":
                box = sample.get("exemplar_box", first_instance_box(gt_instances))
                exemplar = encode_official_visual_exemplar(model, processor, image, box)
                img_backbone, dense_feats, _, _ = model._get_img_feats(
                    state["backbone_out"], img_ids=processor.find_stage.img_ids
                )
                del img_backbone
                dense = dense_feats[-1]
                print("dense_feature_shape", tuple(dense.shape))
                if dense.ndim == 3:
                    # SAM3 may expose flattened [HW,B,D] features here.
                    hw, batch, dim = dense.shape
                    side = int(hw ** 0.5)
                    if side * side == hw:
                        dense = dense.permute(1, 2, 0).reshape(batch, dim, side, side)
                    else:
                        raise ValueError(f"cannot reshape dense feature map {tuple(dense.shape)}")
                proto = prototype(exemplar.unsqueeze(1))
                proposals, proposal_scores = proposer(
                    dense,
                    proto,
                    topk=args.proposal_topk,
                    box_fraction=args.proposal_box_size,
                )
                proposals, proposal_scores = filter_proposals(
                    proposals, proposal_scores,
                    args.proposal_score_threshold,
                    args.proposal_nms_iou,
                )
                print(json.dumps({
                    "prototype_proposals": proposals[0].detach().cpu().tolist(),
                    "prototype_scores": proposal_scores[0].detach().float().cpu().tolist(),
                }))
                state["backbone_out"].update(
                    model.backbone.forward_text(["visual"], device="cuda")
                )
                geo = model._get_dummy_prompt()
                geo.append_boxes(
                    proposals[0].unsqueeze(1).to(device="cuda", dtype=torch.float32),
                    torch.ones(
                        (proposals.shape[1], proposals.shape[0]),
                        device="cuda",
                        dtype=torch.bool,
                    ),
                )
                state["geometric_prompt"] = geo
                output = processor._forward_grounding(state)
            else:
                # Oracle support crop for the first GT instance. This validates
                # ECMA wiring before cross-image exemplar sampling is added.
                box = sample.get("exemplar_box", first_instance_box(gt_instances))
                exemplar = encode_official_visual_exemplar(model, processor, image, box).unsqueeze(0)
                text_outputs = model.backbone.forward_text([args.prompt], device="cuda")
                aligned, aligned_mask = bridge(
                    text_outputs["language_features"],
                    text_outputs["language_mask"],
                    exemplar,
                )
                # Preserve SAM3's pretrained text memory and route ECMA through
                # the visual-token interface exposed by _encode_prompt.
                state["backbone_out"].update(text_outputs)
                state["geometric_prompt"] = model._get_dummy_prompt()
                output = forward_with_visual_prompt(
                    model, processor, state, aligned, aligned_mask
                )
        pred = union_masks(output["masks"], image.height, image.width)
        raw_masks = output["masks"].detach().cpu().numpy()
        raw_scores = output["scores"].detach().float().cpu().numpy()
        cons_masks, cons_scores, cons_support = consensus_masks(
            raw_masks, raw_scores,
            iou_threshold=args.consensus_iou,
            min_support=args.consensus_min_support,
            score_threshold=args.consensus_score_threshold,
            min_area_fraction=args.consensus_min_area_fraction,
            max_area_fraction=args.consensus_max_area_fraction,
        )
        if cons_masks.shape[0] > 0:
            pred = cons_masks.any(axis=0)
        gt = gt_instances == int(sample.get("mask_value", 1)) if "mask_value" in sample else gt_instances > 0
        Image.fromarray((pred * 255).astype(np.uint8)).save(
            args.output_dir / f"{sample['sample_id']}_pred.png"
        )
        row = {
            "sample_id": sample["sample_id"],
            "mode": args.mode,
            "prompt": args.prompt if args.mode == "text" else None,
            "confidence_threshold": args.threshold,
            "raw_predicted_instances": int(output["masks"].shape[0]),
            "predicted_instances": int(cons_masks.shape[0]),
            "ground_truth_instances": int(len(np.unique(gt_instances[gt_instances > 0]))),
            "binary_iou": binary_iou(pred, gt),
            "scores": [float(x) for x in output["scores"].detach().cpu()],
            "consensus_scores": [float(x) for x in cons_scores],
            "consensus_support": [int(x) for x in cons_support],
        }
        print(json.dumps(row))
        results.append(row)

    with (args.output_dir / "metrics.jsonl").open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")
    if results:
        print("mean_binary_iou", float(np.mean([r["binary_iou"] for r in results])))


if __name__ == "__main__":
    main()
