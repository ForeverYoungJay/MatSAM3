#!/usr/bin/env python3
"""Generate structured SAM3 visual prompts with a real vision-language model."""
from __future__ import annotations

import argparse, json
from pathlib import Path

from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--max-samples", type=int, default=4)
    p.add_argument("--concept", default="microstructural target")
    args = p.parse_args()
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    processor = AutoProcessor.from_pretrained(args.model)
    rows = [json.loads(x) for x in args.manifest.open() if x.strip()][:args.max_samples]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for row in rows:
            image = Image.open(row["image"]).convert("RGB")
            prompt = f"""You are a materials microscopy expert. Inspect this SEM/TEM/metallography image.
Target material concept: {row.get('class_name', args.concept)}.
Metadata: modality={row.get('modality','unknown')}, specimen={row.get('specimen_id','unknown')}.
Return ONLY valid JSON with keys visual_descriptions (array of 3 concise English descriptions),
contrast, morphology, spatial_context, relative_size, location, negative_cues, confidence (number 0..1).
The location must use image-relative language such as upper-left, central, lower-right, or distributed.
The relative_size must be tiny, small, medium, or large. Do not name the
material phase alone; translate it into observable shape, brightness, texture, and location cues
for SAM3. Never invent magnification, scale, composition, temperature, or other metadata. If a
quantity is not visible or supplied, write 'unknown'. Do not claim a phase identity from appearance
alone; state uncertainty in confidence."""
            messages = [{"role":"user","content":[{"type":"image","image":image},{"type":"text","text":prompt}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                               padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=256, do_sample=False)
            answer = processor.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            try:
                parsed = json.loads(answer[answer.find("{"):answer.rfind("}")+1])
            except Exception:
                parsed = {"visual_descriptions": [answer.strip()], "raw_output": answer}
            parsed.setdefault("visual_descriptions", [])
            if isinstance(parsed["visual_descriptions"], str):
                parsed["visual_descriptions"] = [parsed["visual_descriptions"]]
            parsed["visual_descriptions"] = [str(x) for x in parsed["visual_descriptions"][:3]]
            try:
                parsed["confidence"] = max(0.0, min(1.0, float(parsed.get("confidence", 0.0))))
            except (TypeError, ValueError):
                parsed["confidence"] = 0.0
            out.write(json.dumps({**row, "llm_model": args.model, "llm_prompt": prompt, "visual": parsed}, ensure_ascii=False) + "\n")
            print(json.dumps({"sample_id": row["sample_id"], "visual": parsed}, ensure_ascii=False))


if __name__ == "__main__":
    main()
