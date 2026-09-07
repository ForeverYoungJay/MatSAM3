# Dataset manifest contract

Every supervised sample must record at least:

```text
sample_id,image,mask,class_name,specimen_id,split,label_type,label_quality
```

Rules:

- `split` is assigned at specimen/image level before patches are generated.
- support exemplars and query images may not share `sample_id`.
- pseudo-labels use `label_quality=pseudo` and are excluded from accuracy claims.
- `label_type` is one of `semantic_mask`, `instance_mask`, `polygon`, or `boundary_mask`.
- paths are absolute on the execution host or relative to a declared dataset root.

Existing ExOne threshold masks on raven2 are weak pseudo-labels. They are valid
for pipeline debugging and pretraining only, not for the main validation table.

## Conversion commands

```bash
python scripts/convert_datasets.py --dataset emps \
  --root /path/to/emps --output data/manifests/emps.jsonl
python scripts/convert_datasets.py --dataset aachen \
  --root /path/to/aachen --output data/manifests/aachen.jsonl
python scripts/convert_datasets.py --dataset uhcs \
  --root /path/to/uhcs --output data/manifests/uhcs.jsonl
```
