# Data and configuration

## Paths

Copy a benchmark template from `prism/configs/` and set:

- `model_root`, `base_model`, `vision_tower`, `routing_tower`, and `text_tower`.
- `data_root` and each task's training, validation, test and image paths.
- `output_root` for checkpoints, feature states, predictions and scores.

Model paths resolve relative to `model_root`; task paths resolve relative to
`data_root`. Tasks appear in expert-slot order, with IDs starting at zero.

## Training units

Training files are JSON lists of one-question, one-answer units:

```json
[
  {
    "id": "train-0001",
    "unit_id": "ImageNet-R:train-0001",
    "group_id": "source-image:0001",
    "image": "example.jpg",
    "conversations": [
      {"from": "human", "value": "<image>\nWhat animal is shown?"},
      {"from": "gpt", "value": "cat"}
    ]
  }
]
```

Use `human` and `gpt` roles. Form disjoint fitting, validation and test groups
from the original images/conversations. Keep stable `unit_id` and `group_id`
values when moving the dataset to a different machine. The loss averages valid
answer tokens within each QA, then averages QAs.

## Validation and test files

Question files are JSON lists with `question_id`, `text` and optional `image`.
Include answer choices in `text` for multiple-choice tasks. Non-caption
annotations use the same IDs and an `answer` field; `accepted_answers` supports
multiple accepted answers. TextVQA uses its native answer lists. Caption
annotations use COCO format, with image IDs matching the question IDs.

The templates specify each task's native scorer. Caption scores average
BLEU-1/2/3/4, METEOR, ROUGE-L and CIDEr. MacroScore averages the task scores.

## Training and ECS

The main profile uses rank 8, LoRA scaling 2, zero dropout, effective batch 16,
learning rate `2e-4`, `0.03` epoch warmup, cosine decay to `2e-5`, seed 42 and
BF16 training. Generation defaults to FP32 and greedy decoding.

Each task follows one continuous training trajectory. FLEX retains candidates
at epochs 1, 2 and 3; UCIT/TriGap also retain epoch 3.5. The selected candidate
maximizes that task's official validation generation score. Ties choose the
earlier epoch on UCIT/TriGap; FLEX prefers epoch 3, then the earlier epoch.

```bash
python -m prism train --config my_config.json --epochs 3
python -m prism ecs --config my_config.json \
  --candidates /path/to/checkpoints/epochs_3/candidates.json --output /path/to/ecs
```

ECS saves the selected A/B pairs in `ecs/pool` and records validation scores in
`selection.json`. Use the assembled pool as the inference checkpoint.

## Frozen features and routing

One shared CLIP encoder processes cache inputs and inference inputs. It uses the
current question and the available image. `extract-features` selects up to 512
geometry and 512 calibration records per task before encoding. The core then
normalizes, stores FP16 features, fits WPM and calibrates RSC.

```bash
python -m prism extract-features --config my_config.json --device cuda --output features.npz
python -m purelora_plus prepare --features features.npz --output cache.npz
python -m purelora_plus fit --cache cache.npz --output router.npz
python -m prism generate --config my_config.json --checkpoint /path/to/ecs/pool \
  --task 0 --split test --router router.npz
```

Raw feature NPZ files contain `image`, `text`, `image_present`, `text_present`,
`task`, and Unicode `unit_id`/`group_id` arrays. Query feature files contain the
feature matrices and masks. Routing uses the current input and supplies one
fixed vector of expert weights throughout generation.
