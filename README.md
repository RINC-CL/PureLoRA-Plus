# PureLoRA+

**PureLoRA+: Rethinking Joint Training for Multimodal Continual Instruction Tuning**

Huiyu Yi, Bogang Zhang\*, Yongqi Xu\*, Xu Zhiming, Dunwei Tu, Baile Xu†, Furao Shen†

School of Artificial Intelligence and National Key Laboratory for Novel Software
Technology, Nanjing University, China.
\*Equal contribution as second authors. †Corresponding authors.

[arXiv](https://arxiv.org/abs/2612.00077)
· [Paper PDF](https://arxiv.org/pdf/2612.00077)
· [Paper source](https://arxiv.org/src/2612.00077)
· [FLEX benchmark](https://github.com/RINC-CL/FLEX)

**Learn separately, compose at inference.** PureLoRA+ learns one LoRA per task
and composes the frozen experts at inference.

[![PureLoRA+ overview: independent LoRA experts with ECS, WPM, and RSC](docs/assets/images/purelora-plus-main-figure.png)](docs/assets/images/purelora-plus-main-figure.pdf)

## News

- **2026-12-03:** PureLoRA+ is now available on [arXiv](https://arxiv.org/abs/2612.00077).

## Method overview

- **ECS** selects each task's checkpoint using its official validation generation score.
- **WPM** uses within-task covariance to improve image/text prototype matching.
- **RSC** calibrates the concentration of expert weights from frozen features.

WPM and RSC share up to 1,024 feature pairs per task: 512 geometry samples and
512 calibration samples. A single weight vector is fixed across all adapted
layers and generated tokens.

## Install

```bash
git clone https://github.com/RINC-CL/PureLoRA-Plus.git
cd PureLoRA-Plus
python -m pip install -e '.[host]'
```

Install the PyTorch build for your GPU before this command. Caption scoring uses
`pip install -e '.[caption-eval]'` and Java. Obtain LLaVA-1.5-7B, CLIP-L/14-336
and benchmark datasets from their maintainers.

## Run the main experiments

Copy `prism/configs/flex.json`, `ucit.json` or `trigap.json` and set your model,
data and output paths. Each template contains the complete task order and uses
rank 8 per expert. Input formats are described in [Data and configuration](docs/prism_integration.md).

```bash
# PureLoRA baseline
CUDA_VISIBLE_DEVICES=0 python scripts/run_main.py --config flex.local.json --variant baseline

# One-epoch experts with WPM and RSC; reuse the baseline expert pool
CUDA_VISIBLE_DEVICES=0 python scripts/run_main.py --config flex.local.json --variant routing \
  --checkpoint /path/to/final/baseline/expert_pool

# PureLoRA+: continuous candidate training, ECS, WPM and RSC
CUDA_VISIBLE_DEVICES=0 python scripts/run_main.py --config flex.local.json --variant full
```

Use the corresponding configuration for UCIT or TriGap. `--dry-run` prints the
commands. Each run saves generated answers, per-task scores and `summary.json`
with the task-balanced MacroScore under its variant's output directory.
The `checkpoint` field in the baseline summary gives the pool path to reuse.

## Individual stages

```bash
python -m prism check --config flex.local.json --assets
python -m prism train --config flex.local.json --epochs 3
python -m prism extract-features --config flex.local.json --device cuda --output features.npz
python -m purelora_plus prepare --features features.npz --output cache.npz
python -m purelora_plus fit --cache cache.npz --output router.npz
python -m prism generate --config flex.local.json --checkpoint /path/to/expert_pool \
  --task 0 --split test --router router.npz
```

The frozen-feature package can also be installed on its own with `pip install -e .`.
It provides `prepare`, `fit`, `route` and `select-epochs` commands.

## FLEX results

| Method | MacroScore |
|---|---:|
| PureLoRA | 54.60 |
| PureLoRA + WPM + RSC | 57.11 ± 0.13 |
| PureLoRA (3 epochs) | 57.90 |
| **PureLoRA+** | **59.80 ± 0.06** |

WPM+RSC and full PureLoRA+ report the mean and sample standard deviation over
three training seeds. Full benchmark results and analysis are available in the paper.

## Citation

If you use PureLoRA+ in your research, please cite our paper:

```bibtex
@misc{yi2026purelora,
  title         = {PureLoRA+: Rethinking Joint Training for Multimodal Continual Instruction Tuning},
  author        = {Huiyu Yi and Bogang Zhang and Yongqi Xu and Zhiming Xu and Dunwei Tu and Baile Xu and Furao Shen},
  year          = {2026},
  eprint        = {2612.00077},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.00077}
}
```

## Tests and license

```bash
python -m pip install -e '.[test]'
python -m pytest -q -p no:cacheprovider
python tests/check_host.py
```

The implementation uses the [MIT license](LICENSE). Bundled components retain
their original licenses and notices; see [Third-party notices](THIRD_PARTY_NOTICES.md).

Contacts: `huiyuyi@smail.nju.edu.cn`, `xubaile@nju.edu.cn`, `frshen@nju.edu.cn`.
