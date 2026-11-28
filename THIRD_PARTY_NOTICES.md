# Third-party notices

PureLoRA+ builds on the PRISM multimodal continual-instruction-tuning framework.
The original project MIT notice is preserved in the repository LICENSE.

The bundled model integration retains original copyright headers:

| Component | Upstream | License |
|---|---|---|
| LLaVA model, conversation and image/token handling | https://github.com/haotian-liu/LLaVA | Apache-2.0 |
| Customized PEFT adapter implementation | https://github.com/huggingface/peft | Apache-2.0 |
| Training utilities derived from FastChat / Stanford Alpaca | https://github.com/lm-sys/FastChat and https://github.com/tatsu-lab/stanford_alpaca | Apache-2.0 |
| M4C answer normalization | https://github.com/facebookresearch/mmf | See LICENSES/MMF-LICENSE.txt |

The Apache-2.0 text is distributed as LICENSES/Apache-2.0.txt. Modifications
include independent expert handling, paired LoRA composition, fixed
input-level gates, public-path configuration and PureLoRA+ integration.
Original headers are retained in the corresponding source files.

Dependencies, pretrained models and benchmark datasets are distributed by
their respective maintainers under their own licenses.
