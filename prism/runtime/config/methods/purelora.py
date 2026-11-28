# Modified for PureLoRA+ (2026): portable configuration and host integration.
"""PureLoRA only: explicit host rank overrides benchmark defaults."""
METHOD_CONFIG = {
    "lora_dropout": 0.05,
    "peft_target_modules": "attn_and_ffn",
    "mixture_logit_scale": 28.0,
    "purelora_image_weight": 0.5,
    "purelora_text_weight": 0.5,
    "purelora_router": "prototype",
    "purelora_hc_prototypes": False,
}
METHOD_CONFIG_BY_BENCHMARK = {
    "flex": {"lora_r": 272, "lora_alpha": 544},
    "ucit": {"lora_r": 48, "lora_alpha": 96},
    "trigap": {"lora_r": 80, "lora_alpha": 160},
}
