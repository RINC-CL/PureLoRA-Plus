# Modified for PureLoRA+ (2026): portable configuration and host integration.
"""Only precision defaults are needed by the bundled runtime."""
import os

BACKBONE_DEFAULT = "llava"
INFER_PRECISION = os.environ.get("PRISM_INFER_PRECISION", "fp32")
TRAIN_PRECISION = os.environ.get("PRISM_TRAIN_PRECISION", "bf16")
