# Modified for PureLoRA+ (2026): portable configuration and host integration.
"""Model locations supplied by the public host configuration."""
import os
from .common import CHECKPOINT_DIR, RESULT_DIR, DEEPSPEED_CONFIG

BASE_MODEL_PATH = os.environ.get("PRISM_BASE_MODEL", "")
VISION_TOWER_PATH = os.environ.get("PRISM_VISION_TOWER", "")
ROUTING_VISION_TOWER_PATH = os.environ.get("PRISM_ROUTING_TOWER", VISION_TOWER_PATH)
CLIP_PATH = os.environ.get("PRISM_TEXT_TOWER", ROUTING_VISION_TOWER_PATH)
PRETRAIN_MM_PROJECTOR = os.environ.get("PRISM_MM_PROJECTOR", "")
