# Modified for PureLoRA+ (2026): portable configuration and host integration.
"""User-controlled local artifact paths; no service or mount is required."""
import os
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
EXPERIMENT_ROOT = str(Path(os.environ.get("PRISM_OUTPUT_ROOT", "outputs")).resolve())
CHECKPOINT_DIR = str(Path(EXPERIMENT_ROOT) / "checkpoints")
RESULT_DIR = str(Path(EXPERIMENT_ROOT) / "results")
LOG_DIR = str(Path(RESULT_DIR) / "logs")
DEEPSPEED_CONFIG = ""
