"""Shirabe audio-to-chart models."""

from pathlib import Path

MODEL_NAME = "Shirabe-1.1"
CONFIG_DIR = Path(__file__).with_name("configs")
CHECKPOINT_DIR = Path("checkpoints") / MODEL_NAME
