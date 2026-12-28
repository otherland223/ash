"""Tests run on the CPU, without the ROM, recorded data or trained checkpoints."""
import os
import sys
from pathlib import Path

os.environ.setdefault("GBNAV_DEVICE", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
