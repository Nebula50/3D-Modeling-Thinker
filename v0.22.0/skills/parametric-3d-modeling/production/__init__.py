"""Optional P1S production pipeline. Keep RECON3D's signed photo payload isolated."""

import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
VERSION = "0.22.0"
