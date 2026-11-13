"""
Robo Barista: an interactive game on top of the project's café simulator (see game/README.md).

The GUI in this folder was generated with AI assistance (approved by the course staff). It only
reads and drives barista.env.cafe_env.CafeEnv; it does not change the simulator, the policies or
the evaluation code.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

_src = str(REPO / "src")
if _src not in sys.path:  # works even when the editable install of `barista` is not picked up
    sys.path.insert(0, _src)
