"""
Robo Barista: run the café yourself and compare with the project's policies (see game/README.md).

    python scripts/play.py                     title screen, then play
    python scripts/play.py --mode fair         start directly (fair = comparable with the policies)
    python scripts/play.py --watch gcmu        watch a policy play
    python scripts/play.py --help              all options

Needs pygame-ce:  pip install pygame-ce
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so that `game` is importable

try:
    from game.app import main
except ModuleNotFoundError as exc:
    if exc.name != "pygame":
        raise
    sys.exit("The game needs pygame-ce. Install it with:  pip install pygame-ce")

if __name__ == "__main__":
    main()
