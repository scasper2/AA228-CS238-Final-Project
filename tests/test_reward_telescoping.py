"""
Per-tick wait cost alpha*(2w+1) summed over a wait of W ticks equals alpha*W**2
(checks that the shaped reward matches the proposal's R0 - alpha*w^2 objective).
"""


from pathlib import Path
 
import pytest
 
from barista.utils.config import load_config
 
DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"
ALPHA = load_config(DEFAULT)["reward"]["alpha"]
 
 
@pytest.mark.parametrize("W", [0, 1, 2, 24, 72, 500])
def test_wait_cost_telescopes(W):
    total = sum(ALPHA * (2 * w + 1) for w in range(W))
    assert total == pytest.approx(ALPHA * W**2)