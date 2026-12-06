import pytest
from tool_calling import growth_pct

@pytest.mark.parametrize("old, new, expected", [
    (102346, 127577, 24.65),   # Alphabet revenue growth
    (34979, 26468, -24.33),    # net income decline, sign must survive
    (100, 100, 0.0),
])
def test_growth_pct(old, new, expected):
    assert growth_pct(old, new) == pytest.approx(expected, abs=0.01)

def test_growth_pct_zero_base_raises():
    with pytest.raises(ZeroDivisionError):
        growth_pct(0, 5)