import math

import pytest

from micrograd.engine import Value


def test_forward_pass() -> None:
  a, b, c, f = Value(2.0), Value(-3.0), Value(10.0), Value(-2.0)
  assert ((a * b + c) * f).data == -8.0


def test_equal_data_stays_distinct() -> None:
  assert len({Value(2.0), Value(2.0)}) == 2


@pytest.mark.parametrize("x", [-2.0, 0.0, 0.5, 3.0])
def test_tanh(x: float) -> None:
  node = Value(x)
  out = node.tanh()
  assert out.data == pytest.approx(math.tanh(x))
  assert out.children == (node,)
