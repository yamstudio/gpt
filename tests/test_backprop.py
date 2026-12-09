"""Gradient checks for backprop: hand-computed, finite differences and PyTorch."""

import math
from collections.abc import Callable

import pytest
import torch

from micrograd.engine import Value, backprop


def _expr(a: Value, b: Value, c: Value) -> Value:
  # shared subexpressions and all three ops
  s = a * b
  return ((s + a * c).tanh() * s + b * b).tanh() + s


def _torch_expr(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
  s = a * b
  return ((s + a * c).tanh() * s + b * b).tanh() + s


POINTS = [(0.5, -0.3, 0.8), (-1.2, 0.7, 0.1), (0.9, 0.9, -0.9)]


def test_hand_computed() -> None:
  a, b, c, f = Value(2.0), Value(-3.0), Value(10.0), Value(-2.0)
  e = a * b
  d = e + c
  grads = backprop(d * f)
  assert [grads[v] for v in (d, f, e, c, a, b)] == [-2.0, 4.0, -2.0, -2.0, 6.0, -4.0]


@pytest.mark.parametrize("op, expected", [(Value.__add__, 2.0), (Value.__mul__, 6.0)])
def test_same_node_twice(op: Callable[[Value, Value], Value], expected: float) -> None:
  x = Value(3.0)
  assert backprop(op(x, x))[x] == expected


@pytest.mark.parametrize("point", POINTS)
def test_matches_finite_differences(point: tuple[float, float, float]) -> None:
  leaves = [Value(v) for v in point]
  grads = backprop(_expr(*leaves))
  h = 1e-6
  for i, leaf in enumerate(leaves):
    up = [Value(v + h if j == i else v) for j, v in enumerate(point)]
    down = [Value(v - h if j == i else v) for j, v in enumerate(point)]
    numeric = (_expr(*up).data - _expr(*down).data) / (2 * h)
    assert grads[leaf] == pytest.approx(numeric, abs=1e-6)


@pytest.mark.parametrize("point", POINTS)
def test_matches_torch(point: tuple[float, float, float]) -> None:
  leaves = [Value(v) for v in point]
  grads = backprop(_expr(*leaves))
  tensors = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in point]
  expected = torch.autograd.grad(_torch_expr(*tensors), tensors)
  for leaf, g in zip(leaves, expected, strict=True):
    assert grads[leaf] == pytest.approx(g.item())


def test_deep_graph_does_not_recurse() -> None:
  x = Value(1.0)
  y = x
  for _ in range(5000):
    y = y + x
  assert backprop(y)[x] == 5001.0


UNARY: list[tuple[str, Callable[[Value], Value], Callable[[float], float], float]] = [
  # name, forward, expected derivative, input
  ("square", lambda a: a**2, lambda x: 2 * x, 3.0),
  ("cube_negative_base", lambda a: a**3, lambda x: 3 * x**2, -2.0),
  ("reciprocal", lambda a: a**-1, lambda x: -(x**-2), 2.0),
  ("sqrt", lambda a: a**0.5, lambda x: 0.5 * x**-0.5, 4.0),
  ("square_at_zero", lambda a: a**2, lambda _: 0.0, 0.0),
  ("exp", lambda a: a.exp(), math.exp, 1.5),
  ("add_float", lambda a: a + 2.0, lambda _: 1.0, 3.0),
  ("radd_float", lambda a: 2.0 + a, lambda _: 1.0, 3.0),
  ("mul_float", lambda a: a * 2.0, lambda _: 2.0, 3.0),
  ("rmul_float", lambda a: 2.0 * a, lambda _: 2.0, 3.0),
  ("div_value", lambda a: a / Value(4.0), lambda _: 0.25, 3.0),
  ("div_float", lambda a: a / 4.0, lambda _: 0.25, 3.0),
  ("rdiv_float", lambda a: 2.0 / a, lambda x: -2.0 / x**2, 5.0),
  ("neg", lambda a: -a, lambda _: -1.0, 3.0),
  ("sub_float", lambda a: a - 2.0, lambda _: 1.0, 3.0),
  ("rsub_float", lambda a: 2.0 - a, lambda _: -1.0, 3.0),
]


@pytest.mark.parametrize("name, f, df, x", UNARY, ids=[case[0] for case in UNARY])
def test_unary_gradient(
  name: str, f: Callable[[Value], Value], df: Callable[[float], float], x: float
) -> None:
  a = Value(x)
  assert backprop(f(a))[a] == pytest.approx(df(x))


@pytest.mark.parametrize("x", [-2.0, 0.0, 0.5, 3.0])
def test_tanh_matches_exp_form(x: float) -> None:
  a = Value(x)
  direct = a.tanh()
  direct_grad = backprop(direct)

  b = Value(x)
  e2x = (2 * b).exp()
  tanh = (e2x - 1) / (e2x + 1)
  tanh_grad = backprop(tanh)
  assert direct.data == pytest.approx(tanh.data)
  assert direct_grad[a] == pytest.approx(tanh_grad[b])
