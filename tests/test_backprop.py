"""Gradient checks for backprop: hand-computed, finite differences and PyTorch."""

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
