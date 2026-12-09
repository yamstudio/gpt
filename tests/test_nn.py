"""Forward-pass checks for Neuron, Layer and MLP."""

import math

import pytest

from micrograd.engine import Value, backprop
from micrograd.nn import MLP, Layer, Neuron


def _inputs(*xs: float) -> tuple[Value, ...]:
  return tuple(Value(x) for x in xs)


def test_neuron_with_known_weights() -> None:
  neuron = Neuron(w=_inputs(-3.0, 1.0), b=Value(6.5))
  x = _inputs(2.0, 0.5)
  out = neuron(x)
  assert out.data == pytest.approx(math.tanh(1.0))
  assert backprop(out)[neuron.w[0]] == pytest.approx(2.0 * (1 - math.tanh(1.0) ** 2))


@pytest.mark.parametrize("size", [1, 3])
def test_wrong_input_size_raises(size: int) -> None:
  with pytest.raises(ValueError):
    Neuron.random(2)(_inputs(*[1.0] * size))


def test_shapes() -> None:
  assert len(Layer.random(3, 4)(_inputs(1.0, 2.0, 3.0))) == 4
  model = MLP.random(3, (4, 4, 1))
  assert [len(layer.neurons) for layer in model.layers] == [4, 4, 1]
  assert [len(layer.neurons[0].w) for layer in model.layers] == [3, 4, 4]
  assert len(model(_inputs(2.0, 3.0, -1.0))) == 1


def test_random_weights_differ() -> None:
  first, second = Layer.random(3, 2).neurons
  assert [w.data for w in first.w] != [w.data for w in second.w]
  assert all(-1.0 <= w.data <= 1.0 for w in first.w + second.w)
