from __future__ import annotations

import dataclasses as dcs
import random

from micrograd.engine import Value


@dcs.dataclass(frozen=True, eq=False)
class Neuron:
  w: tuple[Value, ...]
  b: Value

  @classmethod
  def random(cls, nin: int) -> Neuron:
    return cls(
      tuple(Value(random.uniform(-1, 1)) for _ in range(nin)), Value(random.uniform(-1, 1))
    )

  def __call__(self, x: tuple[Value, ...]) -> Value:
    act = sum((wi * xi for wi, xi in zip(self.w, x, strict=True)), self.b)
    return act.tanh()


@dcs.dataclass(frozen=True, eq=False)
class Layer:
  neurons: tuple[Neuron, ...]

  @classmethod
  def random(cls, nin: int, nout: int) -> Layer:
    return cls(tuple(Neuron.random(nin) for _ in range(nout)))

  def __call__(self, x: tuple[Value, ...]) -> tuple[Value, ...]:
    return tuple(neuron(x) for neuron in self.neurons)


@dcs.dataclass(frozen=True, eq=False)
class MLP:
  layers: tuple[Layer, ...]

  @classmethod
  def random(cls, nin: int, nouts: tuple[int, ...]) -> MLP:
    sz = (nin,) + nouts
    return cls(tuple(Layer.random(sz[i], sz[i + 1]) for i in range(len(nouts))))

  def __call__(self, x: tuple[Value, ...]) -> tuple[Value, ...]:
    for layer in self.layers:
      x = layer(x)
    return x
