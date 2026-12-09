from __future__ import annotations

import dataclasses as dcs
import math
from collections import defaultdict
from collections.abc import Mapping
from typing import Literal

_Op = Literal["+", "*", "tanh", ""]


def backprop(root: Value) -> Mapping[Value, float]:
  grads: defaultdict[Value, float] = defaultdict(float)
  grads[root] = 1.0
  visited: set[Value] = set()
  topo: list[Value] = []
  stack: list[tuple[Value, bool]] = [(root, False)]
  while stack:
    node, expanded = stack.pop()
    if not expanded:
      if node in visited:
        continue
      visited.add(node)
      stack.append((node, True))
      for child in node.children:
        stack.append((child, False))
    else:
      topo.append(node)
  for node in reversed(topo):
    grad = grads[node]
    match node.op:
      case "+":
        grads[node.children[0]] = grads[node.children[0]] + grad
        grads[node.children[1]] = grads[node.children[1]] + grad
      case "*":
        grads[node.children[0]] = grads[node.children[0]] + node.children[1].data * grad
        grads[node.children[1]] = grads[node.children[1]] + node.children[0].data * grad
      case "tanh":
        grads[node.children[0]] = grads[node.children[0]] + (1 - node.data**2) * grad
      case "":
        pass
      case _:
        raise ValueError(f"Unknown op: {node.op}")
  return {node: grad for node, grad in grads.items()}


@dcs.dataclass(frozen=True, eq=False)
class Value:
  data: float
  label: str = ""
  children: tuple[Value, ...] = ()
  op: _Op = ""

  def labeled(self, label: str) -> Value:
    return dcs.replace(self, label=label)

  def tanh(self) -> Value:
    e2x = math.exp(2 * self.data)
    return Value(
      data=(e2x - 1) / (e2x + 1),
      children=(self,),
      op="tanh",
    )

  def __repr__(self) -> str:
    return f"label={self.label}, data={self.data}"

  def __add__(self, other: Value) -> Value:
    return Value(self.data + other.data, children=(self, other), op="+")

  def __mul__(self, other: Value) -> Value:
    return Value(self.data * other.data, children=(self, other), op="*")
