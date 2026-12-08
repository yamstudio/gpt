from __future__ import annotations

import dataclasses as dcs
import math
from typing import Literal

_Op = Literal["+", "*", "tanh", ""]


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
