# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# graphviz has incomplete type information; the exception is confined to this file.
from graphviz import Digraph

from micrograd.engine import Value


def _trace(val: Value) -> tuple[set[Value], set[tuple[Value, Value]]]:
  nodes: set[Value] = set()
  edges: set[tuple[Value, Value]] = set()

  def build(v: Value) -> None:
    if v not in nodes:
      nodes.add(v)
      for child in v.children:
        edges.add((child, v))
        build(child)

  build(val)
  return nodes, edges


def visualize(val: Value) -> Digraph:
  dot = Digraph(format="svg", graph_attr={"rankdir": "LR"})

  nodes, edges = _trace(val)

  for node in nodes:
    uid = str(id(node))
    dot.node(name=uid, label=f"{{ {node.label} | data {node.data:.4f} }}", shape="record")

    if node.op:
      op_name = uid + node.op
      dot.node(name=op_name, label=node.op)
      dot.edge(op_name, uid)

  for src, dst in edges:
    dot.edge(str(id(src)), str(id(dst)) + dst.op)

  return dot


if __name__ == "__main__":
  # a, b, c, f = (
  #   Value(2.0, label="a"),
  #   Value(-3.0, label="b"),
  #   Value(10.0, label="c"),
  #   Value(-2.0, label="f"),
  # )
  # e = (a * b).labeled("e")
  # d = (e + c).labeled("d")
  # L = (d * f).labeled("L")
  # dot = visualize(L)
  # dot.render("graph", cleanup=True)

  x1 = Value(2.0, label="x1")
  x2 = Value(0.0, label="x2")
  w1 = Value(-3.0, label="w1")
  w2 = Value(1.0, label="w2")
  b = Value(6.7, label="b")
  x1w1 = (x1 * w1).labeled("x1w1")
  x2w2 = (x2 * w2).labeled("x2w2")
  x1w1x2w2 = (x1w1 + x2w2).labeled("x1w1 + x2w2")
  n = (x1w1x2w2 + b).labeled("n")
  o = n.tanh().labeled("o")
  dot = visualize(o)
  dot.render("graph", cleanup=True)
