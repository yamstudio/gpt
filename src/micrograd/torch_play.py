# pyright: reportUnknownMemberType=false, reportOptionalMemberAccess=false
# Scratch comparison with PyTorch: its stubs are incomplete and .grad is typed as optional.
from torch import Tensor, tanh

if __name__ == "__main__":
  x1 = Tensor([2.0]).double().requires_grad_(True)
  x2 = Tensor([0.0]).double().requires_grad_(True)
  w1 = Tensor([-3.0]).double().requires_grad_(True)
  w2 = Tensor([1.0]).double().requires_grad_(True)
  b = Tensor([6.8813735870195432]).double().requires_grad_(True)
  n = x1 * w1 + x2 * w2 + b
  o = tanh(n)

  print(o.data.item())
  o.backward()

  print("---")
  print("x2", x2.grad.item())
  print("w2", w2.grad.item())
  print("x1", x1.grad.item())
  print("w1", w1.grad.item())
