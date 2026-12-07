import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src" / "fcw"))
import numpy as np, torch
import fcw_lab as L, fcw_zoo as Z
torch.manual_seed(0)
# Synthetic input in the stored feature format: uint8 N x 144 x 256 x 6 = RGB, flow magnitude, flow angle, vehicle mask.
x = torch.randint(0, 255, (4, L.H, L.W, 6), dtype=torch.uint8)
x[..., 5] = 255 * (torch.rand(4, L.H, L.W) > 0.7)
m = L.TwoStream().eval()
with torch.no_grad():
    p = torch.sigmoid(m(L.prepare(x, False))).numpy()
print("parameters:", sum(q.numel() for q in m.parameters()), "risk:", p.round(3)); assert p.shape == (4,)
z = torch.randn(2, 4, requires_grad=True); labels = torch.tensor([1., 0.]); times = -torch.tensor([[1.5, 1.0, 0.5, 0.0]] * 2)
loss, parts = L.riskprop_loss(z, labels, times, torch.tensor([True, True]))
loss.backward(); print("riskprop loss", float(loss), parts)
m.train(); opt = L._optimizer(m, 1e-3)
z = m(L.prepare(x, True)).view(1, 4); loss, _ = L.riskprop_loss(z, torch.tensor([1.]), -torch.tensor([[1.5, 1.0, 0.5, 0.0]]), torch.tensor([True]))
opt.zero_grad(); loss.backward(); opt.step(); print("train step OK", float(loss))
print("smoke OK")
