"""CPU check: in-backward (fused) Adafactor updates == ordinary updates, with checkpointing."""
import copy
import sys
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from transformers.optimization import Adafactor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune_expert import fused_step  # noqa: E402

torch.manual_seed(0)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.norm = torch.nn.Linear(16, 32), torch.nn.Linear(32, 16), torch.nn.Linear(4, 16)

    def forward(self, x, t):
        return x + self.b(torch.relu(self.a(x))) * self.norm(t)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([Block() for _ in range(3)])
        self.t = torch.nn.Linear(1, 4)  # shared time embedding feeds every block, like adaRMS

    def forward(self, x, tt):
        t = self.t(tt)
        for blk in self.blocks:
            x = checkpoint(blk, x, t, use_reentrant=False, preserve_rng_state=False)
        return x


def make_opt(params, lr):
    return Adafactor(params, lr=lr, scale_parameter=False, relative_step=False, warmup_init=False,
                     beta1=None, weight_decay=0.0, clip_threshold=1.0)


ref = Net()
fused = copy.deepcopy(ref)
data = [(torch.randn(8, 16), torch.rand(8, 1), torch.randn(8, 16)) for _ in range(6)]

opt = make_opt(list(ref.parameters()), 1e-2)
for step, (x, tt, y) in enumerate(data):
    for g in opt.param_groups:
        g["lr"] = 1e-2 * min(1.0, (step + 1) / 3)
    ((ref(x, tt) - y) ** 2).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

lr_now = [0.0]
for p in fused.parameters():
    p.register_post_accumulate_grad_hook(fused_step(p, p, make_opt([p], 1e-2), lr_now))
for step, (x, tt, y) in enumerate(data):
    lr_now[0] = 1e-2 * min(1.0, (step + 1) / 3)
    ((fused(x, tt) - y) ** 2).mean().backward()
    assert all(p.grad is None for p in fused.parameters()), "gradients should be freed inside backward"

diff = max((a - b).abs().max().item() for a, b in zip(ref.parameters(), fused.parameters()))

print(f"fp32: max |fused - ordinary| = {diff:.3e}")
assert diff < 1e-6

# bf16 weights with fp32 masters: the path used for most of the action expert.
torch.manual_seed(1)
net = Net().to(torch.bfloat16)
start = copy.deepcopy(net)
masters = []
for p in net.parameters():
    m = p.detach().float().clone().requires_grad_(True)
    p.register_post_accumulate_grad_hook(fused_step(p, m, make_opt([m], 1e-4), lr_now))
    masters.append((p, m))
lr_now[0] = 1e-4
for x, tt, y in data:
    ((net(x.bfloat16(), tt.bfloat16()) - y.bfloat16()) ** 2).float().mean().backward()
master_move = max((m - s.float()).abs().max().item() for (p, m), s in zip(masters, start.parameters()))
weight_err = max((p.float() - m.to(torch.bfloat16).float()).abs().max().item() for p, m in masters)
print(f"bf16: masters moved by up to {master_move:.3e}; bf16 weights equal rounded masters (max err {weight_err:.1e})")
assert master_move > 0 and weight_err == 0
print("OK")
