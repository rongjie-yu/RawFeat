"""FP32 convolution adaptation of MoonshotAI/Moonlight, examples/toy_train.py."""
# The MIT License (MIT)
# Copyright © 2025 Moonshot AI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

import math

import torch


def _orthogonalize(direction: torch.Tensor) -> torch.Tensor:
    x = direction.flatten(1)
    transpose = x.size(0) > x.size(1)
    if transpose:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(5):
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        x = torch.addmm(x, poly, x, beta=3.4445)
    return x.T if transpose else x


class MoonlightMuon(torch.optim.Optimizer):
    """Muon on hidden convolutions, using the trainer's strict FP32 settings."""

    def __init__(self, params, lr: float, weight_decay: float):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=0.95))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, momentum = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                    state["step"] = 0
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(p.grad)
                update = _orthogonalize(p.grad.add(buf, alpha=momentum))
                # Match AdamW RMS using the unfolded matrix, not just the channel counts.
                scale = 0.2 * math.sqrt(max(update.shape))
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(update.reshape_as(p), alpha=-lr * scale)
                state["step"] += 1


class MuonAdamW:
    """Expose both optimizers to the shared LR schedule and checkpoint code."""

    def __init__(self, muon: MoonlightMuon, adamw: torch.optim.AdamW):
        self.muon = muon
        self.adamw = adamw

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adamw.param_groups

    @property
    def state(self):
        return self.muon.state | self.adamw.state

    def zero_grad(self, *, set_to_none: bool):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.muon.step()
        self.adamw.step()

    def state_dict(self):
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state):
        self.muon.load_state_dict(state["muon"])
        self.adamw.load_state_dict(state["adamw"])
