"""
Lion optimizer (EvoLved Sign Momentum).

Paper: `Symbolic Discovery of Optimization Algorithms` - https://arxiv.org/abs/2302.06675

Minimal self-contained implementation (no extra dependency). Notes:
  * Lion's update has unit magnitude per coordinate (sign of an interpolated momentum),
    so it needs a ~3-10x SMALLER learning rate and a ~3-10x LARGER weight decay than AdamW.
  * Weight decay is decoupled (applied directly to the weights, scaled by lr).
  * Works with torch.cuda.amp.GradScaler and with per-group `weight_decay` / `lr`.
"""
import torch
from torch.optim.optimizer import Optimizer


class Lion(Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= betas[0] <= 1.0 and 0.0 <= betas[1] <= 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            beta1, beta2 = group["betas"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)
                exp_avg = state["exp_avg"]

                # decoupled weight decay
                if wd != 0:
                    p.mul_(1.0 - lr * wd)

                # update direction: sign of interpolation between momentum and current grad
                update = exp_avg.mul(beta1).add_(grad, alpha=1.0 - beta1).sign_()
                p.add_(update, alpha=-lr)

                # momentum update (uses beta2)
                exp_avg.mul_(beta2).add_(grad, alpha=1.0 - beta2)

        return loss
