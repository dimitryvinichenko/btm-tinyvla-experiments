"""Small MLPs used for the autonomous drift b_theta and the transport map T_theta (no time input)."""
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, dim, hidden=256, depth=3, out_dim=None):
        super().__init__()
        layers, h = [], dim
        for _ in range(depth):
            layers += [nn.Linear(h, hidden), nn.SiLU()]
            h = hidden
        layers.append(nn.Linear(h, out_dim or dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Map(nn.Module):
    """T(x) = x + MLP(x), last layer zero-initialised: training starts from the flow map X_0 = id (eq. 18)."""

    def __init__(self, dim, hidden=256, depth=3):
        super().__init__()
        self.mlp = MLP(dim, hidden, depth)
        nn.init.zeros_(self.mlp.net[-1].weight)
        nn.init.zeros_(self.mlp.net[-1].bias)

    def forward(self, x):
        return x + self.mlp(x)


def fit(net, loss_fn, steps, lr=1e-3, log_every=0):
    """Adam + cosine decay. loss_fn(net) -> scalar loss. Returns the loss history."""
    import torch
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    hist = []
    for k in range(steps):
        loss = loss_fn(net)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        hist.append(loss.item())
        if log_every and (k + 1) % log_every == 0:
            print(f"  step {k + 1}/{steps}  loss {sum(hist[-log_every:]) / log_every:.4f}", flush=True)
    return hist
