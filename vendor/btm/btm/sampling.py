"""Samplers: autonomous ODE with per-particle freezing, and iterated one-step maps."""
import torch


@torch.no_grad()
def integrate(field, x0, dt=0.01, t_max=10.0, freeze=None, n_record=0, method="euler"):
    """Integrate dX/dt = field(X) until t_max; particles with freeze(X) == True stop moving.

    Returns (X_final, hit_time, path) where hit_time = inf for never-frozen particles and
    path is a list of n_record snapshots (equally spaced in time) if n_record > 0.
    """
    x = x0.clone()
    hit = torch.full((x.shape[0],), float("inf"), device=x.device)
    frozen = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    n_steps = int(round(t_max / dt))
    rec_every = max(1, n_steps // n_record) if n_record else 0
    path = [x.clone()] if n_record else None
    for k in range(n_steps):
        if freeze is not None:
            newly = freeze(x) & ~frozen
            hit[newly] = k * dt
            frozen |= newly
            if frozen.all():
                if n_record:
                    path += [x.clone()] * (n_record + 1 - len(path))
                break
        act = ~frozen
        xa = x[act]
        if method == "heun":
            v1 = field(xa)
            v2 = field(xa + dt * v1)
            x[act] = xa + 0.5 * dt * (v1 + v2)
        else:
            x[act] = xa + dt * field(xa)
        if n_record and (k + 1) % rec_every == 0 and len(path) <= n_record:
            path.append(x.clone())
    return x, hit, path


def near_atoms(atoms, delta):
    """Freezing rule: stop when within distance delta of an atom."""
    return lambda x: torch.cdist(x, atoms).min(-1).values < delta


@torch.no_grad()
def iterate_map(T, x0, k):
    """[x0, T(x0), T^2(x0), ..., T^k(x0)]."""
    xs = [x0]
    for _ in range(k):
        xs.append(T(xs[-1]))
    return xs
