import torch
from torch.autograd.functional import hvp
from torch.nn.utils import parameters_to_vector

def _collect(model):
    names, params = zip(*[(n, p) for n, p in model.named_parameters() if p.requires_grad])
    buffers = dict(model.named_buffers())
    sizes = [p.numel() for p in params]
    shapes = [p.shape for p in params]
    device = next(model.parameters()).device
    dtype  = next(model.parameters()).dtype
    theta0 = parameters_to_vector([p.detach() for p in params]).to(device=device, dtype=dtype)
    return names, sizes, shapes, buffers, theta0

def _split_like(theta, sizes, shapes):
    out = []
    i = 0
    for n, s in zip(shapes, sizes):
        out.append(theta[i:i+s].view(n))
        i += s
    return out

def _loss_fn_builder(model, names, sizes, shapes, buffers, X, Y):
    def loss_fn(theta):
        param_tensors = _split_like(theta, sizes, shapes)
        pmap = {n: t for n, t in zip(names, param_tensors)}
        merged = dict(buffers)
        merged.update(pmap)
        pred = torch.func.functional_call(model, merged, (X,))
        return (pred - Y).pow(2).mean()
    return loss_fn

def hessian_diag_hutch(model, X, Y, probes: int = 64, seed: int | None = None):
    """
    diag(H) ≈ (1/K) Σ_k r_k ⊙ (H r_k), r_k ~ Rademacher(±1).
    Returns {name: tensor_like_param}.
    """
    names, sizes, shapes, buffers, theta0 = _collect(model)
    loss_fn = _loss_fn_builder(model, names, sizes, shapes, buffers, X, Y)

    P = theta0.numel()
    device, dtype = theta0.device, theta0.dtype
    if seed is not None:
        torch.manual_seed(seed)

    acc = torch.zeros(P, device=device, dtype=dtype)
    for _ in range(probes):
        r = torch.empty(P, device=device, dtype=dtype).bernoulli_(0.5).mul_(2).add_(-1)  # ±1
        _, Hr = hvp(loss_fn, theta0, r)   # built-in HVP
        acc.add_(r * Hr)

    diag_est = acc / probes

    out, i = {}, 0
    for name, s, shp in zip(names, sizes, shapes):
        out[name] = diag_est[i:i+s].view(shp)
        i += s
    return out

@torch.no_grad()
def parameter_salience_from_diag(model, hess_diag_by_name):
    out = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        out[name] = 0.5 * (p ** 2) * hess_diag_by_name[name].to(p.device, p.dtype)
    return out

def parameter_metrics(model, X, Y, probes: int = 16, seed: int | None = None):
    Hd = hessian_diag_hutch(model, X, Y, probes=probes, seed=seed)
    S  = parameter_salience_from_diag(model, Hd)
    to_np = lambda t: t.reshape(-1).detach().cpu().numpy()
    return {
        "hessians":  {k: to_np(v) for k, v in Hd.items()},
        "saliences": {k: to_np(v) for k, v in S.items()},
    }