"""Neuro-symbolic operator (NSO): data generation, neural operators (DON, FNO, CNO),
candidate library, STLSQ, threshold selection, latent-state reconstruction and metrics."""
import os, time, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device(os.environ.get("NSO_DEVICE", "cpu"))
torch.set_num_threads(int(os.environ.get("NSO_THREADS", 6)))
N_T = 100
T_GRID = np.linspace(0, 1, N_T)

# Reference systems dy/dt = f(y, v, dv). Exps 1-2: d = y. Exps 3-4 (butterfly loops): d = y^2.
SYSTEMS = {
    1: dict(f=lambda y, v, dv: 0.4 * np.abs(dv) * v - 0.85 * np.abs(dv) * y + 0.2 * dv,
            latent=False, freq=4, matern=2.5,
            true="dd/dt = 0.4|dv|v - 0.85|dv|d + 0.2dv"),
    2: dict(f=lambda y, v, dv: 5 * dv - 0.25 * np.abs(dv) * y - 0.5 * dv * np.abs(y),
            latent=False, freq=4, matern=2.5,
            true="dd/dt = 5dv - 0.25|dv|d - 0.5dv|d|"),
    3: dict(f=lambda y, v, dv: np.abs(dv) * v - 2.35 * np.abs(dv) * y + 1.5 * dv,
            latent=True, freq=2, matern=1.5,
            true="dy/dt = |dv|v - 2.35|dv|y + 1.5dv, d = y^2"),
    4: dict(f=lambda y, v, dv: 2 * dv - 1.25 * np.abs(dv) * y - 0.1 * dv * np.abs(y),
            latent=True, freq=4, matern=1.5,
            true="dy/dt = 2dv - 1.25|dv|y - 0.1dv|y|, d = y^2"),
}


def integrate(f, v, t=T_GRID, y0=0.0, sub=20, clip=1e4):
    """RK4 for dy/dt = f(y, v, dv) on a batch of inputs v [B, n], with `sub` steps per
    sampling interval and v, dv linearly interpolated. Diverging trajectories become NaN."""
    v = np.atleast_2d(v)
    dv = np.gradient(v, t, axis=1)
    B, n = v.shape
    y = np.full(B, y0, dtype=float) if np.isscalar(y0) else np.asarray(y0, float).copy()
    out = np.empty((B, n)); out[:, 0] = y
    with np.errstate(all="ignore"):
        for k in range(n - 1):
            h = (t[k + 1] - t[k]) / sub
            for s in range(sub):
                a0, a5, a1 = s / sub, (s + 0.5) / sub, (s + 1) / sub
                vi = lambda a: (1 - a) * v[:, k] + a * v[:, k + 1]
                di = lambda a: (1 - a) * dv[:, k] + a * dv[:, k + 1]
                k1 = f(y, vi(a0), di(a0))
                k2 = f(y + 0.5 * h * k1, vi(a5), di(a5))
                k3 = f(y + 0.5 * h * k2, vi(a5), di(a5))
                k4 = f(y + h * k3, vi(a1), di(a1))
                y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                y = np.where(np.abs(y) > clip, np.nan, y)
            out[:, k + 1] = y
    return out


# Voltage fields
def sine_fields(rng, num, freq, a_min=0.0, a_max=1.0, t=T_GRID):
    A = rng.uniform(a_min, a_max, num)
    return A[:, None] * np.sin(freq * np.pi * t)[None, :]


def gp_fields(rng, num, kind, t=T_GRID, ls=0.2, var=1.0):
    """Gaussian process samples (RBF, Matern 3/2, Matern 5/2) kept within [-1, 1]."""
    r = np.abs(t[:, None] - t[None, :]) / ls
    if kind == "rbf":
        K = var * np.exp(-0.5 * r ** 2)
    elif kind == 1.5:
        K = var * (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)
    elif kind == 2.5:
        K = var * (1 + np.sqrt(5) * r + 5 / 3 * r ** 2) * np.exp(-np.sqrt(5) * r)
    L = np.linalg.cholesky(K + 1e-8 * np.eye(len(t)))
    out = []
    while len(out) < num:
        s = (L @ rng.standard_normal((len(t), 4 * num))).T
        out.extend(s[np.all(np.abs(s) <= 1, axis=1)])
    return np.array(out[:num])


def make_data(exp, data_seed=0, cache_dir="data"):
    """Data for Exps 1-4: train, s2 (stage II), val (lambda selection) and test splits."""
    os.makedirs(cache_dir, exist_ok=True)
    fn = f"{cache_dir}/exp{exp}_seed{data_seed}.npz"
    if os.path.exists(fn):
        return dict(np.load(fn))
    S = SYSTEMS[exp]
    rng = np.random.default_rng(1000 * exp + data_seed)
    D = {}
    for name, num in [("train", 1000), ("s2", 500), ("val", 250), ("test_sine", 1000)]:
        D["v_" + name] = sine_fields(rng, num, S["freq"])
    D["v_test_rbf"] = gp_fields(rng, 1000, "rbf")
    D["v_test_matern"] = gp_fields(rng, 1000, S["matern"])
    for k in list(D):
        y = integrate(S["f"], D[k])
        D["y" + k[1:]] = y
        D["d" + k[1:]] = y ** 2 if S["latent"] else y
    np.savez_compressed(fn, **D)
    return D


# Neural operators
class SpectralConv1d(nn.Module):
    def __init__(self, in_c, out_c, modes):
        super().__init__()
        self.modes = modes
        self.w = nn.Parameter(torch.rand(in_c, out_c, modes, dtype=torch.cfloat) / (in_c * out_c))

    def forward(self, x):
        x_ft = torch.fft.rfft(x)
        m = min(self.modes, x_ft.shape[-1])
        out = torch.zeros(x.shape[0], self.w.shape[1], x.size(-1) // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, :m] = torch.einsum("bix,iox->box", x_ft[:, :, :m], self.w[:, :, :m])
        return torch.fft.irfft(out, n=x.size(-1))


class FNO1d(nn.Module):
    def __init__(self, modes=32, width=64):
        super().__init__()
        self.fc0 = nn.Linear(2, width)
        self.convs = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(4)])
        self.ws = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(4)])
        self.fc1, self.fc2 = nn.Linear(width, 128), nn.Linear(128, 1)

    def forward(self, x):
        x = self.fc0(x).permute(0, 2, 1)
        for k in range(4):
            x = self.convs[k](x) + self.ws[k](x)
            x = F.relu(x) if k < 3 else x
        return self.fc2(F.relu(self.fc1(x.permute(0, 2, 1))))[:, :, 0]


class DON(nn.Module):
    def __init__(self, n=N_T):
        super().__init__()
        def mlp(i):
            layers = [nn.Linear(i, 40), nn.Tanh()]
            for _ in range(4):
                layers += [nn.Linear(40, 40), nn.Tanh()]
            return nn.Sequential(*layers, nn.Linear(40, 100))
        self.branch, self.trunk = mlp(n), mlp(1)

    def forward(self, x):
        return self.branch(x[:, :, 0]) @ self.trunk(x[0, :, 1:]).T


class CNO_LReLu(nn.Module):
    def __init__(self, in_size, out_size):
        super().__init__()
        self.in_size, self.out_size, self.act = in_size, out_size, nn.LeakyReLU()

    def forward(self, x):
        x = F.interpolate(x.unsqueeze(2), size=(1, 2 * self.in_size), mode="bicubic", antialias=True)
        x = F.interpolate(self.act(x), size=(1, self.out_size), mode="bicubic", antialias=True)
        return x[:, :, 0]


class CNOBlock(nn.Module):
    def __init__(self, in_c, out_c, in_size, out_size, use_bn=True):
        super().__init__()
        self.conv = nn.Conv1d(in_c, out_c, 3, padding=1)
        self.bn = nn.BatchNorm1d(out_c) if use_bn else nn.Identity()
        self.act = CNO_LReLu(in_size, out_size)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class LiftProjectBlock(nn.Module):
    def __init__(self, in_c, out_c, size, latent_dim=64):
        super().__init__()
        self.block = CNOBlock(in_c, latent_dim, size, size, use_bn=False)
        self.conv = nn.Conv1d(latent_dim, out_c, 3, padding=1)

    def forward(self, x):
        return self.conv(self.block(x))


class ResidualBlock(nn.Module):
    def __init__(self, c, size, use_bn=True):
        super().__init__()
        self.c1, self.c2 = nn.Conv1d(c, c, 3, padding=1), nn.Conv1d(c, c, 3, padding=1)
        self.b1 = nn.BatchNorm1d(c) if use_bn else nn.Identity()
        self.b2 = nn.BatchNorm1d(c) if use_bn else nn.Identity()
        self.act = CNO_LReLu(size, size)

    def forward(self, x):
        return x + self.b2(self.c2(self.act(self.b1(self.c1(x)))))


class CNO1d(nn.Module):
    def __init__(self, in_dim=2, out_dim=1, size=N_T, N_layers=4, N_res=4, N_res_neck=4, cm=16, use_bn=False):
        super().__init__()
        self.N = N_layers
        enc_f = [cm // 2] + [2 ** i * cm for i in range(N_layers)]
        dec_in, dec_out = enc_f[1:][::-1], enc_f[:-1][::-1]
        dec_in = [dec_in[0]] + [2 * f for f in dec_in[1:]]
        enc_s = [size // 2 ** i for i in range(N_layers + 1)]
        dec_s = [size // 2 ** (N_layers - i) for i in range(N_layers + 1)]
        self.lift = LiftProjectBlock(in_dim, enc_f[0], size)
        self.project = LiftProjectBlock(enc_f[0] + dec_out[-1], out_dim, size)
        self.encoder = nn.ModuleList([CNOBlock(enc_f[i], enc_f[i + 1], enc_s[i], enc_s[i + 1], use_bn) for i in range(N_layers)])
        self.ED = nn.ModuleList([CNOBlock(enc_f[i], enc_f[i], enc_s[i], dec_s[N_layers - i], use_bn) for i in range(N_layers + 1)])
        self.decoder = nn.ModuleList([CNOBlock(dec_in[i], dec_out[i], dec_s[i], dec_s[i + 1], use_bn) for i in range(N_layers)])
        self.res = nn.ModuleList([nn.Sequential(*[ResidualBlock(enc_f[l], enc_s[l], use_bn) for _ in range(N_res)]) for l in range(N_layers)])
        self.neck = nn.Sequential(*[ResidualBlock(enc_f[N_layers], enc_s[N_layers], use_bn) for _ in range(N_res_neck)])

    def forward(self, x):
        x = self.lift(x.permute(0, 2, 1))
        skip = []
        for i in range(self.N):
            skip.append(self.res[i](x))
            x = self.encoder[i](x)
        x = self.neck(x)
        for i in range(self.N):
            x = self.ED[self.N](x) if i == 0 else torch.cat((x, self.ED[self.N - i](skip[-i])), 1)
            x = self.decoder[i](x)
        x = torch.cat((x, self.ED[0](skip[0])), 1)
        return self.project(x)[:, 0, :]


class Operator:
    CFG = {"FNO": dict(epochs=500, lr=1e-3, bs=100), "DON": dict(epochs=5000, lr=5e-5, bs=1000),
           "CNO": dict(epochs=500, lr=1e-3, bs=100)}

    def __init__(self, name, seed, n=N_T, v_scale=1.0, **kw):
        torch.manual_seed(seed)
        self.name, self.v_scale = name, v_scale
        self.net = {"FNO": FNO1d, "DON": DON, "CNO": CNO1d}[name](**({"n": n} if name == "DON" else {"size": n} if name == "CNO" else kw)).to(DEV)

    def _x(self, v, t):
        v = torch.tensor(np.asarray(v) / self.v_scale, dtype=torch.float32)
        g = torch.tensor(np.asarray(t) / t[-1], dtype=torch.float32).repeat(v.shape[0], 1)
        return torch.stack([v, g], 2).to(DEV)

    def fit(self, v, d, t=T_GRID, verbose=True):
        c = self.CFG[self.name]
        self.d_scale = float(np.abs(d).max())
        X, Y = self._x(v, t), torch.tensor(d / self.d_scale, dtype=torch.float32).to(DEV)
        opt = torch.optim.Adam(self.net.parameters(), lr=c["lr"])
        t0 = time.time()
        for ep in range(c["epochs"]):
            self.net.train()
            for i in torch.randperm(len(X), device=DEV).split(c["bs"]):
                opt.zero_grad()
                loss = F.mse_loss(self.net(X[i]), Y[i])
                loss.backward()
                opt.step()
            if verbose and ep % max(1, c["epochs"] // 5) == 0:
                print(f"  {self.name} ep {ep}: loss {loss.item():.2e}")
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        self.train_time = time.time() - t0
        self.net.eval()
        return self

    def predict(self, v, t=T_GRID, bs=1000):
        with torch.no_grad():
            out = [self.net(self._x(v[i:i + bs], t)).cpu().numpy() for i in range(0, len(v), bs)]
        return np.concatenate(out) * self.d_scale

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())

    def flops(self, t=T_GRID):
        from torch.utils.flop_counter import FlopCounterMode
        x = self._x(np.zeros((1, len(t))), t)
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            self.net(x)
        return fc.get_total_flops()


# Sparse identification
_A = np.abs
FEATS = {  # s is the (possibly latent) state
    "1": lambda s, v, dv: np.ones_like(s), "s": lambda s, v, dv: s, "v": lambda s, v, dv: v,
    "dv": lambda s, v, dv: dv, "|dv|": lambda s, v, dv: _A(dv), "|s|": lambda s, v, dv: _A(s),
    "|dv|v": lambda s, v, dv: _A(dv) * v, "|dv|s": lambda s, v, dv: _A(dv) * s,
    "dv|s|": lambda s, v, dv: dv * _A(s), "|dv||s|": lambda s, v, dv: _A(dv) * _A(s),
    "dv s": lambda s, v, dv: dv * s, "dv v": lambda s, v, dv: dv * v,
    "s|s|": lambda s, v, dv: s * _A(s), "s v": lambda s, v, dv: s * v,
    "s^2": lambda s, v, dv: s ** 2, "v^2": lambda s, v, dv: v ** 2, "dv^2": lambda s, v, dv: dv ** 2,
    "v|s|": lambda s, v, dv: v * _A(s), "v|v|": lambda s, v, dv: v * _A(v), "|v|": lambda s, v, dv: _A(v),
    "|dv|v^2": lambda s, v, dv: _A(dv) * v ** 2, "|dv|s^2": lambda s, v, dv: _A(dv) * s ** 2,
    "|dv|s v": lambda s, v, dv: _A(dv) * s * v, "dv s^2": lambda s, v, dv: dv * s ** 2,
    "dv v^2": lambda s, v, dv: dv * v ** 2, "dv s v": lambda s, v, dv: dv * s * v,
    "s^3": lambda s, v, dv: s ** 3, "v^3": lambda s, v, dv: v ** 3, "s^2 v": lambda s, v, dv: s ** 2 * v,
    "s v^2": lambda s, v, dv: s * v ** 2, "dv^3": lambda s, v, dv: dv ** 3, "|dv|^3": lambda s, v, dv: _A(dv) ** 3,
    "sin(s)": lambda s, v, dv: np.sin(s), "cos(s)": lambda s, v, dv: np.cos(s),
    "sin(v)": lambda s, v, dv: np.sin(v), "cos(v)": lambda s, v, dv: np.cos(v),
    "exp(-|dv|)": lambda s, v, dv: np.exp(-_A(dv)), "tanh(v)": lambda s, v, dv: np.tanh(v),
}
# Hysteresis library (Duhem / Bouc-Wen type terms)
HYST = ["1", "s", "v", "dv", "|dv|", "|s|", "|dv|v", "|dv|s", "dv|s|", "|dv||s|", "dv s", "dv v", "s|s|", "s v"]
# Redundant library used in the library ablation
REDUNDANT = HYST + ["s^2", "v^2", "dv^2", "v|s|", "v|v|", "|v|", "|dv|v^2", "|dv|s^2", "|dv|s v", "dv s^2",
                    "dv v^2", "dv s v", "s^3", "v^3", "s^2 v", "s v^2", "dv^3", "|dv|^3",
                    "sin(s)", "cos(s)", "sin(v)", "cos(v)", "exp(-|dv|)", "tanh(v)"]


class Library:
    def __init__(self, names=HYST, drop=()):
        self.names = [n for n in names if n not in set(drop)]

    def __call__(self, s, v, dv):
        s, v, dv = np.ravel(s), np.ravel(v), np.ravel(dv)
        return np.column_stack([FEATS[n](s, v, dv) for n in self.names])


def stlsq(Th, y, lam, max_iter=20, ridge=1e-5):
    """STLSQ on column-normalised library and target, with a small ridge term."""
    cn = np.linalg.norm(Th, axis=0); cn[cn == 0] = 1.0
    yn = np.linalg.norm(y) or 1.0
    A, b = Th / cn, y / yn
    def solve(idx):
        As = A[:, idx]
        return np.linalg.solve(As.T @ As + ridge * np.eye(idx.sum()), As.T @ b)
    sel = np.ones(Th.shape[1], bool)
    for _ in range(max_iter):
        c = solve(sel)
        m = np.abs(c) >= lam
        if m.all():
            break
        sel[sel] = m
        if not sel.any():
            break
    xi = np.zeros(Th.shape[1])
    if sel.any():
        xi[sel] = solve(sel) * yn / cn[sel]
    return xi


def model_rhs(lib, xi):
    act = np.flatnonzero(xi)
    def f(s, v, dv):
        Th = lib(s, v, dv)
        return Th[:, act] @ xi[act]
    return f


def equation(lib, xi, lhs="ds/dt", prec=3):
    terms = [f"{c:+.{prec}f} {n}" for c, n in zip(xi, lib.names) if c != 0]
    return f"{lhs} = " + (" ".join(terms) if terms else "0")


LAM_GRID = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]


def rel_err(pred, true):
    if not np.all(np.isfinite(pred)):
        return np.inf
    return float(np.sqrt(np.sum((pred - true) ** 2) / np.sum(true ** 2)))


def select_lambda(fit_fn, sim_fn, v_val, d_val, grid=LAM_GRID, tol=1.5):
    """Sparsest model whose validation error is within tol times the lowest one."""
    res = []
    for lam in grid:
        xi = fit_fn(lam)
        err = rel_err(sim_fn(xi, v_val), d_val) if np.any(xi) else np.inf
        res.append(dict(lam=lam, xi=xi, val=err, nnz=int(np.count_nonzero(xi))))
    best = min(r["val"] for r in res)
    ok = [r for r in res if r["val"] <= tol * best]
    choice = max(ok, key=lambda r: r["lam"]) if np.isfinite(best) else res[0]
    return choice, res


def reconstruct_latent(d_hat, v, rel_thr=0.05):
    """Latent state for d = y^2: y = sign * sqrt(d), with the sign flipped at local minima
    of d below rel_thr * max(d) and initialised with the sign of dv."""
    d = np.clip(d_hat, 0, None)
    r = np.sqrt(d)
    y = np.empty_like(r)
    dv = np.gradient(v, axis=1)
    for i in range(len(d)):
        thr = rel_thr * d[i].max()
        mins = [k for k in range(1, d.shape[1] - 1) if d[i, k] <= d[i, k - 1] and d[i, k] < d[i, k + 1] and d[i, k] < thr]
        nz = np.flatnonzero(np.abs(dv[i]) > 1e-12)
        s = np.sign(dv[i, nz[0]]) if len(nz) else 1.0
        sgn = np.empty(d.shape[1])
        cur, j = s, 0
        for k in range(d.shape[1]):
            if j < len(mins) and k == mins[j] + 1:
                cur, j = -cur, j + 1
            sgn[k] = cur
        y[i] = sgn * r[i]
    return y


def metrics(pred, true):
    e = pred - true
    if not np.all(np.isfinite(e)):
        return dict(R=np.inf, RMSE=np.inf, MAE=np.inf)
    return dict(R=float(np.sqrt(np.sum(e ** 2) / np.sum(true ** 2))),
                RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))))


def save_json(obj, fn):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    with open(fn, "w") as f:
        json.dump(obj, f, indent=1, default=conv)
