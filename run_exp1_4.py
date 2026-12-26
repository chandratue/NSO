"""Experiments 1-4, with the lambda sweep and library ablation (Experiment 6) and the
computational cost.
Usage: python run_exp1_4.py EXP SEED"""
import os, sys, time
import numpy as np
import torch
from nso import *

exp, seed = int(sys.argv[1]), int(sys.argv[2])
os.makedirs("results", exist_ok=True)
S, D = SYSTEMS[exp], make_data(exp)
T = T_GRID
dv = lambda v: np.gradient(v, T, axis=1)
out = dict(exp=exp, seed=seed, true=S["true"], metrics={}, cost={})
tests = ["test_sine", "test_rbf", "test_matern"]
keep = slice(10, 20)
preds = {}

# Neural operators, trained on sine fields
ops = {}
for name in ["FNO", "DON", "CNO"]:
    op = Operator(name, seed).fit(D["v_train"], D["d_train"])
    ops[name] = op
    t0 = time.time()
    for k in tests:
        p = op.predict(D["v_" + k])
        out["metrics"].setdefault(k, {})[name] = metrics(p, D["d_" + k])
        preds[f"{name}_{k}"] = p[keep]
    if DEV.type == "cuda":
        torch.cuda.synchronize()
    out["cost"][name] = dict(train_s=op.train_time, predict_s=(time.time() - t0) / 3, params=op.n_params(),
                             flops=op.flops())
    print(name, {k: round(out["metrics"][k][name]["R"], 5) for k in tests})

# NSO stage II on FNO predictions for unlabelled sine inputs
fno = ops["FNO"]
t0 = time.time()
d_s2, d_val = fno.predict(D["v_s2"]), fno.predict(D["v_val"])
s_s2 = reconstruct_latent(d_s2, D["v_s2"]) if S["latent"] else d_s2
out_map = (lambda y: y ** 2) if S["latent"] else (lambda y: y)
if S["latent"]:
    out["latent_recon_err"] = rel_err(s_s2, D["y_s2"])


def run_nso(lib, tag):
    Th, tgt = lib(s_s2, D["v_s2"], dv(D["v_s2"])), np.gradient(s_s2, T, axis=1).ravel()
    fit = lambda lam: stlsq(Th, tgt, lam)
    sim = lambda xi, v: out_map(integrate(model_rhs(lib, xi), v))
    ch, curve = select_lambda(fit, sim, D["v_val"], d_val)
    res = dict(equation=equation(lib, ch["xi"], "dy/dt" if S["latent"] else "dd/dt"), lam=ch["lam"],
               nnz=ch["nnz"], xi=dict(zip(lib.names, ch["xi"])), cond=float(np.linalg.cond(Th / np.linalg.norm(Th, axis=0))),
               curve=[dict(lam=r["lam"], val=r["val"], nnz=r["nnz"], equation=equation(lib, r["xi"])) for r in curve],
               test={k: metrics(sim(ch["xi"], D["v_" + k]), D["d_" + k]) for k in tests})
    print(f"[{tag}] {res['equation']} (lam={ch['lam']})", {k: round(v["R"], 5) for k, v in res["test"].items()})
    return res, ch, sim


nso, ch, sim = run_nso(Library(HYST), "NSO")
out["cost"]["NSO_stageII_s"] = time.time() - t0
t0 = time.time()
for k in tests:
    p = sim(ch["xi"], D["v_" + k])
    out["metrics"][k]["NSO"] = metrics(p, D["d_" + k])
    preds[f"NSO_{k}"] = p[keep]
out["cost"]["NSO_predict_s"] = (time.time() - t0) / 3
out["nso"] = nso
for k in tests:
    preds[f"true_{k}"], preds[f"v_{k}"] = D["d_" + k][keep], D["v_" + k][keep]

# Lambda sweep (Experiment 6)
lib = Library(HYST)
Th, tgt = lib(s_s2, D["v_s2"], dv(D["v_s2"])), np.gradient(s_s2, T, axis=1).ravel()
out["lambda_sweep"] = []
for lam in LAM_GRID:
    xi = stlsq(Th, tgt, lam)
    sw = dict(lam=lam, nnz=int(np.count_nonzero(xi)), equation=equation(lib, xi),
              val=rel_err(sim(xi, D["v_val"]), d_val),
              test={k: metrics(sim(xi, D["v_" + k]), D["d_" + k]) for k in tests})
    out["lambda_sweep"].append(sw)
    if exp == 4 and lam in (0.1, 0.001):
        for k in tests:
            preds[f"NSOlam{lam}_{k}"] = sim(xi, D["v_" + k])[keep]

# Library ablation: redundant library and libraries missing one reference term
TRUE_TERMS = {1: ["dv", "|dv|v", "|dv|s"], 2: ["dv", "|dv|s", "dv|s|"], 3: ["dv", "|dv|v", "|dv|s"], 4: ["dv", "|dv|s", "dv|s|"]}
out["ablation"] = {"redundant": run_nso(Library(REDUNDANT), "redundant")[0]}
for term in TRUE_TERMS[exp]:
    out["ablation"]["missing " + term] = run_nso(Library(HYST, drop=[term]), "missing " + term)[0]

save_json(out, f"results/main_exp{exp}_seed{seed}.json")
np.savez_compressed(f"results/preds_exp{exp}_seed{seed}.npz", **preds)
print("done", exp, seed)
