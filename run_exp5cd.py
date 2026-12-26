"""Experiments 5c (number of training functions) and 5d (shift of amplitude and frequency)
on the system of Experiment 1.
Usage: python run_exp5cd.py {ntrain|shift} SEED"""
import os, sys
import numpy as np
from nso import *

mode, seed = sys.argv[1], int(sys.argv[2])
os.makedirs("results", exist_ok=True)
S, D = SYSTEMS[1], make_data(1)
lib = Library(HYST)
sim = lambda xi, v: integrate(model_rhs(lib, xi), v)
grad = lambda x: np.gradient(x, T_GRID, axis=1)
rng = np.random.default_rng(500 + seed)


def fno_nso(v_tr, d_tr, v_s2, v_val, tests):
    fno = Operator("FNO", seed).fit(v_tr, d_tr, verbose=False)
    d_s2, d_val = fno.predict(v_s2), fno.predict(v_val)
    Th, tgt = lib(d_s2, v_s2, grad(v_s2)), grad(d_s2).ravel()
    ch, _ = select_lambda(lambda lam: stlsq(Th, tgt, lam), sim, v_val, d_val)
    r = dict(equation=equation(lib, ch["xi"], "dd/dt"), nnz=ch["nnz"], xi=dict(zip(lib.names, ch["xi"])), test={})
    for k, (v, d) in tests.items():
        r["test"][k] = dict(FNO=metrics(fno.predict(v), d), NSO=metrics(sim(ch["xi"], v), d))
    print(r["equation"], {k: (round(x["FNO"]["R"], 4), round(x["NSO"]["R"], 4)) for k, x in r["test"].items()})
    return r


out = dict(mode=mode, seed=seed, runs={})
if mode == "ntrain":
    tests = {k: (D["v_" + k], D["d_" + k]) for k in ["test_sine", "test_rbf", "test_matern"]}
    for N in [25, 50, 100, 250, 500]:
        print("N_train =", N)
        out["runs"][N] = fno_nso(D["v_train"][:N], D["d_train"][:N], D["v_s2"], D["v_val"], tests)
else:
    # train on A <= 0.5 at 4*pi; test on larger amplitudes and other frequencies
    gen = lambda num, f, a0, a1: (lambda v: (v, integrate(S["f"], v)))(sine_fields(rng, num, f, a0, a1))
    v_tr, d_tr = gen(1000, 4, 0, 0.5)
    v_s2, _ = gen(500, 4, 0, 0.5)
    v_val, _ = gen(250, 4, 0, 0.5)
    tests = {"A<=0.5, 4pi (in-dist.)": gen(1000, 4, 0, 0.5), "0.5<A<=1, 4pi": gen(1000, 4, 0.5, 1.0),
             "A<=1, 2pi": gen(1000, 2, 0, 1.0), "A<=1, 8pi": gen(1000, 8, 0, 1.0),
             "RBF": (D["v_test_rbf"], D["d_test_rbf"])}
    out["runs"]["shift"] = fno_nso(v_tr, d_tr, v_s2, v_val, tests)
save_json(out, f"results/scarcity_{mode}_seed{seed}.json")
print("done")
