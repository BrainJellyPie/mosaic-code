"""The 14 other generators with one interface, gen(X, cat, m, seed), which returns m synthetic rows with categories as codes.

Published software or published network, loss and sampler: synthpop (R), CTGAN, TVAE, TabDDPM, TabSyn, TabDiff, ForestFlow, ARF, UnmaskingTrees, NRGBoost, TabularARGN.
Implementation from the published description: Gaussian copula, SMOTE, Bayesian network."""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

warnings.filterwarnings("ignore")
DEVICE = os.environ.get("MOSAIC_DEVICE", "cpu")
HERE = os.path.relpath(os.path.dirname(os.path.abspath(__file__)))
THIRD = os.environ.get("MOSAIC_THIRD_PARTY", os.path.join(HERE, "..", "third_party"))
RSCRIPT = os.environ.get("MOSAIC_RSCRIPT", "Rscript")
PY_ARGN = os.environ.get("MOSAIC_ARGN_PYTHON", os.path.join(HERE, "..", "venv_argn", "bin", "python"))


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def format_values(S, X, cat):
    """Gives synthetic values the format of the training data (decimal places, range, levels)."""
    S = np.array(S, float)
    for j in range(X.shape[1]):
        u = np.unique(X[:, j])
        if cat[j] or len(u) < 20:
            S[:, j] = u[np.clip(np.searchsorted((u[1:] + u[:-1]) / 2, S[:, j]), 0, len(u) - 1)] if len(u) > 1 else u[0]
        else:
            k = next((k for k in range(7) if np.allclose(u * 10 ** k, np.round(u * 10 ** k), rtol=0, atol=1e-6 * max(1, np.abs(u).max() * 10 ** k * 1e-6))), None)
            S[:, j] = np.clip(S[:, j] if k is None else np.round(S[:, j], k), u[0], u[-1])
    return S


# ------------------------------------------------------------------------------------------------ statistical models
def independent(X, cat, m, seed):
    rng = np.random.default_rng(seed)
    return np.stack([rng.choice(X[:, j], m) for j in range(X.shape[1])], 1)


def gaussian_copula(X, cat, m, seed):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    U = np.stack([(rankdata(X[:, j] + 1e-9 * rng.random(n) * (X[:, j].std() + 1)) - 0.5) / n for j in range(d)], 1)
    S = np.corrcoef(norm.ppf(U).T) * 0.99 + 0.01 * np.eye(d)
    V = norm.cdf(rng.multivariate_normal(np.zeros(d), S, m))
    return np.stack([np.quantile(X[:, j], V[:, j], method="inverted_cdf" if cat[j] else "linear") for j in range(d)], 1)


def smote(X, cat, m, seed, k=5):
    rng = np.random.default_rng(seed)
    Z = np.concatenate([(X[:, j:j + 1] == np.unique(X[:, j])).astype(float) if cat[j] else ((X[:, j] - X[:, j].mean()) / (X[:, j].std() + 1e-12))[:, None] for j in range(X.shape[1])], 1)
    D = (Z ** 2).sum(1)[:, None] + (Z ** 2).sum(1)[None] - 2 * Z @ Z.T
    np.fill_diagonal(D, np.inf)
    N = np.argpartition(D, k, 1)[:, :k]
    i = rng.integers(0, len(X), m); j = N[i, rng.integers(0, k, m)]; a = rng.random((m, 1))
    return np.where(cat, np.where(a < 0.5, X[i], X[j]), X[i] + a * (X[j] - X[i]))


def bayes_net(X, cat, m, seed, bins=12):
    """Chow-Liu tree on quantile bins with uniform values inside a bin."""
    from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree
    rng = np.random.default_rng(seed)
    n, d = X.shape
    E, C = [], np.zeros((n, d), int)
    for j in range(d):
        if cat[j] or len(np.unique(X[:, j])) <= bins:
            u = np.unique(X[:, j]); E.append(("v", u)); C[:, j] = np.searchsorted(u, X[:, j])
        else:
            q = np.unique(np.quantile(X[:, j], np.linspace(0, 1, bins + 1))); E.append(("b", q)); C[:, j] = np.clip(np.searchsorted(q, X[:, j], "right") - 1, 0, len(q) - 2)
    K = C.max(0) + 1
    tab = lambda i, j: np.histogram2d(C[:, i], C[:, j], bins=(np.arange(K[i] + 1), np.arange(K[j] + 1)))[0]
    I = np.zeros((d, d))
    for i in range(d):
        for j in range(i):
            p = tab(i, j) / n; e = p.sum(1, keepdims=True) * p.sum(0, keepdims=True)
            I[i, j] = I[j, i] = (p[p > 0] * np.log(p[p > 0] / e[p > 0])).sum()
    T = minimum_spanning_tree(np.where(np.eye(d) > 0, 0, I.max() + 1e-3 - I)).toarray()
    o, pa = breadth_first_order(T + T.T, 0, directed=False)
    S = np.zeros((m, d), int)
    S[:, o[0]] = rng.choice(C[:, o[0]], m)
    for j in o[1:]:
        t = tab(pa[j], j) + 0.05 * np.bincount(C[:, j], minlength=K[j]) / n
        c = np.cumsum(t / t.sum(1, keepdims=True), 1)
        S[:, j] = np.minimum((rng.random(m)[:, None] > c[S[:, pa[j]]]).sum(1), K[j] - 1)
    out = np.zeros((m, d))
    for j in range(d):
        k, v = E[j]
        out[:, j] = v[S[:, j]] if k == "v" else v[S[:, j]] + rng.random(m) * (v[S[:, j] + 1] - v[S[:, j]])
    return out


# ------------------------------------------------------------------------------------------------ statistics and trees
def synthpop(X, cat, m, seed, minbucket=5):
    """R package synthpop, sequential classification and regression trees with smoothing of continuous columns."""
    with tempfile.TemporaryDirectory() as d:
        pd.DataFrame(X, columns=[f"c{j}" for j in range(X.shape[1])]).to_csv(d + "/x.csv", index=False)
        cont = [f"c{j}" for j in range(X.shape[1]) if not cat[j] and len(np.unique(X[:, j])) >= 20]
        # six decimal places are used for numbers in scientific notation
        code = f"""suppressPackageStartupMessages(library(synthpop)); assignInNamespace('decimalplaces', function(x) 6, 'synthpop'); x <- read.csv('{d}/x.csv')
for (k in c({','.join(f"'c{j}'" for j in range(X.shape[1]) if cat[j])})) x[[k]] <- factor(x[[k]])
sm <- list({','.join(f"{c}='spline'" for c in cont)})
s <- syn(x, m=1, k={m}, seed={seed + 1}, print.flag=FALSE, minnumlevels=0, maxfaclevels=80, cart.minbucket={minbucket}{', smoothing=sm' if cont else ''})
write.csv(s$syn, '{d}/s.csv', row.names=FALSE)"""
        open(d + "/r.R", "w").write(code)
        r = subprocess.run([RSCRIPT, "--vanilla", d + "/r.R"], capture_output=True, text=True, cwd=d)
        if not os.path.exists(d + "/s.csv"):
            raise RuntimeError(r.stderr[-300:])
        S = pd.read_csv(d + "/s.csv").to_numpy(float)
    for j in np.where(~np.isfinite(S).all(0))[0]:  # columns that are proportional to another column
        r = np.abs(np.nan_to_num(np.corrcoef(X.T)[j])); r[~np.isfinite(S).all(0)] = 0
        k = int(np.argmax(r)); o = np.unique(X[:, k], return_index=True)[1]
        b = ~np.isfinite(S[:, j]); S[b, j] = np.interp(S[b, k], X[o, k], X[o, j])
    return S


def arf(X, cat, m, seed):
    if not hasattr(np, "in1d"):
        np.in1d = np.isin
    from arfpy import arf as A
    np.random.seed(seed)
    D = pd.DataFrame({j: (pd.Categorical(X[:, j].astype(int).astype(str)) if cat[j] else X[:, j]) for j in range(X.shape[1])})
    with quiet():
        a = A.arf(x=D, verbose=False, random_state=seed); a.forde(); S = a.forge(n=m)
    return np.stack([S[j].astype(float).to_numpy() for j in range(X.shape[1])], 1)


def forest_flow(X, cat, m, seed, n_t=10, K=10, trees=50):
    from ForestDiffusion import ForestDiffusionModel
    if not hasattr(ForestDiffusionModel, "_clip0"):
        ForestDiffusionModel._clip0 = ForestDiffusionModel.clip_extremes
        ForestDiffusionModel.clip_extremes = lambda self, X: self._clip0(np.array(X))
    np.random.seed(seed)
    ci = [j for j in range(X.shape[1]) if cat[j] and len(np.unique(X[:, j])) > 2]
    bi = [j for j in range(X.shape[1]) if cat[j] and len(np.unique(X[:, j])) <= 2]
    ii = [j for j in range(X.shape[1]) if not cat[j] and np.all(X[:, j] == np.round(X[:, j])) and len(np.unique(X[:, j])) < 50]
    K = int(os.environ.get("MOSAIC_FF_K", K))  # number of noise samples for each training row
    f = ForestDiffusionModel(X, label_y=None, n_t=n_t, duplicate_K=K, bin_indexes=bi, cat_indexes=ci, int_indexes=ii, diffusion_type="flow", n_jobs=1, seed=seed, n_estimators=trees)
    return np.asarray(f.generate(batch_size=m), float)[:, : X.shape[1]]


def unmasking_trees(X, cat, m, seed, K=6):
    from utrees import UnmaskingTrees
    from utrees.kdi_quantizer import KDIQuantizer
    if not hasattr(KDIQuantizer, "_validate_data"):  # compatibility with recent versions of scikit-learn
        from sklearn.utils.validation import validate_data
        KDIQuantizer._validate_data = lambda self, X, **k: validate_data(self, X, **k)
    q = ["categorical" if cat[j] else "integer" if np.all(X[:, j] == np.round(X[:, j])) else "continuous" for j in range(X.shape[1])]
    with quiet():
        u = UnmaskingTrees(duplicate_K=K, random_state=seed, xgboost_kwargs=dict(n_jobs=1)).fit(X, quantize_cols=q)
        S = np.asarray(u.generate(n_generate=m), float)
    for j in np.where(cat)[0]:
        lv = np.unique(X[:, j]); S[:, j] = lv[np.abs(S[:, j:j + 1] - lv).argmin(1)]
    return S


def nrgboost(X, cat, m, seed, trees=80, chain=10000):
    from nrgboost import Dataset, NRGBooster
    D = pd.DataFrame({f"c{j}": (pd.Categorical(X[:, j].astype(int)) if cat[j] else X[:, j]) for j in range(X.shape[1])})
    rng = np.random.default_rng(seed); p = rng.permutation(len(X)); v, t = p[: len(X) // 5], p[len(X) // 5:]
    P = dict(num_trees=trees, shrinkage=0.15, max_leaves=64, max_ratio_in_leaf=2, num_model_samples=chain, p_refresh=0.1, num_chains=16, burn_in=100, num_threads=1)
    with quiet():
        # number of trees by the prediction of the target in held-out rows, followed by a fit to all training rows
        c = f"c{X.shape[1] - 1}"
        M = NRGBooster.fit(Dataset(D.iloc[t].reset_index(drop=True)), dict(P), seed=seed)
        y = X[v, -1]
        if cat[-1]:
            lv = {a: i for i, a in enumerate(D[c].cat.categories)}
            k = np.array([lv[int(a)] for a in y])
            s = [np.mean(np.asarray(q)[np.arange(len(k)), k]) for q in M.predict(D.iloc[v].reset_index(drop=True), c, cumulative=True)]
        else:
            s = [-np.mean((np.asarray(q) - y) ** 2) for q in M.predict(D.iloc[v].reset_index(drop=True), c, cumulative=True)]
        b = int(np.argmax(s)) + 1
        M = NRGBooster.fit(Dataset(D), dict(P, num_trees=max(b, 5)), seed=seed)
        S = M.sample(m, num_steps=100, seed=seed, num_threads=1)
    return np.stack([S[c].astype(float).to_numpy() for c in D.columns], 1)


# ------------------------------------------------------------------------------------------------ neural generators
def _sdv(kind, X, cat, m, seed, epochs):
    import torch
    from ctgan import CTGAN, TVAE
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(1)
    D = pd.DataFrame(X, columns=[f"c{j}" for j in range(X.shape[1])])
    dc = [f"c{j}" for j in range(X.shape[1]) if cat[j]]
    for c in dc:
        D[c] = D[c].astype(int).astype(str)
    b = min(500, max(20, len(X) // 2)) // 10 * 10
    C = CTGAN if kind == "ctgan" else TVAE
    try:
        M = C(epochs=epochs, batch_size=b, enable_gpu=False)
    except TypeError:
        M = C(epochs=epochs, batch_size=b, cuda=DEVICE != "cpu")
    with quiet():
        M.fit(D, dc)
    S = M.sample(m)
    return np.stack([S[c].astype(float).to_numpy() for c in D.columns], 1)


def ctgan(X, cat, m, seed):
    return _sdv("ctgan", X, cat, m, seed, 500)


def tvae(X, cat, m, seed):
    return _sdv("tvae", X, cat, m, seed, 500)


def _split(X, cat):
    """Normal scores of continuous columns and codes of categorical columns, with the inverse transformation."""
    n = len(X); num, ca = np.where(~cat)[0], np.where(cat)[0]
    Q = np.stack([norm.ppf((rankdata(X[:, j]) - 0.5) / n) for j in num], 1) if len(num) else np.zeros((n, 0))
    lev = [np.unique(X[:, j]) for j in ca]
    C = np.stack([np.searchsorted(l, X[:, j]) for l, j in zip(lev, ca)], 1) if len(ca) else np.zeros((n, 0), int)

    def back(q, c):
        out = np.zeros((len(q) if len(num) else len(c), X.shape[1]))
        for a, j in enumerate(num):
            v = np.interp(norm.cdf(np.nan_to_num(q[:, a])), (np.arange(n) + 0.5) / n, np.sort(X[:, j]))
            u = np.unique(X[:, j])
            if len(u) < 20 or np.all(u == np.round(u)):  # integer columns and columns with few values retain their levels
                v = u[np.clip(np.searchsorted((u[1:] + u[:-1]) / 2, v), 0, len(u) - 1)]
            out[:, j] = v
        for a, j in enumerate(ca):
            out[:, j] = lev[a][np.clip(c[:, a].astype(int), 0, len(lev[a]) - 1)]
        return out
    return Q, C, [len(l) for l in lev], back


def tabddpm(X, cat, m, seed, steps=5000, T=200):
    import torch
    sys.path.insert(0, os.path.join(THIRD, "tab-ddpm"))
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda f: f
    from tab_ddpm.gaussian_multinomial_diffsuion import GaussianMultinomialDiffusion
    from tab_ddpm.modules import MLPDiffusion
    torch.manual_seed(seed); torch.set_num_threads(1)
    Q, C, K, back = _split(X, cat); n = len(X)
    K = np.array(K) if K else np.array([0])
    D = torch.tensor(np.c_[Q, C], dtype=torch.float32)
    dif = GaussianMultinomialDiffusion(K, Q.shape[1], MLPDiffusion(Q.shape[1] + int(K.sum()), 0, False, dict(d_layers=[256, 256], dropout=0.0)), num_timesteps=T, scheduler="cosine")
    op = torch.optim.AdamW(dif.parameters(), lr=1.5e-3, weight_decay=1e-5)
    dif.train()
    for s in range(steps):
        for g in op.param_groups:
            g["lr"] = 1.5e-3 * (1 - s / steps)
        x = D[torch.randint(0, n, (256,))]
        a, b = dif.mixed_loss(x, {"y": torch.zeros(len(x))})
        op.zero_grad(); (a + b).backward(); op.step()
    dif.eval()
    with torch.no_grad(), quiet():
        S, _ = dif.sample_all(int(m * 1.05) + 10, 2000, torch.tensor([1.0]), ddim=False)
    S = S.numpy(); S = S[np.isfinite(S).all(1)][:m]
    return back(S[:, :Q.shape[1]], S[:, Q.shape[1]:])


def tabsyn(X, cat, m, seed, vae_steps=1500, dif_steps=4000, width=256, batch=256):
    """TabSyn with the published autoencoder, denoising network, loss and sampler."""
    import torch
    sys.path.insert(0, os.path.join(THIRD, "tabsyn"))
    with quiet():
        from tabsyn.diffusion_utils import sample
        from tabsyn.model import MLPDiffusion, Model
        from tabsyn.vae.model import Decoder_model, Encoder_model, Model_VAE
    torch.manual_seed(seed); torch.set_num_threads(1)
    Q, C, K, back = _split(X, cat); dn = Q.shape[1]
    xn, xc = torch.tensor(Q).float(), torch.tensor(C).long() if K else None
    A = (2, dn, K if K else None, 4)
    with quiet():
        V = Model_VAE(*A[:2], K, 4, n_head=1, factor=32, bias=True) if K else None
    if V is None:  # the decoder requires at least one categorical column
        K, xc, C = [2], torch.zeros(len(X), 1).long(), np.zeros((len(X), 1), int); xc[0] = 1
        const = True
        with quiet():
            V = Model_VAE(2, dn, K, 4, n_head=1, factor=32, bias=True)
    else:
        const = False
    op = torch.optim.Adam(V.parameters(), lr=1e-3); beta, best, wait, run = 1e-2, np.inf, 0, []
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(op, factor=0.95, patience=10)
    ce = torch.nn.CrossEntropyLoss()
    for s in range(vae_steps):
        ix = torch.randint(0, len(xn), (batch,)); an, ac = xn[ix], xc[ix]
        rn, rc, mu, lv = V(an, ac)
        l1 = (an - rn).pow(2).mean() if dn else 0.0; l2 = sum(ce(q, ac[:, i]) for i, q in enumerate(rc)) / len(rc)
        kl = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).mean()
        loss = l1 + l2 + beta * kl
        op.zero_grad(); loss.backward(); op.step()
        run.append(float(l1 + l2))
        if (s + 1) % 10:  # schedule for ten minibatches
            continue
        r = float(np.mean(run)); run = []; sch.step(r)
        if r < best:
            best, wait = r, 0
        else:
            wait += 1
            if wait >= 10 and beta > 1e-5:
                beta *= 0.7; wait = 0
    with quiet():
        En, De = Encoder_model(2, dn, K, 4, n_head=1, factor=32), Decoder_model(2, dn, K, 4, n_head=1, factor=32)
    En.load_weights(V); De.load_weights(V)
    with torch.no_grad():
        z = En(xn, xc)[:, 1:]
    tok = z.shape[1]; z = z.reshape(len(z), -1); mean = z.mean(0); y = (z - mean) / 2
    M = Model(denoise_fn=MLPDiffusion(y.shape[1], width), hid_dim=y.shape[1])
    op = torch.optim.Adam(M.parameters(), lr=1e-3); sch = torch.optim.lr_scheduler.ReduceLROnPlateau(op, factor=0.9, patience=20)
    M.train(); run = []
    for s in range(dif_steps):
        loss = M(y[torch.randint(0, len(y), (batch,))]).mean()
        op.zero_grad(); loss.backward(); op.step(); run.append(float(loss))
        if (s + 1) % 10 == 0:
            sch.step(float(np.mean(run))); run = []
    M.eval()
    with torch.no_grad():
        g = sample(M.denoise_fn_D, m, y.shape[1], device=DEVICE) * 2 + mean
        hn, hc = De(g.float().reshape(m, tok, -1))
    c = np.zeros((m, 0)) if const else torch.stack([q.argmax(-1) for q in hc], 1).numpy()
    return back(hn.numpy(), c)


def tabdiff(X, cat, m, seed, steps=2500, width=256, batch=256):
    """TabDiff with the published network, noise schedules, loss and sampler."""
    import copy
    import torch
    sys.path.insert(0, os.path.join(THIRD, "TabDiff"))
    from tabdiff.models.unified_ctime_diffusion import UnifiedCtimeDiffusion
    from tabdiff.modules.main_modules import Model, UniModMLP
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(1)
    Q, C, K, back = _split(X, cat); K = np.array(K, int); dn = Q.shape[1]
    D = torch.tensor(np.c_[Q, C]).float()
    net = Model(UniModMLP(d_numerical=dn, categories=(K + 1).tolist(), num_layers=2, d_token=4, n_head=1, factor=32, bias=True, dim_t=width, use_mlp=True), precond=True, sigma_data=1.0, net_conditioning="sigma")
    dif = UnifiedCtimeDiffusion(num_classes=K, num_numerical_features=dn, denoise_fn=net, y_only_model=None, num_timesteps=50, scheduler="power_mean_per_column", cat_scheduler="log_linear_per_column", noise_dist="uniform_t",
                                sampler_params=dict(stochastic_sampler=True, second_order_correction=True), edm_params=dict(precond=True, sigma_data=1.0, net_conditioning="sigma"), noise_dist_params=dict(P_mean=-1.2, P_std=1.2),
                                noise_schedule_params=dict(sigma_min=0.002, sigma_max=80, rho=7, eps_max=1e-3, eps_min=1e-5, rho_init=7.0, rho_offset=5.0, k_init=-6.0, k_offset=1.0), device=torch.device(DEVICE))
    op = torch.optim.AdamW(dif.parameters(), lr=1e-3, weight_decay=0); sch = torch.optim.lr_scheduler.ReduceLROnPlateau(op, factor=0.9, patience=50)
    ema, run = copy.deepcopy(dif.state_dict()), []
    for s in range(steps):
        dif.train(); a, b = dif.mixed_loss(D[torch.randint(0, len(D), (batch,))]); loss = a + (1 - s / steps) * b
        op.zero_grad(); loss.backward(); op.step(); run.append(float(a + b))
        if (s + 1) % 10 == 0:
            sch.step(float(np.mean(run))); run = []
        with torch.no_grad():
            for k, v in dif.state_dict().items():
                if v.dtype.is_floating_point:
                    ema[k].mul_(0.997).add_(v, alpha=0.003)
    dif.load_state_dict(ema); dif.eval()
    with quiet(), torch.no_grad():
        S = dif.sample_all(m, m).numpy()
    return back(S[:, :dn], S[:, dn:])


def tabular_argn(X, cat, m, seed):
    """TabularARGN from the package mostlyai-engine, installed in a separate environment."""
    with tempfile.TemporaryDirectory() as d:
        np.savez(d + "/x.npz", X=X, cat=cat)
        r = subprocess.run([PY_ARGN, os.path.join(HERE, "tabularargn.py"), d, str(m), str(seed)], capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
        if not os.path.exists(d + "/s.npy"):
            raise RuntimeError(((r.stdout + r.stderr).strip().splitlines() or ["no output"])[-1])
        return np.load(d + "/s.npy")


STATISTICAL = {"Gaussian copula": gaussian_copula, "Bayesian network": bayes_net, "SMOTE": smote, "synthpop": synthpop, "ARF": arf, "Independent columns": independent}
LEARNED = {"UnmaskingTrees": unmasking_trees, "NRGBoost": nrgboost, "ForestFlow": forest_flow, "CTGAN": ctgan, "TVAE": tvae, "TabDDPM": tabddpm, "TabSyn": tabsyn, "TabDiff": tabdiff, "TabularARGN": tabular_argn}
ALL = {**STATISTICAL, **LEARNED}
