"""Mosaic, synthetic rows by recombination of real rows.

1. Linkage map. The largest canonical correlation rho between two columns defines the distance delta = -ln(rho). The minimum spanning tree
   of the distances orders the columns.
2. Crossover. The ancestor is retained between neighboring columns with probability exp(-g * delta) = rho ** g. At a crossover, a new ancestor is
   selected by similarity to the earlier values of the synthetic row. Every crossover selects a new ancestor, and the probability that two
   columns have the same ancestor is exp(-g * distance along the tree).
3. Inheritance. Continuous columns inherit the residual of the ancestor around a prediction from models that have not learned from the ancestor. Other columns inherit the value.
4. Balance. Ranks of continuous columns and weights of the levels of all other columns maintain the distribution of every column.
5. Cap. A crossover occurs when an ancestor has contributed the share `cap` of the columns.

The ancestor of every value is available in `ancestry` after sampling."""
import numpy as np
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree, shortest_path
from scipy.stats import norm, rankdata

from trees import Bins, Boost


def scores(x):
    return norm.ppf((rankdata(x) - 0.5) / len(x))


class Mosaic:
    """g, number of generations; cap, largest share of a row from one ancestor. The last six arguments replace single components."""

    def __init__(self, g=1.0, cap=0.25, seed=0, trees=60, lr=0.1, leaves=8, folds=5, temp=0.3, knn=15, cont_min=20,
                 linkage=True, match=True, boost=True, residual=True, no_return=True, balance=True):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})

    # -------------------------------------------------------------------------------------------------- encoding
    def _ctx(self, j, x):
        if self.cat[j]:
            return self.G[j][self.first[j][np.searchsorted(self.levels[j], x)]]
        o = self.sorted[j]
        return np.interp(x, self.X[o, j], self.G[j][o, 0])[:, None]

    def _encode(self, X, cat):
        self.X, self.cat = np.asarray(X, float), np.asarray(cat, bool)
        n, d = self.X.shape
        self.levels = [np.unique(self.X[:, j]) for j in range(d)]
        self.first = [np.array([np.where(self.X[:, j] == v)[0][0] for v in self.levels[j]]) for j in range(d)]
        self.sorted = [np.argsort(self.X[:, j], kind="stable") for j in range(d)]
        self.G, self.cont = [], []
        for j in range(d):
            if self.cat[j]:
                O = (self.X[:, j:j + 1] == self.levels[j]).astype(float)
                self.G.append(O - O.mean(0)); self.cont.append(False)
            else:
                s = scores(self.X[:, j])
                self.G.append((s / (s.std() + 1e-12))[:, None]); self.cont.append(len(self.levels[j]) >= self.cont_min)

    # -------------------------------------------------------------------------------------------------- linkage map
    def _map(self):
        n, d = self.X.shape
        W = []
        for j in range(d):
            U, S, _ = np.linalg.svd(self.G[j] - self.G[j].mean(0), full_matrices=False)
            W.append(U[:, S > 1e-6 * max(S[0], 1e-12)])
        R = np.eye(d)
        for i in range(d):
            for j in range(i):
                q = np.linalg.svd(W[i].T @ W[j], compute_uv=False)[0] if W[i].shape[1] and W[j].shape[1] else 0.0
                R[i, j] = R[j, i] = np.sqrt(min(max(q * q - 2.0 / n, 1e-6), 0.9999))
        self.rho, self.delta = R, -np.log(R)
        if self.linkage:
            T = minimum_spanning_tree(np.where(np.eye(d) > 0, 0, self.delta + 1e-9)).toarray()
            T = T + T.T
            root = int(np.argmax((T > 0).sum(0) - 1e-3 * self.delta.mean(0)))
            self.order, self.parent = breadth_first_order(T > 0, root, directed=False)
        else:  # random chain of columns
            self.order = np.random.default_rng(self.seed + 5).permutation(d)
            self.parent = np.full(d, -9999); self.parent[self.order[1:]] = self.order[:-1]
        E = np.zeros((d, d))
        for j in self.order[1:]:
            E[j, self.parent[j]] = E[self.parent[j], j] = max(self.delta[j, self.parent[j]], 1e-9)
        self.tree_delta = shortest_path(E, directed=False)

    def retention(self, g=None):
        """Probability that the ancestor is retained between column j and its parent."""
        g = self.g if g is None else g
        return {j: float(np.exp(-g * self.tree_delta[j, self.parent[j]])) if np.isfinite(g) else 0.0 for j in self.order[1:]}

    def simulate_shares(self, g=None, m=4000, seed=0):
        """Largest share of a row from one ancestor, simulated from the linkage map."""
        U = np.random.default_rng(seed).random((m, self.X.shape[1]))
        lab = np.zeros((m, self.X.shape[1]), int); keep = self.retention(g)
        for j in self.order[1:]:
            lab[:, j] = np.where(U[:, j] < keep[j], lab[:, self.parent[j]], j + 1)
        return largest_share(lab)

    # -------------------------------------------------------------------------------------------------- predictors
    def fit(self, X, cat):
        self._encode(X, cat)
        self._map()
        n, d = self.X.shape
        self.fold = np.random.default_rng(self.seed).permutation(n) % self.folds
        lam = 0.02 * n
        self.models = {}
        for a, j in enumerate(self.order[1:], 1):
            prev = self.order[:a]
            C = np.concatenate([self.G[k] for k in prev], 1)
            Y = self.G[j]
            bins = Bins(C); B = bins(C)
            use, pl, pg = [], np.zeros_like(Y), np.zeros_like(Y)
            for k in range(self.folds):
                tr, te = self.fold != k, self.fold == k
                w = np.linalg.solve(C[tr].T @ C[tr] + lam * np.eye(C.shape[1]), C[tr].T @ Y[tr])
                bs = [Boost(B[tr], Y[tr, q], self.trees, self.lr, self.leaves) for q in range(Y.shape[1])] if self.boost else None
                pl[te] = C[te] @ w
                if self.boost:
                    pg[te] = np.stack([b(B[te]) for b in bs], 1)
                use.append((w, bs))
            D = pg - pl
            mix = np.clip((D * (Y - pl)).sum(0) / ((D * D).sum(0) + 1e-9), 0, 1) if self.boost else np.zeros(Y.shape[1])
            oof = (1 - mix) * pl + mix * pg
            self.models[j] = dict(prev=prev, bins=bins, use=use, mix=mix, oof=oof, res=Y - oof)
        return self

    def _predict(self, M, C):
        """Predictions of the models of all folds, folds x rows x outputs."""
        E, out = M["bins"](C), []
        for w, bs in M["use"]:
            p = C @ w
            if bs is not None and M["mix"].max() > 0.02:
                p = (1 - M["mix"]) * p + M["mix"] * np.stack([b(E) for b in bs], 1)
            out.append(p)
        return np.stack(out)

    # -------------------------------------------------------------------------------------------------- sampling
    def sample(self, m, seed=None, g=None, cap=None):
        rng = np.random.default_rng(self.seed + 1 if seed is None else seed)
        cap = self.cap if cap is None else cap
        n, d = self.X.shape
        keep, most = self.retention(g), max(int(np.floor(cap * d + 1e-9)), 1)
        out, ctx, led = np.zeros((m, d)), [None] * d, np.zeros((m, d), int)
        root = self.order[0]
        led[:, root] = rng.permutation(np.arange(m) % n) if self.balance else rng.integers(0, n, m)
        out[:, root] = self.X[led[:, root], root]
        ctx[root] = self.G[root][led[:, root]]
        for a, j in enumerate(self.order[1:], 1):
            M = self.models[j]
            mu = self._predict(M, np.concatenate([ctx[k] for k in M["prev"]], 1))
            z = led[:, self.parent[j]].copy()
            full = (led[:, self.order[:a]] == z[:, None]).sum(1) >= most
            ix = np.where((rng.random(m) >= keep[j]) | full)[0]
            if len(ix):
                z[ix] = self._cross(j, M, mu, ctx, led[:, self.order[:a]], z, ix, rng)
            led[:, j] = z
            out[:, j] = self.X[z, j]
            if self.cont[j]:
                v = mu[self.fold[z], np.arange(m), 0] + M["res"][z, 0] if self.residual else self.G[j][z, 0]
                u = (np.argsort(np.argsort(v + 1e-12 * rng.random(m))) + rng.random(m)) / m if self.balance else norm.cdf(v)
                out[:, j] = np.interp(u, (np.arange(n) + 0.5) / n, self.X[self.sorted[j], j])
            ctx[j] = self._ctx(j, out[:, j])
        if self.cont[root]:  # the first column uses the rank of the ancestor
            r = np.argsort(self.sorted[root])[led[:, root]]
            out[:, root] = np.interp((r + rng.random(m)) / n, (np.arange(n) + 0.5) / n, self.X[self.sorted[root], root])
        self.ancestry = led
        return out

    def _cross(self, j, M, mu, ctx, used, z, ix, rng):
        n = len(self.X)
        if self.match:
            # distance to the prediction and to the values of three earlier columns
            sd = M["res"].std() + 1e-9
            info = -0.5 * np.log(1 - np.minimum(self.rho[j] ** 2, 0.9999))
            top = sorted(M["prev"], key=lambda k: -info[k])[:3]
            w = {k: np.sqrt(max(info[k], 1e-6) / (info[top].sum() + 1e-6)) for k in top}
            A = np.concatenate([self.G[k] * w[k] for k in top], 1)
            Q = np.concatenate([ctx[k][ix] * w[k] for k in top], 1)
            D = (Q ** 2).sum(1)[:, None] + (A ** 2).sum(1)[None] - 2 * Q @ A.T
            for k in range(self.folds):  # predictions without the fold of the candidate
                t = np.where(self.fold == k)[0]
                P, R = mu[k][ix] / sd, M["oof"][t] / sd
                D[:, t] += (P ** 2).sum(1)[:, None] + (R ** 2).sum(1)[None] - 2 * P @ R.T
            D = np.maximum(D, 0)
            if self.no_return:
                D[np.arange(len(ix))[:, None], used[ix]] = np.inf
            h = np.partition(D, self.knn, 1)[:, self.knn:self.knn + 1] * self.temp + 1e-6
            L = -D / (2 * h)
        else:  # random ancestors
            L = np.zeros((len(ix), n))
        if self.no_return:
            L[np.arange(len(ix))[:, None], used[ix]] = -np.inf
        if self.balance and not self.cont[j]:
            lv = np.searchsorted(self.levels[j], self.X[:, j])
            O = (lv[:, None] == np.arange(len(self.levels[j]))).astype(float)
            stay = np.ones(len(z), bool); stay[ix] = False
            want = np.maximum(O.mean(0) * len(z) - O[z[stay]].sum(0), 0.2)
            want *= len(ix) / want.sum()
            P = np.exp(L - L.max(1, keepdims=True)) @ O + 1e-12
            b = np.zeros(O.shape[1])
            for _ in range(8):
                p = P * np.exp(b)
                b = np.clip(b + 0.8 * np.log(want / np.maximum((p / p.sum(1, keepdims=True)).sum(0), 1e-9)), -3, 3)
            L = L + b[lv]
        return (L + rng.gumbel(size=L.shape)).argmax(1)


# ------------------------------------------------------------------------------------------------------ ancestry statistics
def largest_share(led):
    """Largest share of a row from one ancestor, for every row."""
    s = np.sort(led, 1)
    best, cur = np.ones(len(led), int), np.ones(len(led), int)
    for k in range(1, led.shape[1]):
        cur = np.where(s[:, k] == s[:, k - 1], cur + 1, 1)
        best = np.maximum(best, cur)
    return best / led.shape[1]


def n_ancestors(led):
    return 1 + (np.diff(np.sort(led, 1), axis=1) > 0).sum(1)


def exposure(led, n):
    """Maximum contribution of every training row, the largest share of one synthetic row that originates from the training row."""
    d = led.shape[1]
    e = np.zeros(n)
    for j in range(d):
        c = (led == led[:, j:j + 1]).sum(1) / d
        np.maximum.at(e, led[:, j], c)
    return e
