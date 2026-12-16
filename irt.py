"""Penalized Rasch and marginal explanatory Rasch fits, with centered abilities."""
import numpy as np
import pandas as pd

PRECISION = 1 / 9
EXCLUDED = ("exposed", "exposed_checkpoint")


def build_response_matrix(df, task, version, exclude_roles=EXCLUDED):
    d = df[(df.task == task) & (df.prompt_version == version)]
    if d.role.isna().any() or d.groupby("model").role.nunique().ne(1).any():
        raise ValueError("ambiguous model roles")
    d = d[~d.role.isin(exclude_roles)]
    if d.empty or d.duplicated(["item_id", "model", "sample"]).any():
        raise ValueError("empty panel or duplicate sample")
    if not d.correct.isin([0, 1]).all() or d.wrapper_version.nunique() != 1:
        raise ValueError("invalid scores or mixed wrappers")
    meta = d[["item_id", "task", "generator", "size", "level"]].drop_duplicates()
    meta = meta.set_index("item_id")
    if not meta.index.is_unique:
        raise ValueError("inconsistent item metadata")
    samples = d.groupby(["model", "item_id"]).correct
    y = samples.mean().unstack()
    return y, samples.size().unstack(fill_value=0), meta.loc[y.columns]


def item_features(item):
    """Reduced coding of generator knobs, see docs/irt_calibration.md."""
    p = item["params"]
    home = int(item["generator"] != "reasoning_gym")
    s = p["size"]
    x = dict(intercept=1, size=s, home=home, home_size=home*s)
    if item["task"] == "futoshiki":
        x.update(level=p["level"], home_level=home*p["level"],
                 signs=p["native"]["num_inequality_signs"] if home else 0)
    return x


def _inputs(Y, weights):
    y, w = np.asarray(Y, float), np.asarray(weights, float)
    if y.shape != w.shape or y.ndim != 2 or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("invalid matrix or weights")
    y = np.where(w > 0, y, 0.)
    if not np.isfinite(y).all() or ((y < 0) | (y > 1)).any():
        raise ValueError("invalid response")
    if not w.sum(0).all() or not w.sum(1).all():
        raise ValueError("empty row or column")
    links = (w > 0) @ (w > 0).T
    if not np.linalg.matrix_power(links, len(y))[0].all():
        raise ValueError("disconnected respondents")
    # Orthonormal coordinates for the zero-sum ability subspace.
    basis = np.linalg.qr(np.eye(len(y))[:, :-1] - np.eye(len(y))[:, [-1]])[0]
    return y*w, w, basis


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -700, 700)))


def item_information(theta, b):
    p = _sigmoid(np.asarray(theta) - np.asarray(b))
    return p * (1-p)


def _extremes(k, w):
    def edge(axis):
        return (k.sum(axis) == 0) | (k.sum(axis) == w.sum(axis))
    return dict(extreme_models=edge(1), extreme_items=edge(0))


def fit_rasch(Y, weights):
    """Newton with diagonal item block eliminated via Schur complement."""
    k, w, u = _inputs(Y, weights)
    a = np.zeros(u.shape[1])
    b = np.zeros(w.shape[1])
    converged = False

    def loss(a, b):
        z = (u @ a)[:, None] - b
        return (w*np.logaddexp(0, z) - k*z).sum() + PRECISION*(a@a + b@b)/2

    for _ in range(100):
        p = _sigmoid((u @ a)[:, None] - b)
        err = k - w*p
        v = w*p*(1-p)
        cross = u.T @ v
        diag = v.sum(0) + PRECISION
        schur = u.T @ ((v.sum(1)+PRECISION)[:, None]*u) - (cross/diag) @ cross.T
        cov = np.linalg.inv(schur)
        gb = -err.sum(0) - PRECISION*b
        da = cov @ (u.T @ err.sum(1) - PRECISION*a + cross @ (gb/diag))
        db = (gb + cross.T @ da)/diag
        if np.linalg.norm(da) + np.linalg.norm(db) < 1e-6:
            converged = True
            break
        step, old = 1., loss(a, b)
        while step > 1e-8 and loss(a+step*da, b+step*db) > old + 1e-10:
            step /= 2
        a += step*da
        b += step*db
    return dict(theta=u@a, b_free=b, theta_se=np.sqrt(np.diag(u@cov@u.T)),
                b_free_se=np.sqrt(1/diag + (cross*(cov@cross)).sum(0)/diag**2),
                converged=converged, **_extremes(k, w))


def _minimize(fun, start):
    """Inverse BFGS with backtracking for a smooth negative log marginal likelihood."""
    z = start.copy()
    val, g = fun(z)
    identity = np.eye(len(z))
    inv = identity / 100
    for _ in range(150):
        if np.max(abs(g)) < 1e-5:
            break
        direction = -inv @ g
        scale = 1.
        while scale > 1e-12:
            step = direction * scale
            candidate, grad = fun(z + step)
            if candidate <= val + 1e-4*(g@step) + 1e-11:
                break
            scale /= 2
        else:
            break
        change = grad - g
        curvature = change @ step
        if curvature > 1e-15:
            t = identity - np.outer(step, change)/curvature
            inv = t@inv@t.T + np.outer(step, step)/curvature
        z, val, g = z+step, candidate, grad
    return val, z, bool(np.max(abs(g)) < 1e-5)


def fit_lltm(Y, weights, X, nodes=21):
    """Marginalize a normal residual shared by all responses to each item."""
    k, w, u = _inputs(Y, weights)
    x = np.asarray(X, float)
    if x.ndim != 2 or len(x) != w.shape[1] or not np.isfinite(x).all():
        raise ValueError("invalid design")
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("remove aliased features")
    m = u.shape[1]
    # Equal features, counts and total successes give identical item integrals.
    # The remaining linear term depends only on respondent success totals.
    grouped, freq = np.unique(np.column_stack([x, w.T, k.sum(0)]), axis=0, return_counts=True)
    design = grouped[:, :x.shape[1]]
    counts = grouped[:, x.shape[1]:-1]
    hits = grouped[:, -1]
    roots, mass = np.polynomial.hermite.hermgauss(nodes)
    roots *= np.sqrt(2)
    log_mass = np.log(mass/np.sqrt(np.pi))

    def objective(z):
        a, eta, tau = z[:m], z[m:-1], z[-1]
        theta = u @ a
        difficulty = (design@eta)[:, None] + tau*roots
        logits = theta - difficulty[:, :, None]
        terms = np.einsum("ij,ikj->ik", counts, np.logaddexp(0, logits))
        ll = log_mass - hits[:, None]*difficulty - terms
        peak = ll.max(1)
        prob = np.exp(ll - peak[:, None])
        norm = prob.sum(1)
        post = prob * (freq/norm)[:, None]
        val = freq @ (peak + np.log(norm)) + theta @ k.sum(1)
        expected = _sigmoid(logits) * counts[:, None, :]
        gt = k.sum(1) - np.einsum("ik,ikj->j", post, expected)
        gb = post*(expected.sum(2) - hits[:, None])
        grad = np.r_[u.T@gt, design.T@gb.sum(1), gb.sum(0)@roots]
        return PRECISION*(z@z)/2 - val, PRECISION*z - grad

    start = np.zeros(m+x.shape[1]+1)
    def boundary(z):
        val, grad = objective(z)
        grad[-1] = 0.
        return val, grad

    null = _minimize(boundary, start)
    start = null[1].copy()
    start[-1] = .8
    alt = _minimize(objective, start)
    _, z, ok = alt if alt[0] < null[0]-1e-8 else null
    # At the zero-variance boundary report fixed-effect curvature conditional on tau=0.
    dim = len(z) - int(z[-1] == 0)
    h = 1e-4
    hess = np.stack([(objective(z+d)[1] - objective(z-d)[1])[:dim]/(2*h)
                     for d in h*np.eye(len(z))[:dim]])
    hess = (hess+hess.T)/2
    positive = bool(np.linalg.eigvalsh(hess).min() > 0)
    cov = np.linalg.inv(hess) if positive else np.full_like(hess, np.nan)
    eta = z[m:-1]
    block = cov[m:m+len(eta), m:m+len(eta)]
    return dict(theta=u@z[:m], theta_se=np.sqrt(np.diag(u@cov[:m, :m]@u.T)),
                eta=eta, eta_se=np.sqrt(np.diag(block)), b_pred=x@eta,
                b_pred_se=np.sqrt(((x@block)*x).sum(1)), resid_var=z[-1]**2,
                converged=ok and positive, **_extremes(k, w))
