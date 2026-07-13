"""
hawkes_baseline.py -- marked multivariate Hawkes process baseline for Bridge Cascade
Graphs (SEISMIC/DeepHawkes lineage). A non-graph-neural external comparison point:
each cascade graph's node arrivals are treated as a 4-mark (platform) point process,
fit with an exponential-kernel self- and cross-exciting intensity, and forecast via
Ogata thinning simulation. Provides predictions for all three tasks (Reach@24h,
next-hop platform, final cascade depth) under the identical depth-stratified 5-fold
CV protocol used for the graph-based models in train_eval.py.

Intensity model (marks k=1..K, K=4 platforms):
    lambda_k(t) = mu_k + beta * sum_j A[k,j] * sum_{t_i < t, mark(t_i)=j} exp(-beta*(t - t_i))

Fit via maximum likelihood (softplus-reparameterized mu, A for positivity, L-BFGS-B
with analytic gradient, beta selected by grid search). Forecast via Ogata's thinning
algorithm for forward simulation past the observed history.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

PLATFORMS = ["weibo", "zhihu", "bilibili", "douyin"]
PLATFORM_IDX = {p: i for i, p in enumerate(PLATFORMS)}
K = len(PLATFORMS)

BETA_GRID = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0)


def softplus(x):
    return np.logaddexp(0.0, x)


def softplus_grad(x):
    return expit(x)


def build_marked_sequence(G):
    """Time-ordered (hour, platform_idx) sequence from all node arrivals in a cascade graph."""
    nodes_sorted = sorted(G.nodes(data=True), key=lambda x: x[1]["hours_since_t0"])
    hours = np.array([attrs["hours_since_t0"] for _, attrs in nodes_sorted])
    marks = np.array([PLATFORM_IDX[attrs["platform"]] for _, attrs in nodes_sorted])
    return hours, marks


def neg_log_likelihood(params, sequences, beta):
    """params: flat array [raw_mu (K), raw_A (K*K)]. sequences: list of (hours, marks)
    per event, each right-censored at that event's own last observed hour.
    Returns (negative pooled log-likelihood, gradient)."""
    raw_mu = params[:K]
    raw_A = params[K:].reshape(K, K)
    mu = softplus(raw_mu)
    A = softplus(raw_A)

    total_ll = 0.0
    grad_mu = np.zeros(K)
    grad_A = np.zeros((K, K))

    for hours, marks in sequences:
        n = len(hours)
        if n == 0:
            continue
        T_e = hours[-1]
        R = np.zeros(K)
        prev_t = 0.0
        for idx in range(n):
            t = hours[idx]; m = marks[idx]
            dt = t - prev_t
            decay = np.exp(-beta * dt)
            R = R * decay
            lam_m = mu[m] + beta * np.dot(A[m], R)
            lam_m = max(lam_m, 1e-12)
            total_ll += np.log(lam_m)
            grad_mu[m] += softplus_grad(raw_mu[m]) / lam_m
            grad_A[m] += softplus_grad(raw_A[m]) * beta * R / lam_m
            R[m] += 1.0
            prev_t = t

        sums_by_mark = np.zeros(K)
        for idx in range(n):
            t = hours[idx]; m = marks[idx]
            sums_by_mark[m] += (1.0 - np.exp(-beta * (T_e - t)))
        for k in range(K):
            comp_k = mu[k] * T_e + np.dot(A[k], sums_by_mark)
            total_ll -= comp_k
            grad_mu[k] -= softplus_grad(raw_mu[k]) * T_e
            grad_A[k] -= softplus_grad(raw_A[k]) * sums_by_mark

    grad = np.concatenate([grad_mu, grad_A.flatten()])
    return -total_ll, -grad


def homogeneous_poisson_nll(sequences):
    """Null model: constant per-mark rate, no excitation -- for validating the fit improves on it."""
    total_ll = 0.0
    for hours, marks in sequences:
        n = len(hours)
        if n == 0:
            continue
        T_e = hours[-1]
        counts = np.bincount(marks, minlength=K)
        rates = counts / T_e if T_e > 0 else np.zeros(K)
        for m in marks:
            if rates[m] > 0:
                total_ll += np.log(rates[m])
        total_ll -= rates.sum() * T_e
    return -total_ll


def fit_hawkes(sequences, beta_grid=BETA_GRID):
    """Fit pooled MLE across a list of (hours, marks) event sequences. Returns
    {beta, mu, A, nll} for the best-fitting beta in the grid."""
    best = None
    for beta in beta_grid:
        params0 = np.zeros(K + K * K)
        res = minimize(neg_log_likelihood, params0, args=(sequences, beta), jac=True,
                        method="L-BFGS-B", options={"maxiter": 200})
        if best is None or res.fun < best["nll"]:
            best = {"beta": beta, "nll": res.fun, "params": res.x}
    raw_mu = best["params"][:K]
    raw_A = best["params"][K:].reshape(K, K)
    return {"beta": best["beta"], "mu": softplus(raw_mu), "A": softplus(raw_A), "nll": best["nll"]}


def simulate_hawkes_forward(mu, A, beta, hist_hours, hist_marks, t_start, t_horizon, rng, max_events=2000):
    """Ogata thinning simulation of a marked Hawkes continuation past t_start, up to
    t_horizon. hist_hours/hist_marks initialize the decayed running sums. Returns a
    list of (t, mark) for simulated events only."""
    R = np.zeros(K)
    for h, m in zip(hist_hours, hist_marks):
        if h <= t_start:
            R[m] += np.exp(-beta * (t_start - h))
    t = t_start
    sim_events = []
    n_iter = 0
    while t < t_horizon and n_iter < max_events:
        n_iter += 1
        lam_k = np.clip(mu + beta * (A @ R), 0.0, None)
        lam_bar = lam_k.sum()
        if lam_bar <= 1e-10:
            break
        u = rng.exponential(1.0 / lam_bar)
        t_candidate = t + u
        if t_candidate > t_horizon:
            break
        dt = t_candidate - t
        decay = np.exp(-beta * dt)
        R_candidate = R * decay
        lam_k_candidate = np.clip(mu + beta * (A @ R_candidate), 0.0, None)
        lam_sum_candidate = lam_k_candidate.sum()
        if rng.random() <= lam_sum_candidate / lam_bar:
            probs = lam_k_candidate / lam_sum_candidate
            mark = rng.choice(K, p=probs)
            sim_events.append((t_candidate, mark))
            R = R_candidate
            R[mark] += 1.0
            t = t_candidate
        else:
            R = R_candidate
            t = t_candidate
    return sim_events


def predict_reach24h(mu, A, beta, hours, marks, observation_hour=12.0,
                     target_hour=24.0, n_sims=200, rng=None):
    """Forecast P(reaching >=3 platforms by ``target_hour`` from an earlier prefix."""
    if rng is None:
        rng = np.random.default_rng(0)
    if len(marks) == 0:
        return 0.0
    observed_mask = hours <= observation_hour
    observed_hours = hours[observed_mask]
    observed_marks = marks[observed_mask]
    if len(observed_marks) == 0:
        return 0.0
    observed_platforms = set(observed_marks.tolist())
    reach_count = 0
    for _ in range(n_sims):
        sim = simulate_hawkes_forward(
            mu, A, beta, observed_hours, observed_marks,
            t_start=observation_hour, t_horizon=target_hour, rng=rng)
        plats = observed_platforms | {m for _, m in sim}
        if len(plats) >= 3:
            reach_count += 1
    return reach_count / n_sims


def predict_final_depth(mu, A, beta, hours, marks, observation_hour=24.0,
                        n_sims=200, horizon=504.0, rng=None):
    """Forecast final depth by ``horizon`` from history observed through a cutoff."""
    if rng is None:
        rng = np.random.default_rng(0)
    observed_mask = hours <= observation_hour
    observed_hours = hours[observed_mask]
    observed_marks = marks[observed_mask]
    if len(observed_marks) == 0:
        return 1, [1] * n_sims
    observed_platforms = set(observed_marks.tolist())
    depths = []
    for _ in range(n_sims):
        sim = simulate_hawkes_forward(
            mu, A, beta, observed_hours, observed_marks,
            t_start=observation_hour, t_horizon=horizon, rng=rng)
        plats = observed_platforms | {m for _, m in sim}
        depths.append(len(plats))
    return int(np.round(np.median(depths))), depths


def predict_next_hop_unrestricted(mu, A, beta, observed_hours, observed_marks, query_hour):
    """Argmax over ALL K platforms by fitted intensity at query_hour -- matches the
    graph models' unrestricted 4-way next-hop classifier exactly (no candidate-set
    filtering to not-yet-seen platforms; that variant is a strictly easier task and
    is NOT a fair comparison point -- see predict_next_hop_restricted for reference)."""
    R = np.zeros(K)
    for h, m in zip(observed_hours, observed_marks):
        if h <= query_hour:
            R[m] += np.exp(-beta * (query_hour - h))
    lam_k = mu + beta * (A @ R)
    return int(np.argmax(lam_k))


def predict_next_hop_restricted(mu, A, beta, observed_hours, observed_marks, query_hour):
    """Diagnostic-only variant: restrict the argmax to not-yet-seen platforms. Inflates
    accuracy relative to the graph models' unrestricted setup (up to 38/227 transitions
    have only 1 remaining candidate, a forced correct guess) -- kept only as a diagnostic,
    NOT used for the headline comparison table."""
    seen = set(observed_marks[observed_hours <= query_hour])
    not_seen = [k for k in range(K) if k not in seen]
    if not not_seen:
        return None
    R = np.zeros(K)
    for h, m in zip(observed_hours, observed_marks):
        if h <= query_hour:
            R[m] += np.exp(-beta * (query_hour - h))
    lam_k = mu + beta * (A @ R)
    candidate_lams = {k: lam_k[k] for k in not_seen}
    return max(candidate_lams, key=candidate_lams.get)
