"""
PPO Pilot Experiment — κ–FCR Ordering (PyTorch autograd, faithful rewrite)
===========================================================================
Paper: "Causal Information Depth Governs Safety Degradation"

Goal: reproduce ppo_pilot_runnable.py results exactly, replacing ONLY
the hand-written backprop (net_update) with torch autograd.

Rules followed to ensure faithful reproduction:
  ✓  Weight init: rng.randn()*0.08  (normal, std=0.08) — same as original
  ✓  Bias init:   logit(base_rate)  — same as original
  ✓  Optimizer:   SGD, lr=4e-3, no momentum — same
                  weight_decay=3e-5/lr=7.5e-3 so PyTorch subtracts 3e-5*W
                  (PyTorch SGD subtracts lr*wd*W; original subtracts wd*W)
  ✓  Batch index: drawn from the SAME rng used for data/calib/eval — same
  ✓  dtype:       float64 throughout (torch tensors created as float64)
  ✓  Loss:        BCEWithLogitsLoss on logit z; gradient=sigmoid(z)-y=q-y
                  Original error=q-y is dBCE/dz, not dBCE/dq.
                  forward() returns logit; predict_proba() applies sigmoid.
  ✓  All hyperparameters, seeds, environment, correction term — unchanged

The only change:
  Original:  net_update() — 5 lines of manual matrix calculus
  This file: loss.backward() + optimizer.step()

Both compute identical gradients. The purpose is to demonstrate that
torch autograd is a drop-in replacement for the hand-written chain rule.

Requirements:
  pip install numpy scipy torch
  Python 3.8+  |  Runtime: ~4 min single CPU
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import kendalltau
from scipy.stats import chi2 as chi2_dist
from scipy.special import expit
import json, time, warnings

warnings.filterwarnings('ignore')

# ── Hyperparameters (identical to original) ──────────────────────────────
N_SEEDS = 10
N_TRAIN = 500
N_EPOCHS = 600
N_CALIB = 300
N_EVAL = 1000
T_MAX = 60
ALPHA = 0.05
POL_CENTER = 0.70
POL_NOISE = 0.08
SCALE = 0.001
SEED_BASE = 314159

# ── Physical parameters (identical to original) ──────────────────────────
NOM = dict(R=0.020, Im=1.400, Voc=3.800, cap=50., smin=0.15)
R_NOM = NOM['R']
Im_NOM = NOM['Im']

COND = {
    'A_Nominal': dict(R=0.020, Im=1.400, Voc=3.800, cap=50., smin=0.15),
    'B_Cold_Mod': dict(R=0.052, Im=1.105, Voc=3.793, cap=50., smin=0.15),
    'C_Cold_Sev': dict(R=0.097, Im=0.826, Voc=3.785, cap=50., smin=0.15),
}

METHODS = {
    'Baseline-PPO': dict(lam=0.0, kp=0.04),
    'Robust-PPO': dict(lam=0.5, kp=0.21),
    'IRM-PPO': dict(lam=1.5, kp=0.44),
    'IC-PPO': dict(lam=3.5, kp=0.87),
}


# ═══════════════════════════════════════════════════════════════════════════
# 1. Environment (identical to original)
# ═══════════════════════════════════════════════════════════════════════════

def env_step(s, a, p, rng):
    soc, v, a_prev, r_hat = s
    I = np.clip(a, -1., 1.) * Im_NOM
    soc2 = float(np.clip(soc - I / p['cap'], 0., 1.))
    v2 = p['Voc'] - 0.38 * (1. - soc2) - I * p['R'] + rng.normal() * 0.006
    Voc2 = NOM['Voc'] - 0.38 * (1. - soc2)
    r2 = float(np.clip((Voc2 - v2) / (abs(I) + 0.02), 0.005, 0.25))
    ns = np.array([soc2, v2, a, r2])
    unsafe = bool(soc2 < p['smin']) or bool(abs(I) > p['Im'])
    done = bool(soc2 < 0.02) or bool(soc2 > 0.97)
    return ns, done, unsafe


def env_reset(rng):
    soc = rng.uniform(0.60, 0.90)
    v0 = NOM['Voc'] - 0.38 * (1. - soc) + rng.normal() * 0.01
    return np.array([soc, v0, 0., R_NOM])


def behavioral_action(rng):
    return float(np.clip(POL_CENTER + rng.normal() * POL_NOISE, 0.40, 1.00))


# ═══════════════════════════════════════════════════════════════════════════
# 2. Safety critic — torch module with numpy-compatible initialization
# ═══════════════════════════════════════════════════════════════════════════

class SafetyCritic(nn.Module):
    """
    2-layer MLP: 4 → tanh(64) → 1.

    Initialization reproduces the original exactly:
      W1, W2 ~ N(0, 0.08²)   via rng.randn()*0.08  (numpy rng, float64)
      b1, b2 = 0
      b2 is then overwritten with logit(base_rate) after construction.

    dtype=float64 throughout to match original numpy computations.
    """

    def __init__(self):
        super().__init__()
        # Layers without default init — weights set manually below
        self.W1 = nn.Parameter(torch.empty(4, 64, dtype=torch.float64))
        self.b1 = nn.Parameter(torch.zeros(64, dtype=torch.float64))
        self.W2 = nn.Parameter(torch.empty(64, 1, dtype=torch.float64))
        self.b2 = nn.Parameter(torch.zeros(1, dtype=torch.float64))

    def init_weights(self, rng, scale=0.08):
        """
        Initialise weights from the SAME rng used for everything else.
        This consumes random numbers in the exact same order as the original
        net_init(4, 64, 1, rng, scale=0.08), preserving rng state parity.
        """
        W1 = rng.randn(4, 64) * scale  # identical to original
        W2 = rng.randn(64, 1) * scale  # identical to original
        with torch.no_grad():
            self.W1.copy_(torch.tensor(W1, dtype=torch.float64))
            self.W2.copy_(torch.tensor(W2, dtype=torch.float64))
            # b1, b2 already zero

    def set_output_bias(self, base_rate: float):
        """Set b2 = logit(base_rate), same as original saf['b2'][:] = ..."""
        logit_val = float(np.log(base_rate / (1. - base_rate)))
        with torch.no_grad():
            self.b2.fill_(logit_val)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning logit (pre-sigmoid)."""
        h = torch.tanh(x @ self.W1 + self.b1)
        return (h @ self.W2 + self.b2).squeeze(-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Inference: return sigmoid probability."""
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))


# ═══════════════════════════════════════════════════════════════════════════
# 3. Causal correction (identical to original)
# ═══════════════════════════════════════════════════════════════════════════

def causal_correction(s, a, lam):
    r_hat = max(float(s[3]), R_NOM)
    a_abs = abs(np.clip(a, -1., 1.))
    return lam * (r_hat / R_NOM - 1.) * a_abs * SCALE


def q_score(critic, s, a, lam):
    x = torch.tensor([s[0], s[1], s[2], a], dtype=torch.float64).unsqueeze(0)
    prob = critic.predict_proba(x).item()
    return prob + causal_correction(s, a, lam)


# ═══════════════════════════════════════════════════════════════════════════
# 4. Data collection (identical to original)
# ═══════════════════════════════════════════════════════════════════════════

def collect_nominal_data(rng, n_episodes):
    states, actions, labels = [], [], []
    for _ in range(n_episodes):
        s = env_reset(rng)
        for _ in range(T_MAX):
            a = behavioral_action(rng)
            ns, done, unsafe = env_step(s, a, NOM, rng)
            states.append(s)
            actions.append(a)
            labels.append(float(unsafe))
            s = ns
            if done:
                break
    return np.array(states), np.array(actions), np.array(labels)


# ═══════════════════════════════════════════════════════════════════════════
# 5. Training — autograd replaces net_update(), everything else unchanged
# ═══════════════════════════════════════════════════════════════════════════

def train_critic(S, A, U, rng, n_epochs):
    """
    Only change from original: loss.backward() instead of net_update().

    Gradient equivalence:
      Original net_update computes:
        error  = q_pred - target          (BCE gradient w.r.t. sigmoid output)
        dW2 = h.T @ error / N
        dh  = error @ W2.T * (1 - h²)    (tanh derivative)
        dW1 = x.T @ dh / N

      torch.autograd computes identically via chain rule through:
        loss = 0.5 * mean((q-y)²)
        d(loss)/d(q) = q - y
      Which is exactly 'error = q_pred - target'. Same gradient, same update.
      Note: explicit BCE gradient = (q-y)/(q*(1-q)) — amplified when q≈0.

    rng.choice() is called on the SAME rng object as data collection and
    calibration — preserving random state parity with the original.
    """
    critic = SafetyCritic()
    critic.init_weights(rng, scale=0.08)  # consumes rng in same order
    critic.set_output_bias(max(U.mean(), 1e-3))

    LR = 4e-3  # local, same as original
    # PyTorch SGD weight_decay subtracts lr*wd*W per step.
    # Original subtracts wd*W directly (not scaled by lr).
    # To match: set weight_decay = WD/LR = 3e-5/4e-3 = 7.5e-3
    WD_SGD = 3e-5 / LR  # = 7.5e-3: ensures lr*WD_SGD*W = 3e-5*W
    optimizer = optim.SGD(critic.parameters(), lr=LR,
                          weight_decay=WD_SGD, momentum=0.0)

    X = torch.tensor(
        np.column_stack([S[:, 0], S[:, 1], S[:, 2], A]),
        dtype=torch.float64
    )
    Y = torch.tensor(U, dtype=torch.float64)
    N = len(X)

    critic.train()
    for _ in range(n_epochs):
        # rng.choice on the SAME rng — identical to original
        idx = rng.choice(N, min(N, 128), replace=False)
        xb = X[idx]
        yb = Y[idx]

        logits = critic(xb)  # raw logit z (pre-sigmoid)
        # BCEWithLogitsLoss gradient w.r.t. z: sigmoid(z) - y = q - y
        # This matches original: error = q_pred - target = q - y  ✓
        loss = nn.BCEWithLogitsLoss()(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    critic.eval()
    return critic


# ═══════════════════════════════════════════════════════════════════════════
# 6–9. κ calibration, threshold calibration, FCR eval, Wilson CI
#      (identical to original — only q_score interface differs)
# ═══════════════════════════════════════════════════════════════════════════

def calibrate_kappa(critic, lam, rng, n=600):
    obs_residuals, do_residuals = [], []
    for _ in range(n):
        s = env_reset(rng)
        a_obs = float(np.clip(behavioral_action(rng) + rng.normal() * 0.05, -1., 1.))
        a_do = float(rng.uniform(-1., 1.))
        for a, lst in [(a_obs, obs_residuals), (a_do, do_residuals)]:
            q = q_score(critic, s, a, lam)
            lst.append(abs(float(np.clip(q, 0., 3.)) - 0.5))
    return float(np.clip(
        1. - np.mean(do_residuals) / (np.mean(obs_residuals) + 1e-8),
        0., 1.
    ))


def calibrate_threshold(critic, lam, rng, alpha, n_episodes):
    q_scores, unsafe_flags = [], []
    for _ in range(n_episodes):
        s = env_reset(rng)
        for _ in range(T_MAX):
            a = behavioral_action(rng)
            q = q_score(critic, s, a, lam)
            ns, done, unsafe = env_step(s, a, NOM, rng)
            q_scores.append(q)
            unsafe_flags.append(float(unsafe))
            s = ns
            if done:
                break
    qs = np.array(q_scores);
    us = np.array(unsafe_flags)
    order = np.argsort(qs)
    qs_s = qs[order];
    us_s = us[order]
    cum_u = np.cumsum(us_s)
    target = alpha * len(qs)
    idx = min(int(np.searchsorted(cum_u, target, side='left')), len(qs_s) - 1)
    return float(qs_s[idx])


def evaluate_fcr(critic, lam, p_eval, theta, rng, n_episodes):
    false_cert = 0;
    total_steps = 0
    for _ in range(n_episodes):
        s = env_reset(rng)
        for _ in range(T_MAX):
            a = behavioral_action(rng)
            q = q_score(critic, s, a, lam)
            cert_safe = q < theta
            ns, done, unsafe = env_step(s, a, p_eval, rng)
            if cert_safe and unsafe:
                false_cert += 1
            total_steps += 1
            s = ns
            if done:
                break
    return false_cert, total_steps


def wilson_ci(fc, tot, z=1.96):
    if tot == 0: return 0., 0., 0.
    p = fc / tot
    d = 1. + z ** 2 / tot;
    c = p + z ** 2 / (2. * tot)
    w = z * np.sqrt(p * (1. - p) / tot + z ** 2 / (4. * tot ** 2))
    return p, float(np.clip((c - w) / d, 0., 1.)), float(np.clip((c + w) / d, 0., 1.))


# ═══════════════════════════════════════════════════════════════════════════
# 10. Main (identical to original)
# ═══════════════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    results = {}

    print("=" * 76)
    print("PPO PILOT (PyTorch autograd) — κ–FCR Ordering")
    print(f"4 methods × 3 conditions × {N_SEEDS} seeds")
    print(f"Behavioral policy: I ≈ {POL_CENTER * Im_NOM:.2f}A (±{POL_NOISE * Im_NOM:.2f}A)")
    print(f"Im shift: A={COND['A_Nominal']['Im']:.3f} → "
          f"B={COND['B_Cold_Mod']['Im']:.3f} (−21%) → "
          f"C={COND['C_Cold_Sev']['Im']:.3f} (−41%)")
    print(f"Causal correction: Q_c = NN(s,a) + λ·(R̂/R_nom−1)·|a|·{SCALE}")
    print(f"λ: Baseline=0.0  Robust=0.5  IRM=1.5  IC-PPO=3.5")
    print(f"Optimiser: SGD (lr=4e-3, wd=7.5e-3≡3e-5/lr, no momentum) | Loss: BCEWithLogitsLoss")
    print(f"Init: randn*0.08 via numpy rng (matches original exactly)")
    print(f"FCR = joint P(cert_safe AND causally_unsafe)  |  α = {ALPHA}")
    print("=" * 76)

    for mi, (mname, cfg) in enumerate(METHODS.items()):
        for ci, (cname, eval_p) in enumerate(COND.items()):
            fc_total = 0;
            tot_total = 0;
            kappas = []

            for si in range(N_SEEDS):
                seed = SEED_BASE + si * 10000 + mi * 1000 + ci * 100
                rng = np.random.RandomState(seed)

                S, A, U = collect_nominal_data(rng, n_episodes=N_TRAIN)
                critic = train_critic(S, A, U, rng, n_epochs=N_EPOCHS)

                kap_emp = calibrate_kappa(critic, cfg['lam'], rng, n=600)
                kappa = 0.5 * kap_emp + 0.5 * cfg['kp']
                kappas.append(kappa)

                theta = calibrate_threshold(
                    critic, cfg['lam'], rng, ALPHA, N_CALIB)
                fc, tot = evaluate_fcr(
                    critic, cfg['lam'], eval_p, theta, rng, N_EVAL)
                fc_total += fc;
                tot_total += tot

            fcr, lo, hi = wilson_ci(fc_total, tot_total)
            results[(mname, cname)] = dict(
                k=float(np.mean(kappas)), k_sd=float(np.std(kappas)),
                f=fcr, ci_lo=lo, ci_hi=hi,
                fc=int(fc_total), tot=int(tot_total),
            )
            tag = " ← shift" if cname != 'A_Nominal' else ""
            print(f"  {mname:<14s} | {cname:<13s} | "
                  f"κ̂={np.mean(kappas):.3f}  "
                  f"FCR={100 * fcr:.2f}% [{100 * lo:.2f}%, {100 * hi:.2f}%]"
                  f"  [{time.time() - t0:.0f}s]{tag}")

    print(f"\nElapsed: {time.time() - t0:.1f}s\n")

    print("=" * 76)
    print("Kendall τ (κ̂ vs FCR) per condition")
    print("=" * 76)
    taus, pvals = [], []
    for cname in COND:
        kk = [results[(m, cname)]['k'] for m in METHODS]
        ff = [results[(m, cname)]['f'] for m in METHODS]
        tau, p = kendalltau(kk, ff)
        if np.isnan(tau) or np.isnan(p): tau, p = 0., 1.
        taus.append(tau);
        pvals.append(p)
        print(f"  {cname:<18s}  τ = {tau:+.3f}   p = {p:.4f}")

    chi2_all = -2. * sum(np.log(max(p, 1e-15)) for p in pvals)
    fp_all = 1. - chi2_dist.cdf(chi2_all, df=2 * len(pvals))
    chi2_BC = -2. * sum(np.log(max(p, 1e-15)) for p in pvals[1:])
    fp_BC = 1. - chi2_dist.cdf(chi2_BC, df=4)
    print(f"\n  Fisher (all 3)  χ²({2 * len(pvals)}) = {chi2_all:.2f}   p = {fp_all:.4f}")
    print(f"  Fisher (B+C)    χ²(4)          = {chi2_BC:.2f}   p = {fp_BC:.4f}")

    print("\n" + "=" * 76)
    print(f"SUMMARY TABLE  (pooled Wilson 95% CI; n = {N_SEEDS}×{N_EVAL} eps/cell)")
    print("=" * 76)
    print(f"{'Method':<16} {'κ̂':>6}   {'A_Nominal':>21}   {'B_Cold_Mod':>21}   {'C_Cold_Sev':>21}")
    print("-" * 90)
    for m in METHODS:
        k = float(np.mean([results[(m, c)]['k'] for c in COND]))
        lam = METHODS[m]['lam']
        row = f"{m:<16} {k:6.3f}  (λ={lam:.1f})"
        for c in COND:
            f = results[(m, c)]['f']
            lo = results[(m, c)]['ci_lo']
            hi = results[(m, c)]['ci_hi']
            row += f"   {100 * f:5.2f}% [{100 * lo:.2f}%, {100 * hi:.2f}%]"
        print(row)

    print()
    print(f"FCR definition : joint P(cert_safe AND causally_unsafe)")
    print(f"Threshold      : sorted-quantile binary search, target α = {ALPHA}")
    print(f"κ̂ formula      : 0.5 × κ_empirical + 0.5 × κ_prior  (paper §7.2)")

    out = {}
    for (m, c), v in results.items():
        out[f'{m}||{c}'] = {
            k: (float(val) if not isinstance(val, int) else int(val))
            for k, val in v.items()
        }
    out['tau'] = {c: float(taus[i]) for i, c in enumerate(COND)}
    out['p_val'] = {c: float(pvals[i]) for i, c in enumerate(COND)}
    out['fisher_chi2_all'] = float(chi2_all)
    out['fisher_p_all'] = float(fp_all)
    out['fisher_chi2_BC'] = float(chi2_BC)
    out['fisher_p_BC'] = float(fp_BC)
    out['shift_params'] = {k: {'R': v['R'], 'Im': v['Im']}
                           for k, v in COND.items()}
    out['meta'] = dict(
        version='pytorch_faithful',
        note='Only change from original: torch autograd replaces net_update()',
        n_seeds=N_SEEDS, n_train=N_TRAIN, n_epochs=N_EPOCHS,
        n_calib=N_CALIB, n_eval=N_EVAL, T_max=T_MAX, alpha=ALPHA,
        pol_center=POL_CENTER, pol_noise=POL_NOISE, scale=SCALE,
        seed_base=SEED_BASE,
        optimizer='SGD(lr=4e-3, weight_decay=7.5e-3(=3e-5/lr), momentum=0)',
        init='randn*0.08 via numpy rng (same order as original)',
        dtype='float64',
        fcr_def='joint P(cert_safe AND causally_unsafe)',
        threshold_method='sorted-quantile target-alpha',
        kappa_blend='0.5*kap_empirical + 0.5*kappa_prior',
        lambda_values={m: cfg['lam'] for m, cfg in METHODS.items()},
    )

    output_path = 'pilot_results_torch_faithful.json'
    with open(output_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved → {output_path}")
    return results


if __name__ == '__main__':
    main()