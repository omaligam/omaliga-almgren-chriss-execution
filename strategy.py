"""Optimal execution (Almgren and Chriss, "Optimal Execution of Portfolio Transactions", 2000).

Sell X shares over T days in N slices. Price is a random walk with volatility sigma, permanent impact is linear
(gamma), temporary impact is linear (eta). The optimal schedule minimises expected cost + lambda * variance:
    x_j = sinh(kappa (T - t_j)) / sinh(kappa T) * X,     cosh(kappa tau) = 1 + (kappa_tilde tau)^2 / 2
    kappa_tilde^2 = lambda sigma^2 / eta_tilde,          eta_tilde = eta - gamma tau / 2
This is an execution tool, not an alpha: instead of a return backtest it prints the efficient frontier and
simulates the shortfall of the optimal and the straight-line (TWAP) schedules.
"""
import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from _lib import bt, data

SLUG = "almgren-chriss-execution"


def schedule(X, T, N, lam, sigma, eta_t):
    """Holdings x_0..x_N after each slice for risk aversion lam (lam = 0 gives the straight line)."""
    tau = T / N
    t = np.arange(N + 1) * tau
    if lam <= 0:
        return X * (1 - t / T), 0.0
    kt2 = lam * sigma ** 2 / eta_t
    kappa = np.arccosh(1 + 0.5 * kt2 * tau ** 2) / tau
    return X * np.sinh(kappa * (T - t)) / np.sinh(kappa * T), kappa


def cost_and_var(x, T, N, sigma, gamma, eps, eta_t):
    tau = T / N
    n = -np.diff(x)
    E = 0.5 * gamma * x[0] ** 2 + eps * np.abs(n).sum() + eta_t / tau * (n ** 2).sum()
    V = sigma ** 2 * tau * (x[1:] ** 2).sum()
    return E, V


def simulate(x, T, N, S0, sigma, gamma, eps, eta, paths, seed=7):
    tau = T / N
    n = -np.diff(x)
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal((paths // 2, N))
    xi = np.vstack([xi, -xi])                                    # antithetic pairs: the mean matches the formula
    S_prev = np.full(paths, S0)
    proceeds = np.zeros(paths)
    for k in range(N):
        exec_px = S_prev - (eps + eta / tau * n[k])               # temporary impact on this slice
        proceeds += n[k] * exec_px
        S_prev = S_prev + sigma * np.sqrt(tau) * xi[:, k] - gamma * n[k]   # permanent impact + noise
    shortfall = x[0] * S0 - proceeds
    return shortfall.mean(), shortfall.std()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default=(date.today() - timedelta(days=400)).isoformat(), help="start of the price history used for sigma and volume")
    p.add_argument("--universe", default="SPY", help="ticker to sell (first one is used)")
    p.add_argument("--shares", type=float, default=0.0, help="shares to sell (default: 20%% of average daily volume)")
    p.add_argument("--days", type=float, default=5.0, help="liquidation horizon T in days")
    p.add_argument("--steps", type=int, default=20, help="number of slices N")
    p.add_argument("--risk", type=float, default=1.0, help="risk aversion as a multiple of the auto lambda (kappa*T about 2)")
    p.add_argument("--temp-impact-bps", type=float, default=10.0, help="ASSUMPTION: temporary price concession when trading one average day of volume per day")
    p.add_argument("--perm-impact-bps", type=float, default=5.0, help="ASSUMPTION: permanent price move from trading one average day of volume")
    p.add_argument("--half-spread-bps", type=float, default=0.5, help="ASSUMPTION: fixed cost per share, epsilon")
    p.add_argument("--paths", type=int, default=4000, help="Monte Carlo paths")
    p.add_argument("--cost-bps", type=float, default=0.0, help="unused here (impact is modelled explicitly)")
    args = p.parse_args()
    tk = args.universe.split(",")[0].strip().upper()
    d = data.prices([tk], args.start, ohlcv=True)
    close, vol = d["close"][tk].dropna(), d["volume"][tk].dropna()
    S0 = float(close.iloc[-1])
    adv = float(vol.iloc[-20:].mean())
    sig_d = float(close.pct_change().iloc[-60:].std()) * S0           # dollars per sqrt(day)
    X = args.shares if args.shares > 0 else round(0.2 * adv, -2)
    T, N = args.days, args.steps
    tau = T / N
    eps = args.half_spread_bps * 1e-4 * S0
    eta = args.temp_impact_bps * 1e-4 * S0 / adv
    gamma = args.perm_impact_bps * 1e-4 * S0 / adv
    eta_t = eta - 0.5 * gamma * tau
    if eta_t <= 0:
        raise SystemExit("eta_tilde <= 0: increase --temp-impact-bps or use fewer, longer slices")
    lam0 = (2.0 / T) ** 2 * eta_t / sig_d ** 2
    print(f"{tk}: price {S0:.2f}, avg daily volume {adv:,.0f}, daily sigma {sig_d / S0:.2%} of price ({sig_d:.3f} $/sqrt(day))")
    print(f"sell X = {X:,.0f} shares ({X / adv:.0%} of one day's volume) over T = {T:g} days in N = {N} slices of {tau:g} day")
    print(f"assumed impact: eta = {eta:.3e}, gamma = {gamma:.3e}, epsilon = {eps:.4f} $/share  (eta_tilde = {eta_t:.3e})\n")
    print(f"{'risk x lambda0':>15s}{'kappa*T':>9s}{'E[cost] $':>13s}{'bps':>8s}{'std $':>13s}{'half-life d':>13s}")
    notional = X * S0
    for mult in (0, 0.25, 1, 4, 16):
        x, kap = schedule(X, T, N, mult * lam0, sig_d, eta_t)
        E, V = cost_and_var(x, T, N, sig_d, gamma, eps, eta_t)
        hl = f"{np.log(2) / kap:13.2f}" if kap > 0 else "          inf"
        print(f"{mult:15g}{kap * T:9.2f}{E:13,.0f}{E / notional * 1e4:8.1f}{np.sqrt(V):13,.0f}{hl}")
    x, kap = schedule(X, T, N, args.risk * lam0, sig_d, eta_t)
    xt, _ = schedule(X, T, N, 0.0, sig_d, eta_t)
    print(f"\nchosen risk aversion = {args.risk:g} x lambda0 (lambda0 = {lam0:.3e})")
    rows = []
    for name, sch in (("optimal", x), ("TWAP", xt)):
        E, V = cost_and_var(sch, T, N, sig_d, gamma, eps, eta_t)
        m, s = simulate(sch, T, N, S0, sig_d, gamma, eps, eta, args.paths)
        print(f"{name:8s} formula: E[cost] {E:12,.0f}  std {np.sqrt(V):12,.0f}   simulated: mean {m:12,.0f}  std {s:12,.0f}")
    n = -np.diff(x)
    sched = pd.DataFrame({"day": np.arange(1, N + 1) * tau, "shares_to_sell": n, "shares_left": x[1:],
                          "twap_shares": -np.diff(xt)})
    print("\ntrade list (first 8 slices)")
    print(sched.head(8).round({"day": 2, "shares_to_sell": 0, "shares_left": 0, "twap_shares": 0}).to_string(index=False))
    bt.save_positions(SLUG, sched.set_index("day"))


if __name__ == "__main__":
    main()
