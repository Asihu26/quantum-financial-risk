import numpy as np
from scipy.stats import norm

def historical_var_cvar(daily_returns, investment=100000, horizon=1, confidence=.95):
    r = np.asarray(daily_returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < max(30, horizon+5):
        raise ValueError("At least 30 valid daily returns are recommended for historical VaR/CVaR.")
    compounded = np.array([np.expm1(np.sum(r[i:i+horizon])) for i in range(len(r)-horizon+1)])
    losses = -compounded
    var = float(np.quantile(losses, confidence))
    tail = losses[losses >= var]
    cvar = float(np.mean(tail)) if len(tail) else var
    return {"VaR": max(0.0, investment*var), "CVaR": max(0.0, investment*cvar),
            "horizon": horizon, "confidence": confidence, "observations": len(losses)}

def parametric_var_cvar(daily_returns, investment=100000, horizon=1, confidence=.95):
    r = np.asarray(daily_returns, dtype=float)
    r = r[np.isfinite(r)]
    mu = float(np.mean(r))
    sigma = float(np.std(r, ddof=1))
    hmu, hsigma = mu*horizon, sigma*np.sqrt(horizon)
    z = norm.ppf(confidence)
    var_fraction = z*hsigma-hmu
    cvar_fraction = hsigma*norm.pdf(z)/(1-confidence)-hmu
    return {"VaR": max(0.0,investment*var_fraction), "CVaR": max(0.0,investment*cvar_fraction),
            "horizon":horizon,"confidence":confidence,"observations":len(r)}
