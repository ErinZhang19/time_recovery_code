import numpy as np
from scipy.optimize import curve_fit

def sample_truncated_exponential(t_min, t_max, lam, size=1):
    u = np.random.uniform(0, 1, size)
    delta = t_max - t_min
    truncation_factor = 1 - np.exp(-delta / lam)
    
    samples = t_min - lam * np.log(1 - u * truncation_factor)
    return samples

def make_ckpt_name(model, task, params: dict, *, seed=None, ext=".pt"):
    import datetime, re
    ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    kv = "_".join(f"{k}{params[k]}" for k in sorted(params))  # stable order
    parts = [model, task, kv] + ([f"seed{seed}"] if seed is not None else []) + [ts]
    name = "_".join(str(p) for p in parts if p)
    return re.sub(r"[^A-Za-z0-9_.-]", "-", name) + ext

def logistic_fn(s, beta0, beta1):
    return 1 / (1 + np.exp(-(beta0 + beta1 * s)))

def logistic_fit(s, p):
    eps = 1e-6
    p_clip = np.clip(p, eps, 1 - eps)
    z = np.log(p_clip / (1 - p_clip))   # logit
    b1, b0 = np.polyfit(s, z, 1)        # slope, intercept
    p0 = [b0, b1]  # use as initial guess for nonlinear fi

    params, cov = curve_fit(logistic_fn, s, p, p0=p0)
    return params