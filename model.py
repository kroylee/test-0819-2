# model.py
import numpy as np
import re

def _parse_list(s: str):

    if s is None:
        raise ValueError("Input is empty")
    s = s.strip()
    if s == "":
        raise ValueError("Input is empty")

    s = s.replace("[", " ").replace("]", " ").replace("(", " ").replace(")", " ")
    parts = re.split(r'[\s,;]+', s.strip())
    vals = []
    for p in parts:
        if p == '':
            continue
        vals.append(float(p))
    return np.array(vals, dtype=float)

def fit_ols_from_strings(x_str: str, y_str: str):

    x = _parse_list(x_str)
    y = _parse_list(y_str)
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have same length")
    n = x.shape[0]
    X = np.vstack([np.ones(n), x]).T
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    intercept, slope = float(beta[0]), float(beta[1])
    yhat = X.dot(beta)
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    mse = ss_res / n
    return intercept, slope, r2, mse
