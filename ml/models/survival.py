"""Model 6 (Optional): Penalized Cox Proportional Hazards survival model & Harrell's C-index."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def concordance_index(event: np.ndarray, time: np.ndarray, risk_score: np.ndarray) -> float:
    """Compute Harrell's C-index for right-censored survival data (higher risk = shorter time)."""
    event = np.asarray(event, dtype=bool)
    time = np.asarray(time, dtype=float)
    risk = np.asarray(risk_score, dtype=float)

    concordant = 0.0
    permissible = 0.0
    n = len(time)
    for i in range(n):
        if not event[i]:
            continue
        for j in range(n):
            if i == j or time[j] <= time[i]:
                continue
            permissible += 1.0
            if risk[i] > risk[j]:
                concordant += 1.0
            elif risk[i] == risk[j]:
                concordant += 0.5
    return float(concordant / permissible) if permissible > 0 else float("nan")


class CoxPHSurvival:
    """L2-penalized Cox PH model with Breslow baseline survival curve for t=183d risk estimation."""

    def __init__(self, l2: float = 1.0):
        self.l2 = float(l2)
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scaler = StandardScaler()
        self.coef_: np.ndarray | None = None
        self.baseline_times_: np.ndarray | None = None
        self.baseline_cumhaz_: np.ndarray | None = None

    def fit(self, X: np.ndarray, event: np.ndarray, time: np.ndarray) -> "CoxPHSurvival":
        X_imp = self.scaler.fit_transform(self.imputer.fit_transform(np.asarray(X, dtype=float)))
        event = np.asarray(event, dtype=bool)
        time = np.asarray(time, dtype=float)

        order = np.argsort(time)
        X_s = X_imp[order]
        e_s = event[order]
        t_s = time[order]

        def neg_log_pl(beta: np.ndarray) -> float:
            eta = np.clip(X_s @ beta, -20.0, 20.0)
            exp_eta = np.exp(eta)
            # Risk set sum from back to front (ascending time order)
            risk_sum = np.cumsum(exp_eta[::-1])[::-1]
            ll = np.sum(eta[e_s] - np.log(np.maximum(risk_sum[e_s], 1e-12)))
            return float(-ll / max(e_s.sum(), 1) + 0.5 * self.l2 * np.sum(beta**2))

        res = minimize(neg_log_pl, np.zeros(X_s.shape[1]), method="BFGS")
        self.coef_ = res.x

        # Breslow cumulative baseline hazard
        exp_eta = np.exp(np.clip(X_s @ self.coef_, -20.0, 20.0))
        risk_sum = np.cumsum(exp_eta[::-1])[::-1]
        event_times = np.unique(t_s[e_s])
        cumhaz = []
        running = 0.0
        for ut in event_times:
            d = float(((t_s == ut) & e_s).sum())
            idx = int(np.searchsorted(t_s, ut, side="left"))
            running += d / max(float(risk_sum[idx]), 1e-12)
            cumhaz.append(running)
        self.baseline_times_ = event_times
        self.baseline_cumhaz_ = np.asarray(cumhaz, dtype=float)
        return self

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        X_imp = self.scaler.transform(self.imputer.transform(np.asarray(X, dtype=float)))
        return X_imp @ self.coef_

    def predict_event_prob_at(self, X: np.ndarray, horizon_days: float = 183.0) -> np.ndarray:
        assert self.baseline_times_ is not None and self.baseline_cumhaz_ is not None
        if len(self.baseline_times_) == 0:
            return np.full(len(X), 0.5)
        idx = int(np.searchsorted(self.baseline_times_, horizon_days, side="right")) - 1
        h0 = float(self.baseline_cumhaz_[idx]) if idx >= 0 else 0.0
        surv = np.exp(-h0 * np.exp(np.clip(self.predict_risk(X), -20.0, 20.0)))
        return np.clip(1.0 - surv, 0.0, 1.0)
