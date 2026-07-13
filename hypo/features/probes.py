"""Linear probe fitting for the readout battery (standardized logistic / ridge).

Thin wrappers around scikit-learn so the training-artifact stage stays readable. Each
probe is a StandardScaler + linear model Pipeline (scaler fit on the training embeddings,
reused when scoring BRCA2 variants). Classifiers expose a continuous decision score
(the readout); regressors expose the predicted value.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_classifier(X, y, C=1.0, max_iter=2000, seed=0):
    """Standardized logistic-regression classifier. Returns the fitted Pipeline."""
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=C, max_iter=max_iter, random_state=seed))
    clf.fit(np.asarray(X, dtype=np.float64), np.asarray(y).astype(int))
    return clf


def fit_regressor(X, y, alpha=1.0):
    """Standardized ridge regressor. Returns the fitted Pipeline."""
    reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    reg.fit(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64))
    return reg


def classifier_score(clf, X):
    """Signed decision function (logit) -- the 1-D readout for a classifier."""
    return clf.decision_function(np.asarray(X, dtype=np.float64))


def regressor_predict(reg, X):
    return reg.predict(np.asarray(X, dtype=np.float64))


def zscore_by_group(values, groups):
    """Per-group z-score (e.g. per dms_id) so DMS scores from different assays are on a
    comparable scale before pooling into one multi-gene regressor. NaN-safe per group."""
    values = np.asarray(values, dtype=np.float64)
    out = np.full_like(values, np.nan)
    groups = np.asarray(groups)
    for g in np.unique(groups):
        m = groups == g
        v = values[m]
        mu, sd = np.nanmean(v), np.nanstd(v)
        out[m] = (v - mu) / sd if sd > 0 else 0.0
    return out
