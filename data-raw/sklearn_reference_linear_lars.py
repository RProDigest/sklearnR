"""Write the scikit-learn results for the LARS family and the robust linear
models (ARD, quantile, RANSAC, Theil-Sen).

Run from the package root:  python data-raw/sklearn_reference_linear_lars.py

Inputs are R's own iris and mtcars, exported to data-raw/reference-data.
Values land in tests/testthat/fixtures/sklearn_linear_lars.csv. Indices that
scikit-learn reports (active_) are written as scikit-learn gives them, from 0.
"""
import csv

import numpy as np
import sklearn
from sklearn import linear_model as lm

DATA = "data-raw/reference-data/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
mpg, cars = mtcars[:, 0], mtcars[:, 1:]
wt_hp = cars[:, [4, 2]]
wt = cars[:, [4]]
out = {}


def put(prefix, model, attrs):
    for a in attrs:
        out[prefix + "_" + a.rstrip("_")] = getattr(model, a)


# Lars and LassoLars
path_attrs = ["coef_", "intercept_", "alphas_", "active_", "coef_path_",
              "n_iter_"]
put("linear_lars_lars", lm.Lars().fit(cars, mpg), path_attrs)
put("linear_lars_lars3", lm.Lars(n_nonzero_coefs=3).fit(cars, mpg),
    path_attrs)
m = lm.Lars(fit_path=False).fit(cars, mpg)
put("linear_lars_nopath", m, ["coef_", "intercept_", "alphas_", "n_iter_"])
m = lm.Lars(n_nonzero_coefs=2).fit(wt_hp, cars[:, [5, 0]])
put("linear_lars_multi", m, ["coef_", "intercept_"])
for k in range(2):
    out["linear_lars_multi_path%d" % k] = m.coef_path_[k]
    out["linear_lars_multi_alphas%d" % k] = m.alphas_[k]
put("linear_lars_wide", lm.Lars().fit(cars[:8], mpg[:8]), path_attrs)
put("linear_lars_lasso", lm.LassoLars(alpha=0.01).fit(cars, mpg), path_attrs)
put("linear_lars_lasso_pos",
    lm.LassoLars(alpha=0.05, positive=True).fit(cars, mpg), path_attrs)
put("linear_lars_lasso_noint",
    lm.LassoLars(alpha=0.001, fit_intercept=False).fit(iris[:, 1:], iris[:, 0]),
    path_attrs)
put("linear_lars_lasso_wide",
    lm.LassoLars(alpha=0.001).fit(cars[:8], mpg[:8]), path_attrs)

# lars_path on centred data
Xc, yc = cars - cars.mean(0), mpg - mpg.mean()
for name, kw in {"lar": dict(method="lar"),
                 "lasso": dict(method="lasso"),
                 "lasso_min": dict(method="lasso", alpha_min=0.2),
                 "lasso_pos": dict(method="lasso", positive=True),
                 "lar_short": dict(method="lar", max_iter=4)}.items():
    alphas, active, coefs, n_iter = lm.lars_path(
        Xc, yc, return_n_iter=True, **kw)
    out["linear_lars_path_" + name + "_alphas"] = alphas
    out["linear_lars_path_" + name + "_active"] = active
    out["linear_lars_path_" + name + "_coefs"] = coefs
    out["linear_lars_path_" + name + "_n_iter"] = n_iter
alpha, active, coef = lm.lars_path(Xc, yc, method="lasso", alpha_min=0.2,
                                   return_path=False)
out["linear_lars_path_last_alpha"] = alpha
out["linear_lars_path_last_coef"] = coef

# Cross-validated and information-criterion versions
cv_attrs = ["alpha_", "cv_alphas_", "mse_path_", "coef_", "intercept_"]
put("linear_lars_larscv", lm.LarsCV().fit(cars, mpg), cv_attrs)
put("linear_lars_lassocv", lm.LassoLarsCV().fit(cars, mpg), cv_attrs)
put("linear_lars_lassocv3", lm.LassoLarsCV(cv=3).fit(iris[:, 1:], iris[:, 0]),
    cv_attrs)
put("linear_lars_lassocv_pos", lm.LassoLarsCV(positive=True).fit(cars, mpg),
    cv_attrs)
ic_attrs = ["alpha_", "alphas_", "criterion_", "coef_", "intercept_",
            "noise_variance_"]
put("linear_lars_aic", lm.LassoLarsIC("aic").fit(cars, mpg), ic_attrs)
put("linear_lars_bic", lm.LassoLarsIC("bic").fit(cars, mpg), ic_attrs)
put("linear_lars_bic_pos", lm.LassoLarsIC("bic", positive=True).fit(cars, mpg),
    ic_attrs)
put("linear_lars_aic_noise",
    lm.LassoLarsIC("aic", noise_variance=4).fit(iris[:, 1:], iris[:, 0]),
    ic_attrs)

# ARDRegression
ard_attrs = ["coef_", "intercept_", "alpha_", "lambda_", "sigma_", "n_iter_"]
m = lm.ARDRegression().fit(cars, mpg)
put("linear_lars_ard", m, ard_attrs)
out["linear_lars_ard_std"] = m.predict(cars[:5], return_std=True)[1]
m = lm.ARDRegression(compute_score=True, threshold_lambda=100).fit(cars, mpg)
put("linear_lars_ard_score", m, ard_attrs + ["scores_"])
out["linear_lars_ard_score_std"] = m.predict(cars[:5], return_std=True)[1]
put("linear_lars_ard_wide", lm.ARDRegression().fit(cars[:8], mpg[:8]),
    ard_attrs)
put("linear_lars_ard_iris",
    lm.ARDRegression(fit_intercept=False).fit(iris[:, 1:], iris[:, 0]),
    ard_attrs)

# QuantileRegressor (exact linear programmes with unique optima)
for name, X, y, kw in [
        ("q50", wt_hp, mpg, dict(quantile=0.5, alpha=0)),
        ("q90", wt_hp, mpg, dict(quantile=0.9, alpha=0)),
        ("q25_pen", cars, mpg, dict(quantile=0.25, alpha=0.05)),
        ("q70_noint", wt_hp, mpg, dict(quantile=0.7, alpha=0,
                                       fit_intercept=False)),
        ("iris", iris[:, 1:], iris[:, 0], dict(quantile=0.3, alpha=0)),
        ("iris_pen", iris[:, 1:], iris[:, 0], dict(quantile=0.6, alpha=0.01))]:
    m = lm.QuantileRegressor(**kw).fit(X, y)
    put("linear_lars_quantile_" + name, m, ["coef_", "intercept_"])
    out["linear_lars_quantile_" + name + "_loss"] = (
        np.mean(np.maximum(kw["quantile"] * (y - m.predict(X)),
                           (kw["quantile"] - 1) * (y - m.predict(X))))
        + kw["alpha"] * np.abs(m.coef_).sum())

# RANSAC on a line with gross outliers, where the consensus is unambiguous
x = np.linspace(0, 10, 50)
y = 2 * x + 1 + 0.1 * np.sin(np.arange(50))
y[::7] += 20
m = lm.RANSACRegressor(random_state=0).fit(x[:, None], y)
out["linear_lars_ransac_mask"] = m.inlier_mask_
out["linear_lars_ransac_coef"] = m.estimator_.coef_
out["linear_lars_ransac_intercept"] = m.estimator_.intercept_
m = lm.RANSACRegressor(random_state=0, loss="squared_error",
                       residual_threshold=1).fit(x[:, None], y)
out["linear_lars_ransac_sq_mask"] = m.inlier_mask_

# Theil-Sen with every subset, which is deterministic
ts_attrs = ["coef_", "intercept_", "breakdown_", "n_iter_",
            "n_subpopulation_"]
put("linear_lars_theilsen_wt", lm.TheilSenRegressor().fit(wt, mpg), ts_attrs)
put("linear_lars_theilsen_wthp", lm.TheilSenRegressor().fit(wt_hp, mpg),
    ts_attrs)
put("linear_lars_theilsen_noint",
    lm.TheilSenRegressor(fit_intercept=False).fit(wt_hp, mpg), ts_attrs)
put("linear_lars_theilsen_sub3",
    lm.TheilSenRegressor(n_subsamples=3).fit(wt, mpg), ts_attrs)
put("linear_lars_theilsen_one",
    lm.TheilSenRegressor(fit_intercept=False).fit(wt, mpg), ts_attrs)
m = lm.TheilSenRegressor(random_state=0).fit(iris[:, 1:3], iris[:, 0])
out["linear_lars_theilsen_random_breakdown"] = m.breakdown_
out["linear_lars_theilsen_random_score"] = m.score(iris[:, 1:3], iris[:, 0])

with open("tests/testthat/fixtures/sklearn_linear_lars.csv", "w",
          newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow([name, i + 1, j + 1, repr(float(v))])
