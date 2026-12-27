"""Write the scikit-learn results for the cross-validated and multi-task
linear models (sklearnR group linear_cv).

Run from the package root:  python3 data-raw/sklearn_reference_linear_cv.py

Inputs are R's own iris and mtcars, exported to data-raw/reference-data.
Values land in tests/testthat/fixtures/sklearn_linear_cv.csv. Iterative
solvers are run to a tight tolerance so that the optimum, not the stopping
point, is compared. Arrays of three dimensions are written with their leading
dimensions merged into rows (C order).
"""
import csv
import warnings

import numpy as np
import sklearn
from sklearn import linear_model as lm
from sklearn.model_selection import KFold

DATA = "data-raw/reference-data/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
species = np.repeat(["setosa", "versicolor", "virginica"], 50)
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
mpg, cars = mtcars[:, 0], mtcars[:, 1:]
scaled = (cars - cars.mean(0)) / cars.std(0)
two = slice(50, 150)
# Multi-task data: three responses from the rest of mtcars
tasks = mtcars[:, [0, 6, 4]]                      # mpg, qsec, drat
task_X = mtcars[:, [1, 2, 3, 5, 7, 8, 9, 10]]     # cyl disp hp wt vs am gear carb
tight = dict(tol=1e-12, max_iter=100000)
out = {}


def keep(prefix, m, *names):
    for name in names:
        value = getattr(m, name)
        value = np.asarray(value, dtype=float)
        if value.ndim > 2:
            value = value.reshape(-1, value.shape[-1])
        out["linear_cv_" + prefix + "_" + name.rstrip("_")] = value


# LassoCV and ElasticNetCV
m = lm.LassoCV(**tight).fit(cars, mpg)
keep("lasso", m, "alpha_", "alphas_", "mse_path_", "coef_", "intercept_")
m = lm.LassoCV(alphas=[0.05, 2, 0.5, 0.01, 1], cv=3, **tight).fit(scaled, mpg)
keep("lasso_given", m, "alpha_", "alphas_", "mse_path_", "coef_",
     "intercept_")
m = lm.LassoCV(alphas=30, eps=1e-2, fit_intercept=False, cv=4,
               **tight).fit(scaled, mpg - mpg.mean())
keep("lasso_origin", m, "alpha_", "alphas_", "mse_path_", "coef_")
m = lm.ElasticNetCV(**tight).fit(cars, mpg)
keep("enet", m, "alpha_", "l1_ratio_", "alphas_", "mse_path_", "coef_",
     "intercept_")
m = lm.ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=40, **tight).fit(cars,
                                                                      mpg)
keep("enet_ratios", m, "alpha_", "l1_ratio_", "alphas_", "mse_path_",
     "coef_", "intercept_")
m = lm.ElasticNetCV(l1_ratio=[0.2, 1], alphas=[0.1, 1, 3], cv=4,
                    **tight).fit(scaled, mpg)
keep("enet_given", m, "alpha_", "l1_ratio_", "alphas_", "mse_path_", "coef_")

# At the default tolerance the stopping point is compared too
m = lm.LassoCV().fit(cars, mpg)
keep("lasso_default", m, "alpha_", "coef_", "intercept_", "n_iter_",
     "dual_gap_")

# Multi-task models
for name, model in {"mtlasso_default": lm.MultiTaskLasso(),
                    "mtenet_default": lm.MultiTaskElasticNet()}.items():
    keep(name, model.fit(task_X, tasks), "coef_", "intercept_", "n_iter_",
         "dual_gap_")
m = lm.MultiTaskLasso(alpha=0.5, **tight).fit(task_X, tasks)
keep("mtlasso", m, "coef_", "intercept_")
out["linear_cv_mtlasso_predict"] = m.predict(task_X[:5])
out["linear_cv_mtlasso_score"] = m.score(task_X, tasks)
m = lm.MultiTaskElasticNet(alpha=0.5, l1_ratio=0.3, **tight).fit(task_X,
                                                                 tasks)
keep("mtenet", m, "coef_", "intercept_")
m = lm.MultiTaskLasso(alpha=0.2, fit_intercept=False, **tight).fit(
    (task_X - task_X.mean(0)) / task_X.std(0), tasks - tasks.mean(0))
keep("mtlasso_origin", m, "coef_")
m = lm.MultiTaskLassoCV(**tight).fit(task_X, tasks)
keep("mtlassocv", m, "alpha_", "alphas_", "mse_path_", "coef_", "intercept_")
m = lm.MultiTaskElasticNetCV(l1_ratio=[0.2, 0.8], alphas=30, cv=4,
                             **tight).fit(task_X, tasks)
keep("mtenetcv", m, "alpha_", "l1_ratio_", "alphas_", "mse_path_", "coef_",
     "intercept_")

# RidgeClassifierCV
grid = [0.01, 0.1, 1, 10, 100]
m = lm.RidgeClassifierCV(alphas=grid).fit(iris, species)
keep("ridgeclf", m, "alpha_", "best_score_", "coef_", "intercept_")
out["linear_cv_ridgeclf_decision"] = m.decision_function(iris[::10])
m = lm.RidgeClassifierCV(alphas=grid).fit(iris[two], species[two])
keep("ridgeclf_binary", m, "alpha_", "best_score_", "coef_", "intercept_")
m = lm.RidgeClassifierCV(alphas=[0.001, 1, 30, 300], cv=5).fit(iris, species)
keep("ridgeclf_cv", m, "alpha_", "best_score_", "coef_", "intercept_")

# LogisticRegressionCV, solved by Newton's method to a tight gradient
# tolerance (scikit-learn 1.10 sets the penalty by alphas, alpha = 1 / C)
logit = dict(solver="newton-cholesky", tol=1e-11, max_iter=1000)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    m = lm.LogisticRegressionCV(scoring="accuracy", **logit).fit(
        iris[two], species[two])
    keep("logit", m, "alpha_", "C_", "alphas_", "Cs_", "scores_", "coef_",
         "intercept_")
    out["linear_cv_logit_paths"] = m.coefs_paths_[:, 0, :, 0, :].reshape(
        -1, 5)
    out["linear_cv_logit_proba"] = m.predict_proba(iris[two][::7])
    m = lm.LogisticRegressionCV(alphas=6, scoring="accuracy", **logit).fit(
        iris, species)
    keep("logit_multi", m, "alpha_", "alphas_", "scores_", "coef_")
    out["linear_cv_logit_multi_proba"] = m.predict_proba(iris[::7])
    m = lm.LogisticRegressionCV(alphas=[3, 0.3, 30], scoring="neg_log_loss",
                                cv=4, **logit).fit(iris, species)
    keep("logit_logloss", m, "alpha_", "scores_", "coef_")
    out["linear_cv_logit_logloss_proba"] = m.predict_proba(iris[::7])
    m = lm.LogisticRegressionCV(scoring="accuracy", refit=False,
                                **logit).fit(iris[two], species[two])
    keep("logit_norefit", m, "alpha_", "scores_", "coef_", "intercept_")
    m = lm.LogisticRegressionCV(Cs=5, scoring="accuracy", **logit).fit(
        iris[two], species[two])
    keep("logit_cs", m, "C_", "Cs_", "alphas_", "scores_", "coef_")

# OrthogonalMatchingPursuitCV
m = lm.OrthogonalMatchingPursuitCV().fit(cars, mpg)
keep("omp", m, "n_nonzero_coefs_", "coef_", "intercept_")
m = lm.OrthogonalMatchingPursuitCV(max_iter=8, cv=KFold(4)).fit(scaled, mpg)
keep("omp_long", m, "n_nonzero_coefs_", "coef_", "intercept_")

with open("tests/testthat/fixtures/sklearn_linear_cv.csv", "w",
          newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow([name, i + 1, j + 1, repr(float(v))])
print(f"scikit-learn {sklearn.__version__}, NumPy {np.__version__}:",
      len(out), "results")
