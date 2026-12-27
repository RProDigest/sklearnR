"""Write the scikit-learn results for the SGD models and LinearSVR.

Run from the package root:  python data-raw/sklearn_reference_sgd.py

Inputs are R's own iris and mtcars, exported to data-raw/reference-data, moved
and rescaled by decimal constants and powers of two so that R and NumPy hold
the very same numbers. Values land in tests/testthat/fixtures/sklearn_sgd.csv.
"""
import csv
import warnings

import numpy as np
import sklearn
from sklearn import linear_model, svm
from sklearn.exceptions import ConvergenceWarning

warnings.simplefilter("ignore", ConvergenceWarning)

DATA = "data-raw/reference-data/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
species = np.repeat(["setosa", "versicolor", "virginica"], 50)
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
mpg, cars = mtcars[:, 0], mtcars[:, 1:]

# the same constants appear in tests/testthat/test-sgd.R
flowers = (iris - np.array([5.8, 3.05, 3.75, 1.2])) * np.array([1, 2, 0.5, 1])
cars_s = ((cars - np.array([6, 230, 146, 3.6, 3.2, 17.8, 0.4, 0.4, 3.7, 2.8]))
          * np.array([0.5, 1 / 128, 1 / 64, 2, 1, 0.5, 2, 2, 1, 0.5]))
two = slice(50, 130)          # 50 versicolor, 30 virginica
out = {}


def keep(name, m, proba=None, one_class=False):
    out["sgd_" + name + "_coef"] = np.array(m.coef_)
    if one_class:
        out["sgd_" + name + "_offset"] = np.array(m.offset_)
    else:
        out["sgd_" + name + "_intercept"] = np.array(m.intercept_)
    out["sgd_" + name + "_iter"] = [m.n_iter_, m.t_]
    if proba is not None:
        out["sgd_" + name + "_proba"] = m.predict_proba(proba)


C = linear_model.SGDClassifier
classifiers = {
    "hinge": C(shuffle=False),
    "log_l1": C(loss="log_loss", penalty="l1", alpha=0.001, shuffle=False),
    "mhuber_enet": C(loss="modified_huber", penalty="elasticnet",
                     l1_ratio=0.5, learning_rate="constant", eta0=0.05,
                     shuffle=False),
    "sqhinge_avg": C(loss="squared_hinge", learning_rate="invscaling",
                     eta0=0.1, average=True, shuffle=False),
    "perceptron": C(loss="perceptron", penalty=None, learning_rate="constant",
                    eta0=1, shuffle=False),
    "pa1": C(penalty=None, learning_rate="pa1", eta0=1, shuffle=False),
    "pa2": C(learning_rate="pa2", eta0=0.5, shuffle=False),
    "weights": C(class_weight={"setosa": 2, "virginica": 0.5}, shuffle=False),
    "notol": C(loss="log_loss", tol=None, max_iter=15, shuffle=False),
    "avg20": C(loss="log_loss", average=20, alpha=0.01, shuffle=False),
    "shuffled": C(random_state=42),
    "shuffled_log": C(loss="log_loss", random_state=7, average=True),
    "early": C(early_stopping=True, random_state=0, shuffle=False),
    "early_log": C(loss="log_loss", early_stopping=True, random_state=3,
                   n_iter_no_change=3, validation_fraction=0.2),
}
for name, m in classifiers.items():
    m.fit(flowers, species)
    proba = flowers[::10] if m.loss in ("log_loss", "modified_huber") else None
    keep(name, m, proba)
out["sgd_hinge_decision"] = classifiers["hinge"].decision_function(flowers[::10])

binary = {
    "bin_balanced": C(learning_rate="adaptive", eta0=0.1,
                      class_weight="balanced", shuffle=False),
    "bin_log": C(loss="log_loss", alpha=0.01, shuffle=False),
    "bin_mhuber": C(loss="modified_huber", average=5, shuffle=False),
    "bin_huber": C(loss="huber", epsilon=0.5, learning_rate="constant",
                   eta0=0.01, shuffle=False),
    "bin_eps": C(loss="epsilon_insensitive", shuffle=False),
    "bin_sqeps": C(loss="squared_epsilon_insensitive", epsilon=0.2,
                   learning_rate="invscaling", eta0=0.05, shuffle=False),
    "bin_sqerr": C(loss="squared_error", learning_rate="constant", eta0=0.001,
                   shuffle=False),
    "bin_early": C(loss="log_loss", early_stopping=True, random_state=5,
                   shuffle=False),
    "bin_shuffled": C(loss="hinge", penalty="l1", random_state=11),
}
for name, m in binary.items():
    m.fit(flowers[two], species[two])
    proba = (flowers[two][::8] if m.loss in ("log_loss", "modified_huber")
             else None)
    keep(name, m, proba)

# partial_fit in three chunks, with and without averaging
rows = [np.arange(0, 150, 3), np.arange(1, 150, 3), np.arange(2, 150, 3)]
for name, kw in {"partial": dict(),
                 "partial_avg": dict(average=True, loss="log_loss"),
                 "partial_bin_avg": dict(average=True)}.items():
    m = C(shuffle=False, **kw)
    for k, r in enumerate(rows):
        X, y = flowers[r], species[r]
        if name == "partial_bin_avg":
            keep_rows = y != "setosa"
            X, y = X[keep_rows], y[keep_rows]
        m.partial_fit(X, y, classes=np.unique(y))
        keep(f"{name}{k + 1}", m)
# partial_fit after fit, shuffled
m = C(random_state=1).fit(flowers, species)
m.partial_fit(flowers[:60], species[:60])
keep("fit_then_partial", m)
# warm start
m = C(loss="log_loss", max_iter=3, warm_start=True, shuffle=False,
      average=True)
m.fit(flowers, species)
m.fit(flowers, species)
keep("warm", m)

R = linear_model.SGDRegressor
regressors = {
    "reg": R(shuffle=False),
    "reg_huber_l1": R(loss="huber", penalty="l1", alpha=0.01,
                      learning_rate="constant", eta0=0.005, shuffle=False),
    "reg_eps_avg": R(loss="epsilon_insensitive", epsilon=0.5, average=10,
                     shuffle=False),
    "reg_sqeps_enet": R(loss="squared_epsilon_insensitive",
                        penalty="elasticnet", l1_ratio=0.7,
                        learning_rate="adaptive", eta0=0.02, shuffle=False),
    "reg_optimal": R(learning_rate="optimal", alpha=0.1, max_iter=200,
                     shuffle=False),
    "reg_pa1": R(loss="epsilon_insensitive", penalty=None,
                 learning_rate="pa1", eta0=1, shuffle=False),
    "reg_pa2": R(loss="epsilon_insensitive", learning_rate="pa2", eta0=0.1,
                 shuffle=False),
    "reg_noint": R(fit_intercept=False, tol=None, max_iter=50, shuffle=False),
    "reg_early": R(early_stopping=True, random_state=1, shuffle=False),
    "reg_shuffled": R(random_state=3, average=True),
}
for name, m in regressors.items():
    keep(name, m.fit(cars_s, mpg))
m = R(shuffle=False)
for k, r in enumerate([np.arange(0, 16), np.arange(16, 32)]):
    m.partial_fit(cars_s[r], mpg[r])
    keep(f"reg_partial{k + 1}", m)
m = R(shuffle=False, average=True, max_iter=4, warm_start=True)
m.fit(cars_s, mpg)
m.fit(cars_s, mpg)
keep("reg_warm", m)

O = linear_model.SGDOneClassSVM
oneclass = {
    "oc": O(shuffle=False),
    "oc_avg": O(nu=0.2, learning_rate="constant", eta0=0.01, average=True,
                shuffle=False),
    "oc_inv": O(nu=0.1, learning_rate="invscaling", eta0=0.05, shuffle=False),
    "oc_shuffled": O(nu=0.3, random_state=0),
}
for name, m in oneclass.items():
    keep(name, m.fit(flowers), one_class=True)
out["sgd_oc_decision"] = oneclass["oc"].decision_function(flowers[::10])
m = O(shuffle=False, nu=0.2)
for k, r in enumerate(rows[:2]):
    keep(f"oc_partial{k + 1}", m.partial_fit(flowers[r]), one_class=True)

# Quality over seeds, to compare with fits seeded from R's generator
out["sgd_seed_accuracy"] = np.mean([
    C(random_state=s).fit(flowers, species).score(flowers, species)
    for s in range(20)])
out["sgd_seed_early_accuracy"] = np.mean([
    C(early_stopping=True, random_state=s).fit(flowers, species).score(
        flowers, species) for s in range(20)])
out["sgd_seed_r2"] = np.mean([
    R(random_state=s).fit(cars_s, mpg).score(cars_s, mpg) for s in range(20)])

# LinearSVR to a tight tolerance: its optimum is unique
tight = dict(tol=1e-12, max_iter=1000000)
svrs = {
    "svr": svm.LinearSVR(dual=True, **tight),
    "svr_eps": svm.LinearSVR(epsilon=0.5, C=0.5, dual=True, **tight),
    # liblinear's primal solver stops well short of 1e-12, so the dual is used
    "svr_sq": svm.LinearSVR(loss="squared_epsilon_insensitive", epsilon=0.3,
                            C=2, dual=True, **tight),
    "svr_sq_dual": svm.LinearSVR(loss="squared_epsilon_insensitive",
                                 dual=True, **tight),
    "svr_noint": svm.LinearSVR(fit_intercept=False, dual=True, **tight),
    "svr_scaling": svm.LinearSVR(intercept_scaling=3, C=0.2, dual=True,
                                 **tight),
}
for name, m in svrs.items():
    m.fit(cars_s, mpg)
    out["sgd_" + name + "_coef"] = np.array(m.coef_)
    out["sgd_" + name + "_intercept"] = m.intercept_

with open("tests/testthat/fixtures/sklearn_sgd.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow([name, i + 1, j + 1, repr(float(v))])
print(f"scikit-learn {sklearn.__version__}, NumPy {np.__version__}")
