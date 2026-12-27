"""Write the scikit-learn results for MLPClassifier and MLPRegressor.

Run from the package root:  python3 data-raw/sklearn_reference_mlp.py

Written with scikit-learn 1.10.0 and NumPy 2.5.3. Inputs are R's own iris and
mtcars, exported to data-raw/reference-data, scaled to unit (population)
variance. Values land in tests/testthat/fixtures/sklearn_mlp.csv, every name
starting with "mlp_": for a case, *_coef<l> and *_int<l> are the fitted
weights of layer l, *_curve the loss curve, *_n_iter, *_t and *_loss the
scalars, and *_start_coef<l> / *_start_int<l> the starting weights of the
cases that do not draw their own.
"""
import csv
import warnings

import numpy as np
from sklearn.base import is_classifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import LabelBinarizer
from sklearn.utils import check_random_state

warnings.simplefilter("ignore")  # convergence warnings are expected

DATA = "data-raw/reference-data/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
species = np.repeat(["setosa", "versicolor", "virginica"], 50)
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
mpg, cars = mtcars[:, 0], mtcars[:, 1:]
flowers = (iris - iris.mean(0)) / iris.std(0)
scaled = (cars - cars.mean(0)) / cars.std(0)
two = slice(50, 150)
out = {}


def record(name, m):
    for l, (c, i) in enumerate(zip(m.coefs_, m.intercepts_), 1):
        out[f"{name}_coef{l}"] = c
        out[f"{name}_int{l}"] = i
    out[f"{name}_n_iter"] = m.n_iter_
    out[f"{name}_loss"] = m.loss_
    out[f"{name}_t"] = m.t_
    if getattr(m, "loss_curve_", None) is not None:
        out[f"{name}_curve"] = m.loss_curve_
    if getattr(m, "validation_scores_", None) is not None:
        out[f"{name}_val"] = m.validation_scores_
        out[f"{name}_best_val"] = m.best_validation_score_


def start(name, m, X, y, seed):
    """Set up m as fit's first pass would, then replace its weights by
    uniform(-0.5, 0.5) draws; these are written for R to start from."""
    m._random_state = check_random_state(m.random_state)
    if is_classifier(m):
        m._label_binarizer = LabelBinarizer().fit(y)
        m.classes_ = m._label_binarizer.classes_
        Y = m._label_binarizer.transform(y)
    else:
        Y = y.reshape(-1, 1)
    units = [X.shape[1], *np.atleast_1d(m.hidden_layer_sizes), Y.shape[1]]
    m._initialize(Y, units, np.float64)
    rs = np.random.RandomState(seed)
    m.coefs_ = [rs.uniform(-0.5, 0.5, c.shape) for c in m.coefs_]
    m.intercepts_ = [rs.uniform(-0.5, 0.5, i.shape) for i in m.intercepts_]
    m._best_coefs = [c.copy() for c in m.coefs_]
    m._best_intercepts = [i.copy() for i in m.intercepts_]
    for l, (c, i) in enumerate(zip(m.coefs_, m.intercepts_), 1):
        out[f"{name}_start_coef{l}"] = c.copy()
        out[f"{name}_start_int{l}"] = i.copy()
    return m


# Initial weights drawn from RandomState(seed), as fit's first pass does
for name, m, X, y in [
        ("mlp_init_reg", MLPRegressor(hidden_layer_sizes=(5, 3),
                                      random_state=7), scaled, mpg),
        ("mlp_init_logistic", MLPClassifier(hidden_layer_sizes=4,
                                            activation="logistic",
                                            random_state=11), flowers,
         species)]:
    m._random_state = check_random_state(m.random_state)
    if is_classifier(m):
        m._label_binarizer = LabelBinarizer().fit(y)
        Y = m._label_binarizer.transform(y)
    else:
        Y = y.reshape(-1, 1)
    units = [X.shape[1], *np.atleast_1d(m.hidden_layer_sizes), Y.shape[1]]
    m._initialize(Y, units, np.float64)
    for l, (c, i) in enumerate(zip(m.coefs_, m.intercepts_), 1):
        out[f"{name}_coef{l}"] = c
        out[f"{name}_int{l}"] = i

# From given starting weights, without shuffling
m = MLPClassifier(hidden_layer_sizes=6, max_iter=25, batch_size=32,
                  shuffle=False, random_state=0)
start("mlp_given_adam", m, flowers, species, 1)
record("mlp_given_adam", m.set_params(warm_start=True).fit(flowers, species))

sgd = dict(hidden_layer_sizes=(5, 3), solver="sgd", learning_rate_init=0.01,
           batch_size=8, shuffle=False, max_iter=150, tol=1e-3,
           n_iter_no_change=3, random_state=0)
for name, extra in [("constant", {}),
                    ("momentum", dict(nesterovs_momentum=False,
                                      momentum=0.5)),
                    ("invscaling", dict(learning_rate="invscaling",
                                        learning_rate_init=0.05,
                                        power_t=0.3)),
                    ("adaptive", dict(learning_rate="adaptive"))]:
    m = MLPRegressor(**{**sgd, **extra})
    start(f"mlp_given_{name}", m, scaled, mpg / 10, 2)
    record(f"mlp_given_{name}",
           m.set_params(warm_start=True).fit(scaled, mpg / 10))

m = MLPClassifier(hidden_layer_sizes=4, solver="lbfgs", max_iter=60,
                  random_state=0)
start("mlp_given_lbfgs", m, flowers[two], species[two], 3)
record("mlp_given_lbfgs",
       m.set_params(warm_start=True).fit(flowers[two], species[two]))

# partial_fit epochs from given weights; each call shuffles with a fresh
# RandomState(5)
m = MLPClassifier(hidden_layer_sizes=5, batch_size=40, random_state=5)
start("mlp_partial_adam", m, flowers, species, 4)
for _ in range(3):
    m.partial_fit(flowers, species)
record("mlp_partial_adam", m)
m = MLPRegressor(hidden_layer_sizes=4, solver="sgd", learning_rate="invscaling",
                 learning_rate_init=0.02, batch_size=10, random_state=6)
start("mlp_partial_sgd", m, scaled, mpg / 10, 5)
for _ in range(4):
    m.partial_fit(scaled, mpg / 10)
record("mlp_partial_sgd", m)

# Seeded fits: initial weights, early-stopping split and shuffles all drawn
record("mlp_seed_adam", MLPClassifier(hidden_layer_sizes=6, max_iter=30,
                                      random_state=0).fit(flowers, species))
record("mlp_seed_sgd", MLPRegressor(
    hidden_layer_sizes=(5, 3), solver="sgd", learning_rate="adaptive",
    learning_rate_init=0.01, batch_size=8, max_iter=150, tol=1e-3,
    n_iter_no_change=3, random_state=2).fit(scaled, mpg / 10))
record("mlp_seed_lbfgs", MLPClassifier(hidden_layer_sizes=6, solver="lbfgs",
                                       random_state=0).fit(flowers, species))
record("mlp_seed_maxfun", MLPRegressor(hidden_layer_sizes=(8, 4),
                                       solver="lbfgs", random_state=3,
                                       max_fun=30).fit(scaled, mpg))
record("mlp_seed_poisson", MLPRegressor(
    loss="poisson", hidden_layer_sizes=4, learning_rate_init=0.01,
    max_iter=80, random_state=1).fit(scaled[:, :-1], cars[:, -1]))
record("mlp_es_binary", MLPClassifier(
    hidden_layer_sizes=5, learning_rate_init=0.05, early_stopping=True,
    random_state=4).fit(flowers[two], species[two]))
record("mlp_es_multi", MLPClassifier(
    hidden_layer_sizes=5, learning_rate_init=0.05, early_stopping=True,
    validation_fraction=0.2, n_iter_no_change=5, random_state=8)
    .fit(flowers, species))
record("mlp_es_reg", MLPRegressor(
    hidden_layer_sizes=4, solver="sgd", learning_rate_init=0.01,
    early_stopping=True, validation_fraction=0.25, batch_size=4,
    random_state=9).fit(scaled, mpg / 10))

# warm_start: a second fit continues the weights, loss curve and t_
m = MLPRegressor(hidden_layer_sizes=4, learning_rate_init=0.05, max_iter=10,
                 random_state=3, warm_start=True)
m.fit(scaled, mpg / 10)
record("mlp_warm", m.fit(scaled, mpg / 10))
# ... and after early stopping the next warm fit moves the kept best weights
m = MLPClassifier(hidden_layer_sizes=5, learning_rate_init=0.05,
                  early_stopping=True, random_state=4, warm_start=True,
                  n_iter_no_change=2)
m.fit(flowers[two], species[two])
record("mlp_warm_es", m.set_params(max_iter=4).fit(flowers[two],
                                                   species[two]))

with open("tests/testthat/fixtures/sklearn_mlp.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow([name, i + 1, j + 1, repr(float(v))])
