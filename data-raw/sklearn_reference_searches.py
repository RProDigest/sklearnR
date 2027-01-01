"""Write the scikit-learn results for RandomizedSearchCV and
HalvingGridSearchCV.

Run from the package root:  python data-raw/sklearn_reference_searches.py

Results land in tests/testthat/fixtures/sklearn_searches.csv. Row numbers
are written 1-based. Written with scikit-learn 1.10.0 and NumPy 2.5.3.
"""
import csv
import warnings

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.linear_model import Ridge
from sklearn.model_selection import _search_successive_halving as halving_code
from sklearn.model_selection import (HalvingGridSearchCV, KFold,
                                     ParameterSampler, RandomizedSearchCV,
                                     StratifiedKFold)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor

warnings.filterwarnings("ignore")
DATA = "data-raw/reference-data/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
species = np.repeat(["setosa", "versicolor", "virginica"], 50)
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
mpg, cars = mtcars[:, 0], mtcars[:, 1:]
out = {}


def table(samples, keys):
    return np.array([[s[k] for k in keys] for s in samples], dtype=float)


# Candidates: distributions, distributions with lists, and lists alone with
# each of the three ways to sample without replacement
for seed in [0, 7]:
    out[f"draw_dist_{seed}"] = table(ParameterSampler(
        {"b": loguniform(1e-3, 1e2), "a": randint(2, 40), "c": uniform(1, 4),
         "d": [1, 2, 5, 9]}, 25, random_state=seed), "abcd")
    out[f"draw_few_{seed}"] = table(ParameterSampler(
        {"a": range(40), "b": range(30)}, 9, random_state=seed), "ab")
    out[f"draw_some_{seed}"] = table(ParameterSampler(
        {"a": range(5), "b": range(6)}, 12, random_state=seed), "ab")
    out[f"draw_all_{seed}"] = table(ParameterSampler(
        {"a": range(5), "b": range(6)}, 30, random_state=seed), "ab")
both = [{"a": uniform(0, 1)}, {"a": randint(5, 9)}, {"a": [20, 30]}]
out["draw_spaces"] = table(ParameterSampler(both, 20, random_state=3), "a")

s = RandomizedSearchCV(Ridge(), {"alpha": loguniform(1e-3, 1e3)}, n_iter=12,
                       cv=KFold(4, shuffle=True, random_state=1),
                       random_state=5, return_train_score=True).fit(cars, mpg)
r = s.cv_results_
out["random_ridge"] = np.column_stack([
    r["param_alpha"].astype(float), r["mean_test_score"], r["std_test_score"],
    r["rank_test_score"], r["mean_train_score"]])
out["random_ridge_best"] = [s.best_index_ + 1, s.best_score_]


def stable_top_k(results, k, itr):
    """_top_k() with a stable sort. NumPy's default sort breaks ties in an
    order that depends on the processor."""
    rows = np.flatnonzero(np.asarray(results["iter"]) == itr)
    scores = np.asarray(results["mean_test_score"])[rows]
    order = np.roll(np.argsort(scores, kind="stable"),
                    np.count_nonzero(np.isnan(scores)))
    return np.asarray(results["params"])[rows][order[-k:]]


halving_code._top_k = stable_top_k


def halving(name, search, X, y, keys):
    search.fit(X, y)
    r = search.all_cv_results_
    out[name] = np.column_stack(
        [r["iter"], r["n_resources"]] +
        [r["param_" + k].astype(float) for k in keys] +
        [r["mean_test_score"], r["mean_train_score"]])
    out[name + "_info"] = [
        search.best_index_ + 1, search.best_score_, search.n_iterations_,
        search.n_required_iterations_, search.n_possible_iterations_,
        search.n_remaining_candidates_, search.min_resources_,
        search.max_resources_]
    out[name + "_last_rank"] = search.cv_results_["rank_test_score"]


smooth = [10.0 ** k for k in range(-9, 7)]
ks = {"var_smoothing": smooth}
halving("halving_rows", HalvingGridSearchCV(
    GaussianNB(), ks, random_state=0), iris, species,
    ["var_smoothing"])
halving("halving_small", HalvingGridSearchCV(
    GaussianNB(), {"var_smoothing": smooth[6:12]}, factor=2,
    min_resources="smallest", random_state=4,
    cv=StratifiedKFold(3, shuffle=True, random_state=2)), iris, species,
    ["var_smoothing"])
halving("halving_aggressive", HalvingGridSearchCV(
    GaussianNB(), ks, factor=2, max_resources=60,
    aggressive_elimination=True, random_state=1), iris, species,
    ["var_smoothing"])
halving("halving_ridge", HalvingGridSearchCV(
    Ridge(), {"alpha": [0.01, 0.1, 1, 10, 100, 1000]}, cv=KFold(4), factor=2,
    random_state=3), np.vstack([cars, cars * 1.01, cars * 0.98]),
    np.r_[mpg, mpg + 1, mpg - 1], ["alpha"])
halving("halving_parameter", HalvingGridSearchCV(
    KNeighborsRegressor(), {"weights": ["uniform", "distance"],
                            "p": [1, 2, 3]},
    resource="n_neighbors", max_resources=9, factor=2, cv=KFold(4)), cars, mpg,
    ["p", "n_neighbors"])

with open("tests/testthat/fixtures/sklearn_searches.csv", "w",
          newline="") as f:
    w = csv.writer(f)
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(len(value), -1)
        for i, j in np.ndindex(value.shape):
            w.writerow([name, i + 1, j + 1, repr(float(value[i, j]))])
