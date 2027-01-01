"""Write the scikit-learn results for the dummy models, GroupKFold,
TimeSeriesSplit, balanced accuracy, ROC AUC and cross_validate.

Run from the package root:  python data-raw/sklearn_reference_screening.py

Results land in tests/testthat/fixtures/sklearn_screening.csv. Row numbers
are written 1-based. Written with scikit-learn 1.10.0 and NumPy 2.5.3.
"""
import csv
import warnings

import numpy as np
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, GroupKFold, KFold,
                                     TimeSeriesSplit, cross_validate)
from sklearn.naive_bayes import GaussianNB

DATA = "data-raw/reference-data/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
species = np.repeat(["setosa", "versicolor", "virginica"], 50)
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
mpg, cars = mtcars[:, 0], mtcars[:, 1:]
out = {}

# Dummy models
y = np.array(list("abbcbbacb"))
w = np.array([1, 2, 1, 5, 1, 1, 3, 4, 1.])
X = np.zeros((9, 1))
for s in ["prior", "most_frequent", "uniform", "constant"]:
    m = DummyClassifier(strategy=s, constant="c").fit(X, y)
    out["dummy_proba_" + s] = m.predict_proba(X[:2])
    if s != "uniform":
        out["dummy_predict_" + s] = [list("abc").index(v) for v in
                                     m.predict(X[:2])]
m = DummyClassifier().fit(X, y, sample_weight=w)
out["dummy_prior"] = m.class_prior_
out["dummy_score"] = m.score(X, y, sample_weight=w)
out["dummy_regressor"] = [
    DummyRegressor(**a).fit(cars, mpg).constant_.item() for a in
    [dict(), dict(strategy="median"), dict(strategy="quantile", quantile=0.3),
     dict(strategy="constant", constant=7)]]
out["dummy_regressor_weighted"] = DummyRegressor().fit(
    X, w, sample_weight=w).constant_

# Splitters: the fold of every row, and the ends of every time split
groups = np.array(list("eadbbcaffdebcaaagheecb"))
Xg = np.zeros((len(groups), 1))
sets = {"plain": GroupKFold(3), "five": GroupKFold(5)}
for seed in [0, 42]:
    sets[f"shuffled_{seed}"] = GroupKFold(3, shuffle=True, random_state=seed)
for name, cv in sets.items():
    fold = np.zeros(len(groups))
    for i, (_, test) in enumerate(cv.split(Xg, groups=groups)):
        fold[test] = i + 1
    out["groupkfold_" + name] = fold
numbers = np.array([10, 9, 2, 10, 2, 2, 9, 100, 100, 3, 3, 3])
fold = np.zeros(12)
for i, (_, test) in enumerate(GroupKFold(3, shuffle=True, random_state=7).split(
        numbers[:, None], groups=numbers)):
    fold[test] = i + 1
out["groupkfold_numbers"] = fold
for name, (n, a) in {
        "default": (23, dict(n_splits=4)),
        "gap": (30, dict(n_splits=3, gap=2)),
        "window": (30, dict(n_splits=3, test_size=5, max_train_size=8, gap=1)),
        "long": (30, dict(n_splits=3, max_train_size=100))}.items():
    out["timeseries_" + name] = [
        [tr[0] + 1, tr[-1] + 1, len(tr), te[0] + 1, te[-1] + 1, len(te)]
        for tr, te in TimeSeriesSplit(**a).split(np.zeros((n, 1)))]

# Metrics
truth = np.array([9, 10, 10, 9, 11, 2, 2, 10])
guess = np.array([9, 10, 9, 9, 10, 2, 11, 10])
out["balanced"] = [balanced_accuracy_score(truth, guess),
                   balanced_accuracy_score(truth, guess, adjusted=True)]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    out["balanced_unseen"] = [
        balanced_accuracy_score([1, 1, 2, 2], [1, 3, 2, 2]),
        balanced_accuracy_score([1, 1, 2, 2], [1, 3, 2, 2], adjusted=True)]
hp = np.round(cars[:, 2], -1)            # rounded, so that scores tie
out["auc_binary"] = roc_auc_score(cars[:, 7], -hp)
nb = GaussianNB().fit(iris[:, :2], species)
rows = np.r_[0:50, 50:80, 100:115]       # unequal classes
p, truth = nb.predict_proba(iris[rows, :2]), species[rows]
for how in ["ovr", "ovo"]:
    for average in ["macro", "weighted"]:
        out[f"auc_{how}_{average}"] = roc_auc_score(
            truth, p, multi_class=how, average=average)
out["auc_each"] = roc_auc_score(truth, p, multi_class="ovr", average=None)
out["auc_labels"] = roc_auc_score(
    truth[:80], p[:80], multi_class="ovo", labels=np.unique(species))

# Cross-validation
scoring = ["accuracy", "balanced_accuracy", "roc_auc_ovr",
           "roc_auc_ovr_weighted", "roc_auc_ovo", "roc_auc_ovo_weighted"]
cv = KFold(4, shuffle=True, random_state=1)
r = cross_validate(GaussianNB(), iris[:, :2], species, cv=cv, scoring=scoring,
                   return_train_score=True)
out["cv_test"] = np.c_[tuple(r["test_" + s] for s in scoring)]
out["cv_train"] = np.c_[tuple(r["train_" + s] for s in scoring)]
two = slice(50, 150)
out["cv_auc_decision"] = cross_validate(
    LinearDiscriminantAnalysis(), iris[two, :2], species[two],
    scoring="roc_auc")["test_score"]
out["cv_auc_proba"] = cross_validate(
    GaussianNB(), iris[two, :2], species[two], scoring="roc_auc")["test_score"]
out["cv_groups"] = cross_validate(
    LinearRegression(), cars[:, [4, 2]], mpg, groups=cars[:, 9],
    cv=GroupKFold(3))["test_score"]
s = GridSearchCV(GaussianNB(), {"var_smoothing": [1e-9, 0.1, 1]},
                 cv=GroupKFold(3)).fit(iris, species,
                                       groups=np.tile(np.arange(10), 15))
out["grid_groups"] = s.cv_results_["mean_test_score"]

with open("tests/testthat/fixtures/sklearn_screening.csv", "w",
          newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow(["screening_" + name, i + 1, j + 1, repr(float(v))])
print(f"Written with scikit-learn {sklearn.__version__}, NumPy {np.__version__}")
