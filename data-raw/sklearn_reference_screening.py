"""Write the scikit-learn results for the dummy models, GroupKFold,
TimeSeriesSplit, balanced accuracy, ROC AUC, cross_validate and the
transform() of discriminant analysis, isotonic regression and voting.

Run from the package root:  python data-raw/sklearn_reference_screening.py

Results land in tests/testthat/fixtures/sklearn_screening.csv. Row numbers
are written 1-based. Written with scikit-learn 1.10.0 and NumPy 2.5.3.
"""
import csv
import warnings

import numpy as np
import sklearn
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import VotingClassifier, VotingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, GroupKFold, KFold,
                                     TimeSeriesSplit, cross_validate)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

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
out["dummy_weighted_quantiles"] = [
    DummyRegressor(strategy="quantile", quantile=q).fit(
        X, np.array([5, 3, 8, 1, 9, 2, 7, 4, 6.]), sample_weight=v
    ).constant_.item()
    for v in [w, w * (np.arange(9) % 3 > 0)] for q in [0, 0.25, 0.5, 0.9, 1]]
out["dummy_weighted_median"] = DummyRegressor(strategy="median").fit(
    X, np.array([5, 3, 8, 1, 9, 2, 7, 4, 6.]), sample_weight=w).constant_
two_y = np.c_[mpg, cars[:, 1]]
m = DummyRegressor(strategy="quantile", quantile=0.3).fit(cars, two_y)
out["dummy_multi_regressor"] = m.constant_
out["dummy_multi_regressor_score"] = m.score(cars, two_y)
flags = cars[:, [6, 7]]
m = DummyClassifier().fit(cars, flags, sample_weight=cars[:, 9])
out["dummy_multi_prior"] = np.array(m.class_prior_)
out["dummy_multi_predict"] = m.predict(cars[:2])
out["dummy_multi_score"] = [m.score(cars, flags),
                            m.score(None, flags, sample_weight=mpg)]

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
wt = np.array([1, 2, 0.5, 1, 3, 1, 2, 1])
out["balanced_weighted"] = [
    balanced_accuracy_score(truth, guess, sample_weight=wt),
    balanced_accuracy_score(truth, guess, sample_weight=wt, adjusted=True)]
hp = np.round(cars[:, 2], -1)            # rounded, so that scores tie
out["auc_binary"] = roc_auc_score(cars[:, 7], -hp)
out["auc_partial"] = [
    roc_auc_score(cars[:, 7], -hp, max_fpr=f, sample_weight=s)
    for s in [None, cars[:, 9], cars[:, 9] * (mpg > 15)]
    for f in [0.01, 0.1, 0.37, 0.9, 1, None]]
flags3 = np.c_[cars[:, 6], cars[:, 7], mpg > 20]
scores3 = np.round(np.c_[cars[:, 5], -cars[:, 2], -cars[:, 4]], 0)
flags3[:, 2][np.arange(32) % 5 == 0] = 1
mixed = ~np.isin(flags3.sum(1), [0, 3])
flags3, scores3, sw = flags3[mixed], scores3[mixed], cars[mixed, 9]
for name, s in {"plain": None, "weighted": sw}.items():
    out["auc_labels_" + name] = [
        roc_auc_score(flags3, scores3, average=a, sample_weight=s, max_fpr=f)
        for a in ["macro", "weighted", "micro", "samples"] for f in [None, 0.3]]
out["auc_labels_each"] = roc_auc_score(flags3, scores3, average=None)
nb = GaussianNB().fit(iris[:, :2], species)
rows = np.r_[0:50, 50:80, 100:115]       # unequal classes
p, truth = nb.predict_proba(iris[rows, :2]), species[rows]
for how in ["ovr", "ovo"]:
    for average in ["macro", "weighted"]:
        out[f"auc_{how}_{average}"] = roc_auc_score(
            truth, p, multi_class=how, average=average)
rw = 1 + np.arange(len(rows)) % 4
out["auc_ovr_micro"] = roc_auc_score(truth, p, multi_class="ovr",
                                     average="micro")
out["auc_ovr_sample_weight"] = [
    roc_auc_score(truth, p, multi_class="ovr", average=a, sample_weight=rw)
    for a in ["macro", "weighted", "micro"]]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    out["auc_ovr_missing"] = roc_auc_score(
        truth[:80], p[:80], multi_class="ovr", average="weighted",
        labels=np.unique(species))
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

# Predictors that are transformers too
m = LinearDiscriminantAnalysis().fit(iris, species)
out["lda_transform"] = m.transform(iris)
out["lda_scalings"] = m.scalings_
out["lda_ratio"] = m.explained_variance_ratio_
m = LinearDiscriminantAnalysis(n_components=1, priors=[0.2, 0.3, 0.5]).fit(
    iris, species)
out["lda_one"] = m.fit_transform(iris, species)
out["lda_one_ratio"] = m.explained_variance_ratio_
collinear = np.c_[iris[two], iris[two, 0] * 2, np.ones(100)]
out["lda_collinear"] = LinearDiscriminantAnalysis().fit_transform(
    collinear, species[two])
out["lda_pipeline"] = cross_validate(
    make_pipeline(LinearDiscriminantAnalysis(), KNeighborsClassifier()),
    iris, species)["test_score"]
out["isotonic_transform"] = IsotonicRegression(out_of_bounds="clip").fit(
    cars[:, 4], -mpg).transform(np.linspace(1, 6, 15))
members = [("nb", GaussianNB()), ("lda", LinearDiscriminantAnalysis())]
out["voting_hard"] = VotingClassifier(members).fit_transform(iris, species)
out["voting_soft"] = VotingClassifier(members, voting="soft").fit(
    iris, species).transform(iris)
out["voting_array"] = VotingClassifier(
    members, voting="soft", flatten_transform=False).fit(
        iris, species).transform(iris)[1]
out["voting_regressor"] = VotingRegressor(
    [("lr", LinearRegression()), ("ridge", Ridge())]).fit_transform(cars, mpg)
for name, target in {"one": mpg, "two": cars[:, [5, 1]]}.items():
    x_scores, y_scores = PLSRegression(2, tol=1e-12).fit_transform(cars, target)
    out["pls_x_" + name], out["pls_y_" + name] = x_scores, y_scores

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
