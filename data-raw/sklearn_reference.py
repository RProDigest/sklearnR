"""Write the scikit-learn results that the tests compare against.

Run from the package root:  python data-raw/sklearn_reference.py

Inputs are R's own iris, mtcars and airquality, exported to data-raw/reference-data, because
the iris bundled with scikit-learn differs from R's in two rows. Row numbers are
written 1-based. Values land in tests/testthat/fixtures/sklearn.csv.
"""
import csv

import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             mean_squared_error,
                             precision_recall_fscore_support, r2_score)
from sklearn.model_selection import (GridSearchCV, KFold, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = "data-raw/reference-data/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
species = np.repeat(["setosa", "versicolor", "virginica"], 50)
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
air = np.genfromtxt(DATA + "airquality.csv", delimiter=",", skip_header=1)
air, temp = air[:, :3], air[:, 3]
mpg, cars = mtcars[:, 0], mtcars[:, 1:]

out = {}


def logistic(name, X, y, **args):
    """A tight tolerance, so that the comparison is with the true optimum."""
    m = LogisticRegression(solver="newton-cg", tol=1e-12, max_iter=100000,
                           **args).fit(X, y)
    out[name + "_coef"] = m.coef_
    out[name + "_intercept"] = m.intercept_
    out[name + "_proba"] = m.predict_proba(X)
    out[name + "_decision"] = m.decision_function(X)
    return m


# Preprocessing and decomposition
scaler = StandardScaler().fit(iris)
out["scaler_transform"] = scaler.transform(iris)
out["scaler_scale"] = scaler.scale_
constant = np.c_[np.arange(1, 6), np.full(5, 0.1)]
out["scaler_constant"] = StandardScaler().fit_transform(constant)
for name, X in {"iris": iris, "cars": cars, "wide": cars[:6]}.items():
    pca = PCA(svd_solver="full").fit(X)
    k = 5 if name == "wide" else X.shape[1]   # drop the zero-variance direction
    out[f"pca_{name}_components"] = pca.components_[:k]
    out[f"pca_{name}_scores"] = pca.transform(X)[:, :k]
    out[f"pca_{name}_variance"] = pca.explained_variance_[:k]
    out[f"pca_{name}_ratio"] = pca.explained_variance_ratio_[:k]
fractions = [0.5, 0.9, 0.925, 0.95, 0.99, 0.999]
out["pca_fraction"] = [[f, PCA(f, svd_solver="full").fit(iris).n_components_]
                       for f in fractions]

# Linear regression: ordinary, collinear, wide, no intercept
twin = np.c_[np.arange(1, 6), 2 * np.arange(1, 6)]
problems = {
    "cars": (cars, mpg, True),
    "collinear": (twin, np.array([1, 3, 2, 5, 4.0]), True),
    "wide": (cars[:6], mpg[:6], True),
    "origin": (iris[:, :3], iris[:, 3], False),
}
for name, (X, y, intercept) in problems.items():
    m = LinearRegression(fit_intercept=intercept).fit(X, y)
    out[f"linear_{name}_coef"] = m.coef_
    out[f"linear_{name}_intercept"] = m.intercept_
    out[f"linear_{name}_rank"] = m.rank_
out["linear_collinear_new"] = LinearRegression().fit(*problems["collinear"][:2]
    ).predict(np.c_[[1, 2, 3], [0, 0, 0]])

# Logistic regression
two = iris[50:], species[50:]
logistic("logit_binary", *two)
logistic("logit_strong", *two, C=0.01)
logistic("logit_weak", *two, C=100)
logistic("logit_none", *two, C=np.inf)
logistic("logit_origin", *two, fit_intercept=False)
logistic("logit_multi", iris, species)
logistic("logit_multi_strong", iris, species, C=0.05)
default = LogisticRegression(max_iter=1000).fit(iris, species)
out["logit_default_proba"] = default.predict_proba(iris)

# Splits
for seed in (0, 1, 42, 2**31, 2**32 - 1):
    train, test = train_test_split(np.arange(1, 151), test_size=0.2,
                                   random_state=seed)
    out[f"split_{seed}"] = np.r_[test, train]
train, test = train_test_split(np.arange(1, 5001), test_size=30,
                               random_state=42)
out["split_large"] = np.r_[test, train]


def fold_of(cv, y):
    fold = np.zeros(len(y), int)
    for i, (_, test) in enumerate(cv.split(np.zeros((len(y), 1)), y)):
        fold[test] = i + 1
    return fold


uneven = np.array(list("bbacbbabcbbabcabbbcabba"))
shuffled = dict(shuffle=True, random_state=42)
out["kfold"] = fold_of(KFold(5), uneven)
out["kfold_shuffled"] = fold_of(KFold(5, **shuffled), uneven)
out["stratified"] = fold_of(StratifiedKFold(3), uneven)
out["stratified_shuffled"] = fold_of(StratifiedKFold(3, **shuffled), uneven)

# Cross-validation scores
tight = dict(solver="newton-cg", tol=1e-10, max_iter=100000)
out["cv_linear"] = cross_val_score(LinearRegression(), cars, mpg, cv=4)
out["cv_linear_shuffled"] = cross_val_score(LinearRegression(), cars, mpg,
                                            cv=KFold(4, **shuffled))
pipe = make_pipeline(StandardScaler(), PCA(2), LogisticRegression(**tight))
out["cv_pipeline"] = cross_val_score(pipe, iris, species, cv=5)
out["cv_pipeline_shuffled"] = cross_val_score(
    pipe, iris, species, cv=StratifiedKFold(5, **shuffled))

# Imputation: airquality, plus a feature that is never observed
for strategy in ("mean", "median", "most_frequent", "constant"):
    m = SimpleImputer(strategy=strategy, add_indicator=True).fit(air)
    out[f"impute_{strategy}"] = m.transform(air)
    out[f"impute_{strategy}_statistics"] = m.statistics_
gap = np.array([[1, np.nan, np.nan], [2, np.nan, 3], [2, np.nan, 5]])
later = np.array([[np.nan, 7, 1], [4, np.nan, np.nan]])
for keep in (False, True):
    m = SimpleImputer(add_indicator=True, keep_empty_features=keep).fit(gap)
    out[f"impute_empty_{keep}"] = m.transform(later)

# One-hot encoding: text with missing values beside numbers
table = np.empty((23, 2), dtype=object)
table[:, 0] = list("bbacbbabcbbabcabbbcabba")
table[[3, 9], 0] = np.nan
table[:, 1] = [10, 9] * 11 + [10]
for drop in (None, "first", "if_binary"):
    m = OneHotEncoder(drop=drop, sparse_output=False).fit(table)
    out[f"onehot_{drop}"] = m.transform(table)
m = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(table)
out["onehot_unknown"] = m.transform(np.array([["z", 9], ["a", 8]], object))

# Grid searches. Iris gives many tied candidates.


def search(name, *args, X, y, **kwargs):
    m = GridSearchCV(*args, **kwargs).fit(X, y)
    r = m.cv_results_
    out[f"grid_{name}_splits"] = np.c_[
        tuple(r[f"split{i}_test_score"] for i in range(m.n_splits_))]
    out[f"grid_{name}_summary"] = np.c_[
        r["mean_test_score"], r["std_test_score"], r["rank_test_score"]]
    out[f"grid_{name}_best"] = [m.best_index_ + 1, m.best_score_]
    out[f"grid_{name}_predict"] = (
        m.predict_proba(X) if hasattr(m, "predict_proba") else m.predict(X))
    if kwargs.get("return_train_score"):
        out[f"grid_{name}_train"] = r["mean_train_score"]


pipe = make_pipeline(StandardScaler(), PCA(), LogisticRegression(**tight))
grid = {"pca__n_components": [1, 2, 3],
        "logisticregression__C": [0.01, 0.1, 1, 10, 100]}
search("iris", pipe, grid, X=iris, y=species)
search("iris_ten", pipe, grid, X=iris, y=species, scoring="f1_macro",
       cv=StratifiedKFold(10, **shuffled))
pipe = make_pipeline(SimpleImputer(), StandardScaler(), LinearRegression())
search("air", pipe,
       {"simpleimputer__strategy": ["mean", "median", "most_frequent"],
        "linearregression__fit_intercept": [False, True]},
       X=air, y=temp, scoring="neg_mean_squared_error",
       cv=KFold(5, **shuffled), return_train_score=True)
pipe = make_pipeline(OneHotEncoder(handle_unknown="ignore"),
                     LogisticRegression(**tight))
search("onehot", pipe, {"logisticregression__C": [0.1, 1, 10]},
       X=mtcars[:, [1, 9, 10]], y=mtcars[:, 8], cv=4)

# Metrics
truth = np.array([9, 10, 10, 9, 11, 2, 2, 10])
guess = np.array([9, 10, 9, 9, 10, 2, 11, 10])
out["confusion"] = confusion_matrix(truth, guess)
out["report"] = np.c_[precision_recall_fscore_support(truth, guess,
                                                      zero_division=0)]
out["accuracy"] = accuracy_score(truth, guess)
out["mse"] = mean_squared_error(truth, guess)
out["r2"] = r2_score(truth, guess)

# Random forests agree on average, so save the mean held-out score
rows = {s: train_test_split(np.arange(32), test_size=0.25, random_state=s)
        for s in range(20)}
out["forest_regressor"] = np.mean([
    RandomForestRegressor(200, random_state=s).fit(cars[a], mpg[a])
    .score(cars[b], mpg[b]) for s, (a, b) in rows.items()])
rows = {s: train_test_split(np.arange(150), test_size=0.4, random_state=s)
        for s in range(20)}
out["forest_classifier"] = np.mean([
    RandomForestClassifier(200, random_state=s).fit(iris[a], species[a])
    .score(iris[b], species[b]) for s, (a, b) in rows.items()])

with open("tests/testthat/fixtures/sklearn.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow([name, i + 1, j + 1, repr(float(v))])
with open("tests/testthat/fixtures/VERSION", "w") as f:
    f.write(f"scikit-learn {sklearn.__version__}, NumPy {np.__version__}\n")
