"""Write the scikit-learn results for HistGradientBoosting* and AdaBoostRegressor.

Run from the package root:  python data-raw/sklearn_reference_hist_boosting.py

Inputs are R's own iris and mtcars (data-raw/reference-data) and a synthetic
data set with missing values and a categorical column, which this script
writes to tests/testthat/fixtures/hist_boosting_data.csv. Results land in
tests/testthat/fixtures/sklearn_hist_boosting.csv. Written with
scikit-learn 1.10.0 and NumPy 2.5.3.
"""
import csv

import numpy as np
import sklearn
from sklearn import ensemble

DATA = "data-raw/reference-data/"
FIX = "tests/testthat/fixtures/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
species = np.repeat(["setosa", "versicolor", "virginica"], 50)
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
mpg, cars = mtcars[:, 0], mtcars[:, 1:]
two = slice(50, 150)
out = {}

# Synthetic data: x2 has missing values, x3 is a category coded 0..5 with
# missing values, x4 has heavy ties, x5 has more than 255 distinct values.
rng = np.random.RandomState(0)
n = 600
x1 = rng.normal(size=n)
x2 = rng.uniform(-2, 2, size=n)
x2[rng.uniform(size=n) < 0.1] = np.nan
x3 = rng.randint(0, 6, size=n).astype(float)
x3[rng.uniform(size=n) < 0.05] = np.nan
x4 = np.round(rng.normal(size=n), 1)
x5 = rng.uniform(0, 10, size=n)
effect = np.array([0.0, 1.5, -1.0, 2.0, 0.5, -2.0])
cat = np.where(np.isnan(x3), 1.0, effect[np.nan_to_num(x3).astype(int)])
signal = (1.5 * x1 + np.where(np.isnan(x2), -1.0, np.sin(2 * np.nan_to_num(x2)))
          + cat + 0.5 * x4 + np.cos(x5))
y_reg = signal + rng.normal(scale=0.5, size=n)
y_pos = np.exp(0.3 * signal) * rng.gamma(4, 0.25, size=n)
y_count = rng.poisson(np.exp(0.3 * signal)).astype(float)
y_bin = (signal + rng.logistic(size=n) > 0.5).astype(int)
y_multi = np.digitize(signal + rng.normal(scale=0.7, size=n), [-0.5, 1.5])
X = np.column_stack([x1, x2, x3, x4, x5])
with open(FIX + "hist_boosting_data.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["x1", "x2", "x3", "x4", "x5", "y_reg", "y_pos", "y_count",
                "y_bin", "y_multi"])
    for row in np.column_stack([X, y_reg, y_pos, y_count, y_bin, y_multi]):
        w.writerow(["NA" if np.isnan(v) else repr(float(v)) for v in row])
Xn = X[:, [0, 1, 3, 4]]          # without the categorical column
train, test = slice(0, 450), slice(450, 600)
HGBR = ensemble.HistGradientBoostingRegressor
HGBC = ensemble.HistGradientBoostingClassifier
quick = dict(max_iter=40)

# Regression: small data, then every loss on the synthetic data
m = HGBR(min_samples_leaf=3, max_iter=60).fit(cars, mpg)
out["hgb_mtcars"] = m.predict(cars)
m = HGBR(min_samples_leaf=5, max_depth=2, l2_regularization=1,
         learning_rate=0.3, max_iter=30).fit(iris[:, 1:], iris[:, 0])
out["hgb_iris_depth"] = m.predict(iris[:, 1:])
m = HGBR(max_leaf_nodes=6, max_bins=16, max_iter=30).fit(Xn[train], y_reg[train])
out["hgb_small_bins"] = m.predict(Xn[test])
for loss, target in {"squared_error": y_reg, "absolute_error": y_reg,
                     "poisson": y_count, "gamma": y_pos}.items():
    m = HGBR(loss=loss, **quick).fit(Xn[train], target[train])
    out["hgb_" + loss] = m.predict(Xn[test])
    if loss == "squared_error":
        out["hgb_baseline"] = m._baseline_prediction
        out["hgb_thresholds_x5"] = m._bin_mapper.bin_thresholds_[3]
        out["hgb_thresholds_x2"] = m._bin_mapper.bin_thresholds_[1]
        staged = list(m.staged_predict(Xn[test]))
        out["hgb_staged_10"] = staged[9]
m = HGBR(loss="quantile", quantile=0.8, **quick).fit(Xn[train], y_reg[train])
out["hgb_quantile"] = m.predict(Xn[test])

# Categorical feature (x3, at position 3 of 5) and missing values
m = HGBR(categorical_features=[2], **quick).fit(X[train], y_reg[train])
out["hgb_categorical"] = m.predict(X[test])
m = HGBR(categorical_features=[2], min_samples_leaf=40, max_iter=20).fit(
    X[train], y_reg[train])
out["hgb_categorical_big_leaf"] = m.predict(X[test])

# Constraints
m = HGBR(monotonic_cst=[1, -1, 0, 0], **quick).fit(Xn[train], y_reg[train])
out["hgb_monotonic"] = m.predict(Xn[test])
m = HGBR(interaction_cst=[[0, 1], [2, 3]], **quick).fit(Xn[train],
                                                         y_reg[train])
out["hgb_interaction"] = m.predict(Xn[test])

# Classification
m = HGBC().fit(iris, species)
out["hgbc_iris_proba"] = m.predict_proba(iris)
out["hgbc_iris_decision"] = m.decision_function(iris)
m = HGBC(max_iter=50).fit(iris[two], species[two])
out["hgbc_binary_proba"] = m.predict_proba(iris[two])[:, 1]
out["hgbc_binary_decision"] = m.decision_function(iris[two])
m = HGBC(categorical_features=[2], **quick).fit(X[train], y_bin[train])
out["hgbc_synthetic_binary"] = m.predict_proba(X[test])[:, 1]
m = HGBC(categorical_features=[2], **quick).fit(X[train], y_multi[train])
out["hgbc_synthetic_multi"] = m.predict_proba(X[test])
out["hgbc_staged_5"] = list(m.staged_predict_proba(X[test]))[4]
m = HGBC(monotonic_cst=[1, 0, 1, 0], **quick).fit(Xn[train], y_bin[train])
out["hgbc_monotonic"] = m.predict_proba(Xn[test])[:, 1]

# Early stopping on a validation set held out with random_state
for name, model, Xe, target in [
        ("es_reg", HGBR(early_stopping=True, random_state=0,
                        validation_fraction=0.2, max_iter=200), Xn, y_reg),
        ("es_reg_r2", HGBR(early_stopping=True, random_state=3, scoring=None,
                           max_iter=200, n_iter_no_change=5), Xn, y_reg),
        ("es_bin", HGBC(early_stopping=True, random_state=1, max_iter=200,
                        categorical_features=[2]), X, y_bin),
        ("es_multi", HGBC(early_stopping=True, random_state=2, max_iter=200,
                          categorical_features=[2], scoring=None), X, y_multi),
        ("es_train", HGBR(early_stopping=True, validation_fraction=None,
                          n_iter_no_change=3, tol=0.01, max_iter=200), Xn,
         y_reg)]:
    m = model.fit(Xe, target)
    out["hgb_" + name + "_n_iter"] = m.n_iter_
    out["hgb_" + name + "_train"] = m.train_score_
    if m.validation_score_.size:
        out["hgb_" + name + "_val"] = m.validation_score_
    out["hgb_" + name + "_pred"] = (m.predict(Xe[test]) if isinstance(m, HGBR)
                                    else m.predict_proba(Xe[test]))

# AdaBoost.R2 is random: average held-out R^2 over seeds
Xa = np.column_stack([x1, x4, x5])
for loss in ["linear", "square", "exponential"]:
    scores = [ensemble.AdaBoostRegressor(loss=loss, n_estimators=50,
                                         random_state=s)
              .fit(Xa[train], y_reg[train]).score(Xa[test], y_reg[test])
              for s in range(20)]
    out["ada_r2_" + loss] = np.mean(scores)
    out["ada_r2_sd_" + loss] = np.std(scores)

with open(FIX + "sklearn_hist_boosting.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow(["hist_boosting_" + name, i + 1, j + 1, repr(float(v))])
print(f"Written with scikit-learn {sklearn.__version__}, NumPy {np.__version__}")
