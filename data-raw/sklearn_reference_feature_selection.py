"""Write the scikit-learn results for the feature selection tools.

Run from the package root:
    python data-raw/sklearn_reference_feature_selection.py

Inputs are R's own iris, mtcars and airquality, exported to
data-raw/reference-data. Values land in
tests/testthat/fixtures/sklearn_feature_selection.csv. Masks are written as
0/1 and rankings as scikit-learn gives them. Mutual information uses the noise
of NumPy's RandomState(random_state), which sklearnR draws in the same way.
"""
import csv

import numpy as np
import sklearn
from sklearn import feature_selection as fs
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

DATA = "data-raw/reference-data/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
species = np.repeat(["setosa", "versicolor", "virginica"], 50)
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
mpg, cars = mtcars[:, 0], mtcars[:, 1:]
scaled = (cars - cars.mean(0)) / cars.std(0)
air = np.genfromtxt(DATA + "airquality.csv", delimiter=",", skip_header=1)
am, gear = cars[:, 7], cars[:, 8]
counts = cars[:, [0, 6, 7, 8, 9]]              # cyl, vs, am, gear, carb
# iris with a copy of petal length and a constant column, for ties
tied = np.c_[iris, iris[:, 2], np.ones(150)]
out = {}
P = "feature_selection_"


def logistic():
    return LogisticRegression(solver="newton-cg", tol=1e-12, max_iter=100000)


def support(selector):
    return selector.get_support().astype(float)


# Score functions
out[P + "f_classif"] = np.c_[fs.f_classif(iris, species)]
out[P + "f_oneway"] = np.c_[fs.f_oneway(iris[:50, 1:3], iris[50:100, 1:3],
                                        iris[100:, 1:3])]
out[P + "f_regression"] = np.c_[fs.f_regression(cars, mpg)]
out[P + "f_regression_origin"] = np.c_[fs.f_regression(cars, mpg,
                                                       center=False)]
out[P + "r_regression"] = fs.r_regression(cars, mpg)
out[P + "r_regression_origin"] = fs.r_regression(cars, mpg, center=False)
edge = np.c_[cars[:, :2], np.ones(32)]
out[P + "f_regression_finite"] = np.c_[fs.f_regression(edge, mpg)]
# exact in floating point: a perfect fit, a constant and an ordinary column
small_X = np.array([[0, 1, 1], [0, 1, 0], [2, 1, 1], [2, 1, 3]], dtype=float)
small_y = np.array([0, 0, 2, 2], dtype=float)
out[P + "f_regression_small"] = np.c_[fs.f_regression(small_X, small_y)]
with np.errstate(all="ignore"):
    f, p = fs.f_regression(small_X, small_y, force_finite=False)
# undefined values written as flags, so that the table stays finite
out[P + "f_regression_raw"] = np.c_[np.nan_to_num(f, nan=0, posinf=0),
                                    np.nan_to_num(p, nan=0), np.isnan(f),
                                    np.isinf(f), np.isnan(p)]
out[P + "chi2_iris"] = np.c_[fs.chi2(iris, species)]
out[P + "chi2_binary"] = np.c_[fs.chi2(counts, am)]
out[P + "chi2_gear"] = np.c_[fs.chi2(counts, gear)]

# Mutual information: the noise follows NumPy's RandomState(random_state)
out[P + "mi_classif"] = fs.mutual_info_classif(iris, species, random_state=0)
out[P + "mi_classif_k5"] = fs.mutual_info_classif(iris, species, n_neighbors=5,
                                                  random_state=7)
out[P + "mi_regression"] = fs.mutual_info_regression(cars, mpg,
                                                     random_state=0)
out[P + "mi_regression_discrete"] = fs.mutual_info_regression(
    cars, mpg, discrete_features=[0, 6, 7, 8, 9], random_state=0)
out[P + "mi_classif_discrete"] = fs.mutual_info_classif(
    cars[:, [0, 1, 2, 6, 7, 8, 9]], am, discrete_features=[0, 4, 5, 6],
    random_state=3)
out[P + "mi_classif_all_discrete"] = fs.mutual_info_classif(
    counts, gear, discrete_features=True)

# VarianceThreshold
m = fs.VarianceThreshold().fit(air)
out[P + "variance_air"], out[P + "variance_air_support"] = (m.variances_,
                                                            support(m))
m = fs.VarianceThreshold(threshold=100).fit(air)
out[P + "variance_air_100"] = support(m)
m = fs.VarianceThreshold(0.5).fit(tied)
out[P + "variance_tied"], out[P + "variance_tied_support"] = (m.variances_,
                                                              support(m))

# Univariate selectors, ties included: column 5 copies column 3
for k in [1, 2, 3, 5]:
    m = fs.SelectKBest(fs.f_classif, k=k).fit(tied[:, :5], species)
    out[P + f"kbest_tied_{k}"] = support(m)
m = fs.SelectKBest(fs.f_regression, k=4).fit(cars, mpg)
out[P + "kbest_cars"], out[P + "kbest_cars_scores"] = support(m), m.scores_
out[P + "kbest_cars_pvalues"] = m.pvalues_
out[P + "kbest_cars_inverse"] = m.inverse_transform(m.transform(cars[:3]))
for q in [10, 25, 30, 50, 80]:
    m = fs.SelectPercentile(fs.f_regression, percentile=q).fit(cars, mpg)
    out[P + f"percentile_cars_{q}"] = support(m)
for q in [20, 40, 60]:
    m = fs.SelectPercentile(fs.f_classif, percentile=q).fit(tied[:, :5],
                                                             species)
    out[P + f"percentile_tied_{q}"] = support(m)
m = fs.SelectPercentile(fs.r_regression, percentile=50).fit(cars, mpg)
out[P + "percentile_r"] = support(m)
for alpha in [0.05, 1e-4, 1e-8]:
    tag = f"{alpha:g}".replace("-", "m").replace(".", "")
    for name, cls in {"fpr": fs.SelectFpr, "fdr": fs.SelectFdr,
                      "fwe": fs.SelectFwe}.items():
        m = cls(fs.f_regression, alpha=alpha).fit(cars, mpg)
        out[P + f"{name}_{tag}"] = support(m)
for mode, param in [("percentile", 40), ("k_best", 3), ("fpr", 1e-4),
                    ("fdr", 1e-4), ("fwe", 1e-4)]:
    m = fs.GenericUnivariateSelect(fs.f_regression, mode=mode,
                                   param=param).fit(cars, mpg)
    out[P + f"generic_{mode}"] = support(m)
m = fs.SelectKBest(fs.chi2, k=2).fit(counts, gear)
out[P + "kbest_chi2"] = support(m)

# SelectFromModel
m = fs.SelectFromModel(Lasso(alpha=0.5, tol=1e-12, max_iter=100000)).fit(
    scaled, mpg)
out[P + "sfm_lasso"], out[P + "sfm_lasso_threshold"] = support(m), m.threshold_
for tag, threshold in [("mean", "mean"), ("median", "median"),
                       ("scaled", "1.25*mean"), ("number", 1.5),
                       ("half_median", "0.5 * median")]:
    m = fs.SelectFromModel(LinearRegression(), threshold=threshold).fit(
        scaled, mpg)
    out[P + f"sfm_ols_{tag}"] = support(m)
    out[P + f"sfm_ols_{tag}_threshold"] = m.threshold_
m = fs.SelectFromModel(LinearRegression(), threshold=-np.inf,
                       max_features=3).fit(scaled, mpg)
out[P + "sfm_max_features"] = support(m)
m = fs.SelectFromModel(LinearRegression(), max_features=2).fit(scaled, mpg)
out[P + "sfm_max_mean"] = support(m)
for order in [1, 2, np.inf, -np.inf, 3]:
    tag = {np.inf: "inf", -np.inf: "minus_inf"}.get(order, str(order))
    m = fs.SelectFromModel(logistic(), norm_order=order).fit(iris, species)
    out[P + f"sfm_logistic_{tag}"] = support(m)
    out[P + f"sfm_logistic_{tag}_threshold"] = m.threshold_
m = fs.SelectFromModel(LinearSVC(tol=1e-12, max_iter=100000)).fit(iris,
                                                                   species)
out[P + "sfm_linearsvc"], out[P + "sfm_linearsvc_threshold"] = (support(m),
                                                                m.threshold_)
tree = DecisionTreeClassifier(max_depth=3, random_state=0)
m = fs.SelectFromModel(tree).fit(iris, species)
out[P + "sfm_tree"], out[P + "sfm_tree_threshold"] = support(m), m.threshold_
fitted = LinearRegression().fit(scaled, mpg)
m = fs.SelectFromModel(fitted, prefit=True, threshold="median")
out[P + "sfm_prefit"] = m.transform(scaled[:4])

# RFE
for tag, args in [("n3", dict(n_features_to_select=3)),
                  ("step2", dict(n_features_to_select=2, step=2)),
                  ("step_fraction", dict(n_features_to_select=1, step=0.3)),
                  ("half", dict()),
                  ("fraction", dict(n_features_to_select=0.4))]:
    m = fs.RFE(LinearRegression(), **args).fit(scaled, mpg)
    out[P + f"rfe_{tag}_ranking"] = m.ranking_
    out[P + f"rfe_{tag}_support"] = support(m)
    if tag == "n3":
        out[P + "rfe_n3_predict"] = m.predict(scaled)
        out[P + "rfe_n3_score"] = m.score(scaled, mpg)
m = fs.RFE(logistic(), n_features_to_select=1).fit(iris, species)
out[P + "rfe_logistic_ranking"] = m.ranking_
out[P + "rfe_logistic_proba"] = m.predict_proba(iris[::10])
m = fs.RFE(LinearSVC(tol=1e-12, max_iter=100000),
           n_features_to_select=2).fit(iris, species)
out[P + "rfe_linearsvc_ranking"] = m.ranking_
m = fs.RFE(tree, n_features_to_select=1).fit(iris, species)
out[P + "rfe_tree_ranking"] = m.ranking_

# RFECV
for tag, args in [("ols", dict(cv=KFold(5))),
                  ("ols_mse", dict(cv=KFold(4, shuffle=True, random_state=3),
                                   scoring="neg_mean_squared_error")),
                  ("ols_step", dict(cv=KFold(5), step=3,
                                    min_features_to_select=2))]:
    m = fs.RFECV(LinearRegression(), **args).fit(scaled, mpg)
    out[P + f"rfecv_{tag}_n"] = m.n_features_
    out[P + f"rfecv_{tag}_ranking"] = m.ranking_
    out[P + f"rfecv_{tag}_mean"] = m.cv_results_["mean_test_score"]
    out[P + f"rfecv_{tag}_std"] = m.cv_results_["std_test_score"]
    out[P + f"rfecv_{tag}_sizes"] = m.cv_results_["n_features"]
    out[P + f"rfecv_{tag}_split1"] = m.cv_results_["split1_test_score"]
    out[P + f"rfecv_{tag}_split1_ranking"] = m.cv_results_["split1_ranking"]
    out[P + f"rfecv_{tag}_split1_support"] = m.cv_results_[
        "split1_support"].astype(float)
m = fs.RFECV(logistic(), cv=StratifiedKFold(5, shuffle=True,
                                            random_state=0)).fit(iris, species)
out[P + "rfecv_logistic_n"] = m.n_features_
out[P + "rfecv_logistic_ranking"] = m.ranking_
out[P + "rfecv_logistic_mean"] = m.cv_results_["mean_test_score"]

# SequentialFeatureSelector
for tag, args in [("forward", dict(n_features_to_select=3)),
                  ("backward", dict(n_features_to_select=3,
                                    direction="backward")),
                  ("auto", dict()),
                  ("tol", dict(tol=0.01)),
                  ("backward_tol", dict(tol=-0.01, direction="backward")),
                  ("fraction", dict(n_features_to_select=0.2)),
                  ("mse", dict(n_features_to_select=2,
                               scoring="neg_mean_squared_error",
                               cv=KFold(4, shuffle=True, random_state=1)))]:
    m = fs.SequentialFeatureSelector(LinearRegression(), **args).fit(cars,
                                                                     mpg)
    out[P + f"sfs_{tag}"] = support(m)
for direction in ["forward", "backward"]:
    m = fs.SequentialFeatureSelector(logistic(), n_features_to_select=2,
                                     direction=direction).fit(iris, species)
    out[P + f"sfs_logistic_{direction}"] = support(m)

# Inside a pipeline
pipe = make_pipeline(StandardScaler(), fs.SelectKBest(fs.f_classif, k=2),
                     logistic()).fit(iris, species)
out[P + "pipeline_proba"] = pipe.predict_proba(iris[::15])
pipe = make_pipeline(fs.RFE(LinearRegression(), n_features_to_select=4),
                     LinearRegression()).fit(scaled, mpg)
out[P + "pipeline_rfe_predict"] = pipe.predict(scaled)

with open("tests/testthat/fixtures/sklearn_feature_selection.csv", "w",
          newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow([name, i + 1, j + 1, repr(float(v))])
print(f"Written with scikit-learn {sklearn.__version__}, "
      f"NumPy {np.__version__}")
