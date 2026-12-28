"""Write the scikit-learn results for ColumnTransformer and the neighbour
transformers, embeddings and NCA added in sklearnR 0.6.0.

Run from the package root:  python data-raw/sklearn_reference_compose.py

A mixed table (numeric, text with missing values, integer codes) is written
to tests/testthat/fixtures/compose_data.csv; numeric results land in
tests/testthat/fixtures/sklearn_compose.csv and output feature names in
tests/testthat/fixtures/compose_feature_names.csv. Written with
scikit-learn 1.10.0 and NumPy 2.5.5.
"""
import csv

import numpy as np
import sklearn
from sklearn.compose import (ColumnTransformer, make_column_selector,
                             make_column_transformer)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FIX = "tests/testthat/fixtures/"
rng = np.random.RandomState(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.uniform(0, 5, size=n)
vendor = rng.choice(["huawei", "nokia", "zte"], size=n).astype(object)
vendor[[3, 17, 29]] = None
band = rng.choice([700, 1800, 2600], size=n)
y = (x1 + (vendor == "nokia") + rng.normal(scale=0.5, size=n) > 0.5).astype(int)
with open(FIX + "compose_data.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["x1", "x2", "vendor", "band", "y"])
    for i in range(n):
        w.writerow([repr(float(x1[i])), repr(float(x2[i])),
                    "NA" if vendor[i] is None else vendor[i], int(band[i]),
                    int(y[i])])

import pandas as pd
X = pd.DataFrame({"x1": x1, "x2": x2, "vendor": vendor, "band": band})
filled = X.assign(vendor=X.vendor.fillna("missing"))
out, names = {}, {}

def record(key, ct, data, fit_data=None):
    res = ct.fit_transform(data if fit_data is None else fit_data)
    if fit_data is not None:
        res = ct.transform(data)
    out[key] = np.asarray(res, dtype=float)
    names[key] = list(ct.get_feature_names_out())

ct = ColumnTransformer([("num", StandardScaler(), ["x1", "x2"]),
                        ("cat", OneHotEncoder(), ["vendor"])],
                       remainder="passthrough")
record("basic", ct, filled)
record("make", make_column_transformer((StandardScaler(), [0, 1]),
                                       (OneHotEncoder(), ["vendor", "band"]),
                                       verbose_feature_names_out=False),
       filled)
record("selector", ColumnTransformer([
    ("num", StandardScaler(), make_column_selector(dtype_include=np.number)),
    ("cat", OneHotEncoder(), make_column_selector(dtype_exclude=np.number))]),
    filled)
record("remainder_est", ColumnTransformer(
    [("cat", OneHotEncoder(), ["vendor"])], remainder=StandardScaler()),
    filled)
record("weights", ColumnTransformer(
    [("num", StandardScaler(), ["x1"]), ("cat", OneHotEncoder(), ["vendor"])],
    transformer_weights={"num": 2.0, "cat": 0.5}), filled)
record("drop", ColumnTransformer(
    [("num", "passthrough", ["x2", "x1"]), ("gone", "drop", ["band"])]),
    filled)
imp = ColumnTransformer([
    ("num", StandardScaler(), ["x1", "x2"]),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")),
     ["vendor"])])
record("pipeline_cat", imp, X)
record("heldout", ColumnTransformer([
    ("num", StandardScaler(), ["x1", "x2"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["vendor"])]),
    filled.iloc[30:], fit_data=filled.iloc[:30])
model = make_pipeline(imp, LogisticRegression())
model.fit(X.iloc[:30], y[:30])
out["model_proba"] = model.predict_proba(X.iloc[30:])

# Sample weights, neighbour graphs and NCA on R's iris and mtcars
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import (KNeighborsTransformer,
                               NeighborhoodComponentsAnalysis,
                               RadiusNeighborsTransformer)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

DATA = "data-raw/reference-data/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
species = np.repeat([0, 1, 2], 50)
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
mpg, cars = mtcars[:, 0], mtcars[:, 1:]
wc = np.arange(1, 33) % 4 + 0.5          # 1.5, 2.5, 3.5, 0.5, ...
wi = np.tile([1.0, 2.0, 3.0], 50)
out["sw_linear_coef"] = LinearRegression().fit(cars, mpg, sample_weight=wc).coef_
out["sw_linear_intercept"] = LinearRegression().fit(
    cars, mpg, sample_weight=wc).intercept_
r = Ridge(alpha=2.0).fit(cars, mpg, sample_weight=wc)
out["sw_ridge_coef"], out["sw_ridge_intercept"] = r.coef_, r.intercept_
t = DecisionTreeRegressor(max_depth=3, random_state=0).fit(
    cars[:, [5, 3]], mpg, sample_weight=wc)
out["sw_tree_reg"] = t.predict(cars[:, [5, 3]])
t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(
    iris, species, sample_weight=wi)
out["sw_tree_cls"] = t.predict_proba(iris)
out["sw_ridge_score"] = r.score(cars, mpg, sample_weight=wc)

Xs = (iris - iris.mean(0)) / iris.std(0)
q = Xs[::10]
out["knt_distance"] = KNeighborsTransformer(n_neighbors=4).fit(Xs).transform(
    q).toarray()
out["knt_connectivity"] = KNeighborsTransformer(
    n_neighbors=4, mode="connectivity").fit(Xs).transform(q).toarray()
out["knt_manhattan"] = KNeighborsTransformer(
    n_neighbors=3, metric="manhattan").fit(Xs).transform(q).toarray()
out["rnt_distance"] = RadiusNeighborsTransformer(radius=0.6).fit(
    Xs).transform(q).toarray()
out["rnt_connectivity"] = RadiusNeighborsTransformer(
    radius=0.6, mode="connectivity").fit(Xs).transform(q).toarray()

nca = NeighborhoodComponentsAnalysis(init="identity").fit(Xs, species)
out["nca_identity"], out["nca_identity_iter"] = nca.components_, nca.n_iter_
start = np.array([[1.0, 0.5, -0.5, 0.2], [0.1, -1.0, 0.3, 0.8]])
nca = NeighborhoodComponentsAnalysis(n_components=2, init=start,
                                     max_iter=100).fit(Xs, species)
out["nca_matrix"], out["nca_matrix_iter"] = nca.components_, nca.n_iter_
out["nca_matrix_transform"] = nca.transform(q)
cs = (cars - cars.mean(0)) / cars.std(0)
cyl = mtcars[:, 1]
nca = NeighborhoodComponentsAnalysis(init="identity", tol=1e-8).fit(cs, cyl)
out["nca_cars"] = nca.components_

with open(FIX + "sklearn_compose.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow(["compose_" + name, i + 1, j + 1, repr(float(v))])
with open(FIX + "compose_feature_names.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "position", "feature"])
    for name, value in names.items():
        for i, v in enumerate(value):
            w.writerow([name, i + 1, v])
print(f"Written with scikit-learn {sklearn.__version__}, NumPy {np.__version__}")
