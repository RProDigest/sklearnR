"""Write the scikit-learn results for GaussianProcessClassifier, the cross
decomposition models (PLSCanonical, CCA, PLSSVD), OutputCodeClassifier and
the classifier and regressor chains.

Run from the package root:  python3 data-raw/sklearn_reference_meta_pls.py

Inputs are R's own iris and mtcars, exported to data-raw/reference-data.
Values land in tests/testthat/fixtures/sklearn_meta_pls.csv. Class
predictions are written as class numbers from 0; chain orders as scikit-learn
gives them (from 0).
"""
import csv

import numpy as np
import scipy.optimize
import sklearn
from sklearn import cross_decomposition as cd
from sklearn import discriminant_analysis, linear_model, multiclass, multioutput
from sklearn import naive_bayes
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF

DATA = "data-raw/reference-data/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
species = np.repeat(["setosa", "versicolor", "virginica"], 50)
code = np.repeat([0, 1, 2], 50)
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
cols = ["mpg", "cyl", "disp", "hp", "drat", "wt", "qsec", "vs", "am", "gear",
        "carb"]
car = {c: mtcars[:, i] for i, c in enumerate(cols)}
two = slice(50, 150)
query = iris[::7] + 0.013
query_two = iris[50::7] + 0.013
out = {}
P = "meta_pls_"


def tight(obj_func, initial_theta, bounds):
    res = scipy.optimize.minimize(obj_func, initial_theta, method="L-BFGS-B",
                                  jac=True, bounds=bounds,
                                  options=dict(ftol=1e-15, gtol=1e-10,
                                               maxiter=100000))
    return res.x, res.fun


def thetas(m):
    if len(m.classes_) == 2:
        return m.base_estimator_.kernel_.theta
    return np.array([e.kernel_.theta for e in m.base_estimator_.estimators_])


# Gaussian process classification
kernel = 1.0 * RBF(1.0)
for name, X, y, q in [("gpc2", iris[two], species[two], query_two),
                      ("gpc3", iris, species, query)]:
    for opt_name, opt in [("default", "fmin_l_bfgs_b"), ("tight", tight),
                          ("fixed", None)]:
        m = GaussianProcessClassifier(kernel, optimizer=opt).fit(X, y)
        key = P + name + "_" + opt_name
        out[key + "_theta"] = thetas(m)
        out[key + "_lml"] = m.log_marginal_likelihood_value_
        out[key + "_proba"] = m.predict_proba(q)
        out[key + "_predict"] = [list(m.classes_).index(p) for p in m.predict(q)]
m = GaussianProcessClassifier(kernel, multi_class="one_vs_one").fit(iris, species)
out[P + "gpc_ovo_theta"] = thetas(m)
out[P + "gpc_ovo_lml"] = m.log_marginal_likelihood_value_
out[P + "gpc_ovo_predict"] = [list(m.classes_).index(p) for p in m.predict(iris)]
m = GaussianProcessClassifier(kernel, n_restarts_optimizer=2,
                              random_state=0).fit(iris[two], species[two])
out[P + "gpc_restart_theta"] = thetas(m)
out[P + "gpc_restart_lml"] = m.log_marginal_likelihood_value_
m = GaussianProcessClassifier(1.0 * RBF([1.0, 1.0, 1.0, 1.0]),
                              optimizer=tight).fit(iris[two], species[two])
out[P + "gpc_ard_theta"] = thetas(m)
out[P + "gpc_ard_lml"] = m.log_marginal_likelihood_value_
out[P + "gpc_ard_proba"] = m.predict_proba(query_two)
m = GaussianProcessClassifier(kernel, optimizer=None).fit(iris[two], species[two])
mean, var = m.latent_mean_and_variance(query_two)
out[P + "gpc_latent_mean"], out[P + "gpc_latent_var"] = mean, var
out[P + "gpc_lml_at"] = m.log_marginal_likelihood(np.log([2.0, 0.5]))
m = GaussianProcessClassifier(kernel, optimizer=None).fit(iris, species)
out[P + "gpc3_lml_at"] = m.log_marginal_likelihood(np.log([2.0, 0.5]))

# Cross decomposition
X = np.c_[car["disp"], car["hp"], car["drat"], car["wt"]]
Y = np.c_[car["mpg"], car["qsec"], car["carb"]]
models = {
    "plsca": cd.PLSCanonical(n_components=2),
    "plsca_svd": cd.PLSCanonical(n_components=3, algorithm="svd"),
    "plsca_raw": cd.PLSCanonical(n_components=2, scale=False, tol=1e-12),
    "cca": cd.CCA(n_components=2, tol=1e-12, max_iter=5000),
}
for name, m in models.items():
    m.fit(X, Y)
    key = P + name + "_"
    for attr in ["x_weights_", "y_weights_", "x_loadings_", "y_loadings_",
                 "x_rotations_", "y_rotations_", "coef_", "intercept_"]:
        out[key + attr.rstrip("_")] = getattr(m, attr)
    xs, ys = m.transform(X, Y)
    out[key + "xscores"], out[key + "yscores"] = xs, ys
    Xr, Yr = m.inverse_transform(xs, ys)
    out[key + "xinverse"], out[key + "yinverse"] = Xr, Yr
    out[key + "predict"] = m.predict(X)
    out[key + "score"] = m.score(X, Y)
    if name != "plsca_svd":
        out[key + "n_iter"] = m.n_iter_
m = cd.CCA(n_components=1).fit(X, car["mpg"])
out[P + "cca1_xweights"], out[P + "cca1_predict"] = m.x_weights_, m.predict(X)
m = cd.PLSSVD(n_components=3).fit(X, Y)
out[P + "plssvd_x_weights"], out[P + "plssvd_y_weights"] = m.x_weights_, m.y_weights_
xs, ys = m.transform(X, Y)
out[P + "plssvd_xscores"], out[P + "plssvd_yscores"] = xs, ys
m = cd.PLSSVD(n_components=2, scale=False).fit(X, Y)
out[P + "plssvd_raw_xscores"] = m.transform(X)

# Output codes: integer seeds give NumPy's code book
lda = discriminant_analysis.LinearDiscriminantAnalysis()
for seed in [0, 42]:
    m = multiclass.OutputCodeClassifier(lda, code_size=2,
                                        random_state=seed).fit(iris, species)
    out[P + f"ecoc_book_{seed}"] = m.code_book_
    out[P + f"ecoc_predict_{seed}"] = [list(m.classes_).index(p)
                                       for p in m.predict(iris)]
m = multiclass.OutputCodeClassifier(naive_bayes.GaussianNB(), code_size=3,
                                    random_state=1).fit(iris, species)
out[P + "ecoc_nb_book"] = m.code_book_
out[P + "ecoc_nb_predict"] = [list(m.classes_).index(p) for p in m.predict(iris)]
scores = [multiclass.OutputCodeClassifier(lda, code_size=1.5, random_state=s)
          .fit(iris, species).score(iris, species) for s in range(50)]
out[P + "ecoc_mean_score"] = np.mean(scores)

# Chains
Xc = np.c_[car["mpg"], car["disp"], car["hp"], car["wt"]]
Xc = (Xc - Xc.mean(0)) / Xc.std(0)
Yc = np.c_[car["vs"], car["am"], (car["gear"] > 3).astype(float)]
logit = linear_model.LogisticRegression(solver="newton-cholesky", tol=1e-12,
                                        max_iter=1000)
for name, kw in {"default": {}, "order": dict(order=[2, 0, 1]),
                 "proba": dict(order=[1, 2, 0], chain_method="predict_proba"),
                 "cv": dict(cv=3),
                 "cv_proba": dict(cv=3, chain_method="predict_proba"),
                 "random": dict(order="random", random_state=3)}.items():
    m = multioutput.ClassifierChain(logit, **kw).fit(Xc, Yc)
    out[P + "cchain_" + name + "_proba"] = m.predict_proba(Xc)
    out[P + "cchain_" + name + "_predict"] = m.predict(Xc)
    out[P + "cchain_" + name + "_order"] = m.order_
Xr = np.c_[car["wt"], car["hp"]]
Yr = np.c_[car["mpg"], car["qsec"], car["drat"]]
for name, kw in {"default": {}, "order": dict(order=[2, 0, 1]),
                 "cv": dict(order=[1, 2, 0], cv=3)}.items():
    m = multioutput.RegressorChain(linear_model.LinearRegression(), **kw).fit(
        Xr, Yr)
    out[P + "rchain_" + name + "_predict"] = m.predict(Xr)
    out[P + "rchain_" + name + "_coef_last"] = m.estimators_[-1].coef_

with open("tests/testthat/fixtures/sklearn_meta_pls.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow([name, i + 1, j + 1, repr(float(v))])
print(f"scikit-learn {sklearn.__version__}, NumPy {np.__version__}")
