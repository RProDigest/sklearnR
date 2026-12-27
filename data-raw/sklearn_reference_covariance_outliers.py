"""Write the scikit-learn results for covariance estimation, outlier detection,
kernel density and the restricted Boltzmann machine (sklearnR 0.5.0).

Run from the package root:
    python3 data-raw/sklearn_reference_covariance_outliers.py

Inputs are R's own iris and mtcars (data-raw/reference-data) and two data sets
this script makes and saves next to its results:
tests/testthat/fixtures/covariance_outliers_blobs.csv (a correlated Gaussian
cloud with planted outliers, more rows in _blobs_big.csv) and
covariance_outliers_digits.csv (handwritten digits scaled to [0, 1]).
Values land in tests/testthat/fixtures/sklearn_covariance_outliers.csv.
"""
import csv

import numpy as np
import sklearn
from sklearn import covariance, datasets, ensemble, metrics, neighbors
from sklearn.neural_network import BernoulliRBM

DATA = "data-raw/reference-data/"
FIX = "tests/testthat/fixtures/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
cars = mtcars[:, 1:]
scaled = (cars - cars.mean(0)) / cars.std(0)
query = iris[::7] + 0.013
out = {}
P = "covariance_outliers_"


def save_data(name, X, header):
    with open(FIX + P + name + ".csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for row in X:
            w.writerow([repr(float(v)) for v in row])


# Input data -------------------------------------------------------------------
rng = np.random.RandomState(7)
A = np.array([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [-0.3, 0.4, 0.5]])
inliers = rng.normal(size=(150, 3)) @ A.T
outliers = rng.uniform(-6, 6, size=(10, 3))
outliers += 3 * np.sign(outliers)
blobs = np.round(np.vstack([inliers, outliers]), 6)
is_outlier = np.r_[np.zeros(150), np.ones(10)]
save_data("blobs", np.column_stack([blobs, is_outlier]),
          ["x1", "x2", "x3", "outlier"])
big = np.round(np.vstack([rng.normal(size=(570, 3)) @ A.T,
                          rng.uniform(4, 8, size=(30, 3))]), 6)
save_data("blobs_big", big, ["x1", "x2", "x3"])
digits = datasets.load_digits().data[:250] / 16
save_data("digits", digits, ["p%d" % j for j in range(64)])

# NumPy's legacy stream, which sklearnR reproduces for seeded draws
r = np.random.RandomState(42)
out[P + "rng_uniform"] = r.uniform(size=5)
out[P + "rng_normal"] = r.normal(size=5)
out[P + "rng_permutation"] = r.permutation(12)
out[P + "rng_randint"] = r.randint(0, 7, 6)

# Covariance -------------------------------------------------------------------
m = covariance.EmpiricalCovariance().fit(iris)
out[P + "emp_cov"], out[P + "emp_prec"] = m.covariance_, m.precision_
out[P + "emp_maha"] = m.mahalanobis(query)
out[P + "emp_error_frob"] = m.error_norm(np.eye(4))
out[P + "emp_error_spec"] = m.error_norm(np.eye(4), norm="spectral",
                                         scaling=False, squared=False)
m = covariance.EmpiricalCovariance().fit(iris[:100])
out[P + "emp_score"] = m.score(iris[100:])
m = covariance.EmpiricalCovariance(assume_centered=True).fit(iris)
out[P + "emp_centred_cov"] = m.covariance_
m = covariance.ShrunkCovariance(shrinkage=0.3).fit(scaled)
out[P + "shrunk_cov"], out[P + "shrunk_score"] = m.covariance_, m.score(scaled)
for name, model in {"lw": covariance.LedoitWolf(),
                    "oas": covariance.OAS()}.items():
    m = model.fit(scaled[:, :6] + cars[:, :6])
    out[P + name + "_cov"], out[P + name + "_shrinkage"] = (m.covariance_,
                                                           m.shrinkage_)
    out[P + name + "_prec"] = m.precision_
    m = model.fit(iris)
    out[P + name + "_iris_shrinkage"] = m.shrinkage_
    out[P + name + "_iris_maha"] = m.mahalanobis(query)
    out[P + name + "_iris_score"] = m.score(query)
    model.set_params(assume_centered=True)
    out[P + name + "_centred_cov"] = model.fit(iris).covariance_
    out[P + name + "_one_cov"] = model.fit(iris[:, [2]]).covariance_
    model.set_params(assume_centered=False)
    out[P + name + "_one"] = model.fit(iris[:, [2]]).covariance_
out[P + "fun_emp"] = covariance.empirical_covariance(cars[:, :5])
out[P + "fun_shrunk"] = covariance.shrunk_covariance(
    covariance.empirical_covariance(cars[:, :5]), 0.2)
c, s = covariance.ledoit_wolf(cars[:, :5])
out[P + "fun_lw"], out[P + "fun_lw_shrinkage"] = c, s
c, s = covariance.oas(cars[:, :5])
out[P + "fun_oas"], out[P + "fun_oas_shrinkage"] = c, s

# Graphical lasso
tight = dict(tol=1e-12, enet_tol=1e-12, max_iter=1000)
for name, kw, X in [("gl", dict(alpha=0.2), scaled),
                    ("gl_large", dict(alpha=0.5), scaled),
                    ("gl_tight", dict(alpha=0.3, **tight), scaled),
                    ("gl_tight_iris", dict(alpha=0.05, **tight), iris)]:
    m = covariance.GraphicalLasso(**kw).fit(X)
    out[P + name + "_cov"], out[P + name + "_prec"] = (m.covariance_,
                                                     m.precision_)
    out[P + name + "_n_iter"] = m.n_iter_
    out[P + name + "_costs"] = np.asarray(m.costs_)
m = covariance.GraphicalLasso(alpha=0.3, covariance="precomputed").fit(
    np.corrcoef(iris.T))
out[P + "gl_pre_prec"] = m.precision_
m = covariance.GraphicalLasso(alpha=0).fit(iris)
out[P + "gl_zero_prec"] = m.precision_
m = covariance.GraphicalLasso(alpha=0.1).fit(iris)
out[P + "gl_iris_prec"], out[P + "gl_iris_score"] = m.precision_, m.score(query)
m = covariance.GraphicalLassoCV().fit(scaled)
out[P + "glcv_alpha"] = m.alpha_
out[P + "glcv_alphas"] = m.cv_results_["alphas"]
out[P + "glcv_mean"] = m.cv_results_["mean_test_score"]
out[P + "glcv_std"] = m.cv_results_["std_test_score"]
out[P + "glcv_split0"] = m.cv_results_["split0_test_score"]
out[P + "glcv_prec"] = m.precision_
m = covariance.GraphicalLassoCV(alphas=[0.02, 0.1, 0.3, 0.6], cv=3).fit(iris)
out[P + "glcv_grid_alpha"] = m.alpha_
out[P + "glcv_grid_mean"] = m.cv_results_["mean_test_score"]
out[P + "glcv_grid_cov"] = m.covariance_

# Minimum covariance determinant
for name, X in {"blobs": blobs, "cars": scaled[:, :4], "one": blobs[:, [1]],
                "big": big}.items():
    m = covariance.MinCovDet(random_state=0).fit(X)
    out[P + "mcd_" + name + "_raw_location"] = m.raw_location_
    out[P + "mcd_" + name + "_raw_cov"] = m.raw_covariance_
    out[P + "mcd_" + name + "_location"] = m.location_
    out[P + "mcd_" + name + "_cov"] = m.covariance_
    if name != "big":
        out[P + "mcd_" + name + "_raw_support"] = m.raw_support_
        out[P + "mcd_" + name + "_support"] = m.support_
        out[P + "mcd_" + name + "_dist"] = m.dist_
for seed in range(5):
    m = covariance.MinCovDet(random_state=seed).fit(blobs)
    out[P + "mcd_seed%d_location" % seed] = m.location_
m = covariance.MinCovDet(random_state=1, support_fraction=0.8,
                         assume_centered=True).fit(blobs)
out[P + "mcd_centred_cov"], out[P + "mcd_centred_dist"] = (m.covariance_,
                                                         m.dist_)
m = covariance.EllipticEnvelope(contamination=0.05, random_state=0).fit(blobs)
out[P + "ee_offset"] = m.offset_
out[P + "ee_decision"] = m.decision_function(blobs)
out[P + "ee_predict"] = m.predict(blobs)
out[P + "ee_score"] = m.score(blobs, 1 - 2 * is_outlier)

# Isolation forest (random: quality only) ---------------------------------------
# The planted outliers pulled towards the cloud, so the ranking is imperfect
mild = blobs.copy()
mild[150:] *= 0.35
for name, kw in {"": {}, "_sub": dict(max_samples=64, max_features=2,
                                      bootstrap=True)}.items():
    auc = [metrics.roc_auc_score(is_outlier, -ensemble.IsolationForest(
        random_state=seed, **kw).fit(mild).score_samples(mild))
        for seed in range(10)]
    out[P + "iforest_auc" + name] = np.mean(auc)
m = ensemble.IsolationForest(random_state=0, contamination=0.05).fit(blobs)
out[P + "iforest_flagged"] = np.sum(m.predict(blobs) == -1)
out[P + "iforest_mean_score"] = np.mean(
    [ensemble.IsolationForest(random_state=s).fit(blobs).score_samples(blobs)
     .mean() for s in range(10)])
out[P + "iforest_c"] = ensemble._iforest._average_path_length(
    [1, 2, 3, 10, 256])

# Local outlier factor ----------------------------------------------------------
m = neighbors.LocalOutlierFactor().fit(blobs)
out[P + "lof_nof"], out[P + "lof_offset"] = m.negative_outlier_factor_, m.offset_
m = neighbors.LocalOutlierFactor(n_neighbors=10, contamination=0.05)
out[P + "lof_predict"] = m.fit_predict(blobs)
out[P + "lof_cont_offset"] = m.offset_
m = neighbors.LocalOutlierFactor(n_neighbors=15, p=1).fit(blobs)
out[P + "lof_p1_nof"] = m.negative_outlier_factor_
m = neighbors.LocalOutlierFactor(n_neighbors=8, p=3).fit(scaled)
out[P + "lof_p3_nof"] = m.negative_outlier_factor_
new = blobs[::9] * 1.1 + 0.05
m = neighbors.LocalOutlierFactor(novelty=True, contamination=0.1).fit(blobs)
out[P + "lof_novel_score"] = m.score_samples(new)
out[P + "lof_novel_decision"] = m.decision_function(new)
out[P + "lof_novel_predict"] = m.predict(new)

# Kernel density ----------------------------------------------------------------
for kernel in ["gaussian", "tophat", "epanechnikov", "exponential", "linear",
               "cosine"]:
    m = neighbors.KernelDensity(kernel=kernel, bandwidth=0.6).fit(iris)
    out[P + "kde_" + kernel] = m.score_samples(query)
    m = neighbors.KernelDensity(kernel=kernel, bandwidth=1.3).fit(blobs)
    out[P + "kde_blobs_" + kernel] = m.score_samples(blobs[::11])
m = neighbors.KernelDensity(bandwidth="scott").fit(iris)
out[P + "kde_scott"], out[P + "kde_scott_score"] = m.bandwidth_, m.score(query)
m = neighbors.KernelDensity(bandwidth="silverman").fit(scaled)
out[P + "kde_silverman"] = m.bandwidth_
out[P + "kde_silverman_samples"] = m.score_samples(scaled)
m = neighbors.KernelDensity(bandwidth=0.8, metric="manhattan").fit(iris)
out[P + "kde_manhattan"] = m.score_samples(query)
m = neighbors.KernelDensity(bandwidth=0.8, metric="chebyshev",
                            kernel="epanechnikov").fit(iris)
out[P + "kde_chebyshev"] = m.score_samples(query)
m = neighbors.KernelDensity(bandwidth=0.4).fit(iris)
out[P + "kde_sample_gaussian"] = m.sample(6, random_state=0)
m = neighbors.KernelDensity(bandwidth=0.4, kernel="tophat").fit(iris)
out[P + "kde_sample_tophat"] = m.sample(6, random_state=3)

# Restricted Boltzmann machine ---------------------------------------------------
m = BernoulliRBM(n_components=16, learning_rate=0.05, batch_size=12, n_iter=5,
                 random_state=0).fit(digits)
out[P + "rbm_components"] = m.components_
out[P + "rbm_hidden"] = m.intercept_hidden_
out[P + "rbm_visible"] = m.intercept_visible_
out[P + "rbm_h_samples"] = m.h_samples_
out[P + "rbm_transform"] = m.transform(digits[:5])
out[P + "rbm_score"] = m.score_samples(digits[:20])
out[P + "rbm_gibbs"] = m.gibbs(digits[:3]).astype(float)
out[P + "rbm_pl"] = [BernoulliRBM(n_components=16, learning_rate=0.05,
                                  batch_size=12, n_iter=k, random_state=0)
                     .fit(digits).score_samples(digits).mean()
                     for k in (1, 5, 20)]
m = BernoulliRBM(n_components=8, random_state=1)
m.partial_fit(digits[:40]).partial_fit(digits[40:70])
out[P + "rbm_partial_components"] = m.components_
out[P + "rbm_partial_visible"] = m.intercept_visible_

with open(FIX + "sklearn_covariance_outliers.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow([name, i + 1, j + 1, repr(float(v))])
print("scikit-learn", sklearn.__version__, "NumPy", np.__version__)
