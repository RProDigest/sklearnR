"""Write the scikit-learn results for OPTICS, HDBSCAN, Birch, the Gaussian
mixtures and the spectral biclustering models.

Run from the package root:  python3 data-raw/sklearn_reference_cluster_mixture.py

Inputs are R's own iris and mtcars, exported to data-raw/reference-data, and
two planted bicluster data sets made here with make_biclusters and
make_checkerboard and saved to tests/testthat/fixtures/cluster_mixture_*.csv.
Values land in tests/testthat/fixtures/sklearn_cluster_mixture.csv. Labels and
row indices are written as scikit-learn gives them (from 0); infinite
distances are written as -1.
"""
import csv

import numpy as np
from sklearn import cluster, mixture
from sklearn.cluster._hdbscan import hdbscan as hdbscan_module
from sklearn.datasets import make_biclusters, make_checkerboard
from sklearn.metrics import consensus_score

DATA = "data-raw/reference-data/"
FIX = "tests/testthat/fixtures/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
species = np.repeat([0, 1, 2], 50)
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
cars = mtcars[:, 1:]
scaled = (cars - cars.mean(0)) / cars.std(0)
query = iris[::7] + 0.013
out = {}


def put(name, value):
    out["cluster_mixture_" + name] = value


def finite(x):
    x = np.asarray(x, dtype=float).copy()
    x[np.isinf(x)] = -1
    return x


def stack(a):
    """(k, d, d) arrays as a (k * d, d) matrix"""
    a = np.asarray(a)
    return a.reshape(-1, a.shape[-1]) if a.ndim == 3 else a


# OPTICS ---------------------------------------------------------------------
cases = {
    "optics_iris": (iris, dict()),
    "optics_xi": (scaled, dict(min_samples=3, xi=0.1, min_cluster_size=0.1,
                               predecessor_correction=False)),
    "optics_dbscan": (scaled, dict(min_samples=3, max_eps=3,
                                   cluster_method="dbscan", eps=1.5)),
    "optics_manhattan": (iris, dict(min_samples=8, metric="minkowski", p=1,
                                    max_eps=2)),
    "optics_frac": (iris, dict(min_samples=0.05, xi=0.02)),
}
for name, (X, args) in cases.items():
    m = cluster.OPTICS(**args).fit(X)
    put(name + "_labels", m.labels_)
    put(name + "_reach", finite(m.reachability_))
    put(name + "_core", finite(m.core_distances_))
    put(name + "_ordering", m.ordering_)
    put(name + "_predecessor", m.predecessor_)
    if hasattr(m, "cluster_hierarchy_"):
        put(name + "_hierarchy", m.cluster_hierarchy_)

# HDBSCAN --------------------------------------------------------------------
cases = {
    "hdbscan_iris": (iris, dict()),
    "hdbscan_leaf": (iris, dict(min_cluster_size=10,
                                cluster_selection_method="leaf")),
    "hdbscan_cars": (scaled, dict(min_cluster_size=3, min_samples=2)),
    "hdbscan_single": (scaled, dict(min_cluster_size=4,
                                    allow_single_cluster=True)),
    "hdbscan_eps": (iris, dict(min_cluster_size=5,
                               cluster_selection_epsilon=0.5)),
    "hdbscan_epsleaf": (iris, dict(min_cluster_size=6,
                                   cluster_selection_epsilon=0.4,
                                   cluster_selection_method="leaf")),
    "hdbscan_max": (scaled, dict(min_cluster_size=2, max_cluster_size=5)),
    "hdbscan_alpha": (iris, dict(alpha=1.5, min_samples=3)),
    "hdbscan_brute": (iris, dict(alpha=1.5, min_samples=3, algorithm="brute")),
    "hdbscan_manhattan": (scaled, dict(min_cluster_size=3, metric="manhattan")),
    "hdbscan_cosine": (scaled, dict(min_cluster_size=3, metric="cosine")),
    "hdbscan_minkowski": (iris, dict(metric="minkowski",
                                     metric_params={"p": 3})),
}
# NumPy's default argsort orders tied edge weights in a way that depends on
# the processor; every case here gives the same result with a stable sort
# (as sklearnR uses), so the reference values do not depend on the machine.
process_mst = hdbscan_module._process_mst


def stable_process_mst(mst):
    mst = mst[np.argsort(mst["distance"], kind="stable")]
    return hdbscan_module.make_single_linkage(mst)


for name, (X, args) in cases.items():
    m = cluster.HDBSCAN(**args).fit(X)
    hdbscan_module._process_mst = stable_process_mst
    st = cluster.HDBSCAN(**args).fit(X)
    hdbscan_module._process_mst = process_mst
    assert (m.labels_ == st.labels_).all(), name
    assert (m.probabilities_ == st.probabilities_).all(), name
    put(name + "_labels", m.labels_)
    put(name + "_prob", m.probabilities_)
m = cluster.HDBSCAN(store_centers="both").fit(iris)
put("hdbscan_centroids", m.centroids_)
put("hdbscan_medoids", m.medoids_)
put("hdbscan_cut", m.dbscan_clustering(0.5, min_cluster_size=5))
gappy = iris.copy()
gappy[[3, 40], 1] = np.nan
gappy[100, 2] = np.inf
m = cluster.HDBSCAN().fit(gappy)
put("hdbscan_gappy_labels", m.labels_)
put("hdbscan_gappy_prob", np.nan_to_num(m.probabilities_, nan=-1))
put("hdbscan_gappy_cut", m.dbscan_clustering(0.5))

# Birch ----------------------------------------------------------------------
m = cluster.Birch().fit(iris)
put("birch_centres", m.subcluster_centers_)
put("birch_sublabels", m.subcluster_labels_)
put("birch_labels", m.labels_)
put("birch_predict", m.predict(query))
put("birch_transform", m.transform(query))
m = cluster.Birch(threshold=15, branching_factor=3, n_clusters=None).fit(cars)
put("birch_split_centres", m.subcluster_centers_)
put("birch_split_labels", m.labels_)
m = cluster.Birch(threshold=0.3, branching_factor=4, n_clusters=5).fit(iris)
put("birch_deep_centres", m.subcluster_centers_)
put("birch_deep_labels", m.labels_)
m = cluster.Birch(threshold=0.4, branching_factor=5)
for rows in np.array_split(np.arange(150), 3):
    m.partial_fit(iris[rows])
put("birch_partial_centres", m.subcluster_centers_)
put("birch_partial_labels", m.labels_)
m.set_params(n_clusters=4)
m.partial_fit()
put("birch_partial_sublabels", m.subcluster_labels_)

# Gaussian mixtures ----------------------------------------------------------
# The Bayesian bound is a sum over rows (some hundreds here) and creeps up
# slowly, so a tolerance far above rounding error keeps the stopping
# iteration the same in both languages.
tight = dict(tol=1e-10, max_iter=1000)
bayes_tight = dict(tol=1e-6, max_iter=1000)
onehot = np.eye(3)[species]
means0 = iris[[0, 50, 100]]
weights0 = np.array([0.3, 0.3, 0.4])


def precisions0(kind):
    cov = np.cov(iris.T) / 4
    return {"full": np.array([np.linalg.inv(cov)] * 3),
            "tied": np.linalg.inv(cov),
            "diag": np.tile(1 / np.diag(cov), (3, 1)),
            "spherical": np.repeat(1 / np.diag(cov).mean(), 3)}[kind]


class FixedStart:
    """Start EM from given responsibilities, as R's init_params = matrix"""

    def _initialize_parameters(self, X, random_state, xp=None):
        self._initialize(X, onehot)


class FixedGMM(FixedStart, mixture.GaussianMixture):
    pass


class FixedBGMM(FixedStart, mixture.BayesianGaussianMixture):
    pass


def put_gmm(name, m, X):
    put(name + "_weights", m.weights_)
    put(name + "_means", m.means_)
    put(name + "_cov", stack(m.covariances_))
    put(name + "_prec", stack(m.precisions_))
    put(name + "_chol", stack(m.precisions_cholesky_))
    # a tied Bayesian mixture reports its bound as a length-one array
    put(name + "_info", [m.converged_, m.n_iter_,
                          np.ravel(m.lower_bound_)[0]])
    put(name + "_proba", m.predict_proba(X[::5]))
    put(name + "_score_samples", m.score_samples(X[::5]))
    put(name + "_predict", m.predict(X))


for kind in ["full", "tied", "diag", "spherical"]:
    m = mixture.GaussianMixture(3, covariance_type=kind, weights_init=weights0,
                                means_init=means0,
                                precisions_init=precisions0(kind),
                                **tight).fit(iris)
    put_gmm("gmm_" + kind, m, iris)
    put("gmm_" + kind + "_ic", [m.score(iris), m.aic(iris), m.bic(iris)])
    put("gmm_" + kind + "_bounds", m.lower_bounds_)
    m = FixedGMM(3, covariance_type=kind, **tight).fit(iris)
    put_gmm("gmm_resp_" + kind, m, iris)
m = mixture.GaussianMixture(2, covariance_type="diag", reg_covar=0.1,
                            means_init=scaled[[0, 1]],
                            weights_init=[0.5, 0.5],
                            precisions_init=np.ones((2, 10)),
                            max_iter=4, tol=0, warm_start=True)
m.fit(scaled)
m.fit(scaled)
put_gmm("gmm_warm", m, scaled)
for init in ["kmeans", "k-means++", "random", "random_from_data"]:
    m = mixture.GaussianMixture(3, init_params=init, n_init=5,
                                random_state=0).fit(iris)
    put("gmm_lb_" + init.replace("-", "").replace("++", "pp"), m.lower_bound_)

for prior in ["dirichlet_process", "dirichlet_distribution"]:
    for kind in ["full", "tied", "diag", "spherical"]:
        name = "bgmm_" + prior[10:] + "_" + kind
        m = FixedBGMM(n_components=3, covariance_type=kind,
                      weight_concentration_prior_type=prior,
                      **bayes_tight).fit(iris)
        put_gmm(name, m, iris)
        wc = m.weight_concentration_
        put(name + "_wc", np.vstack(wc) if isinstance(wc, tuple) else wc)
        put(name + "_meanprec", m.mean_precision_)
        put(name + "_dof", np.atleast_1d(m.degrees_of_freedom_))
        put(name + "_cov_prior", np.atleast_1d(m.covariance_prior_))
priors = dict(weight_concentration_prior=0.5, mean_precision_prior=0.2,
              mean_prior=iris.mean(0) + 0.1, degrees_of_freedom_prior=6,
              reg_covar=1e-4)
for kind, cp in [("full", np.eye(4) * 0.3), ("diag", np.full(4, 0.3)),
                 ("spherical", 0.3), ("tied", np.eye(4) * 0.3)]:
    m = FixedBGMM(n_components=3, covariance_type=kind, covariance_prior=cp,
                  **priors, **bayes_tight).fit(iris)
    put_gmm("bgmm_prior_" + kind, m, iris)
m = mixture.BayesianGaussianMixture(n_components=6, n_init=3,
                                    random_state=0, max_iter=500).fit(iris)
put("bgmm_lb_kmeans", m.lower_bound_)
put("bgmm_weights_kmeans", np.sort(m.weights_)[::-1])

# Spectral biclustering ------------------------------------------------------
rng = np.random.RandomState(0)
data, rows, cols = make_biclusters((150, 100), 4, noise=5, shuffle=False,
                                   random_state=0)
r, c = rng.permutation(150), rng.permutation(100)
data, rows, cols = data[r][:, c].round(4), rows[:, r], cols[:, c]
np.savetxt(FIX + "cluster_mixture_biclusters.csv", data, delimiter=",",
           fmt="%.4f")
np.savetxt(FIX + "cluster_mixture_biclusters_rows.csv", rows, delimiter=",",
           fmt="%d")
np.savetxt(FIX + "cluster_mixture_biclusters_cols.csv", cols, delimiter=",",
           fmt="%d")
m = cluster.SpectralCoclustering(4, random_state=0).fit(data)
put("cocluster_consensus", consensus_score(m.biclusters_, (rows, cols)))

data, rows, cols = make_checkerboard((120, 90), (4, 3), noise=10,
                                     shuffle=False, random_state=0)
r, c = rng.permutation(120), rng.permutation(90)
data, rows, cols = data[r][:, c].round(4), rows[:, r], cols[:, c]
np.savetxt(FIX + "cluster_mixture_checkerboard.csv", data, delimiter=",",
           fmt="%.4f")
np.savetxt(FIX + "cluster_mixture_checkerboard_rows.csv", rows, delimiter=",",
           fmt="%d")
np.savetxt(FIX + "cluster_mixture_checkerboard_cols.csv", cols, delimiter=",",
           fmt="%d")
for method in ["bistochastic", "scale", "log"]:
    m = cluster.SpectralBiclustering((4, 3), method=method,
                                     random_state=0).fit(data)
    put("bicluster_consensus_" + method,
        consensus_score(m.biclusters_, (rows, cols)))

with open(FIX + "sklearn_cluster_mixture.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow([name, i + 1, j + 1, repr(float(v))])
