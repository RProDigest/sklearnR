"""Write the scikit-learn results for the manifold learners in sklearnR.

Run from the package root:  python data-raw/sklearn_reference_manifold.py

Made with scikit-learn 1.10.0 and NumPy 2.5.3. The script also writes its
input data: a noisy S-curve from sklearn.datasets.make_s_curve (100 rows) and
eight further S-curve points for $transform(), saved under
tests/testthat/fixtures/manifold_*.csv. mtcars and iris come from
data-raw/reference-data. Values land in
tests/testthat/fixtures/sklearn_manifold.csv.
"""
import csv
import warnings

import numpy as np
from sklearn import manifold
from sklearn.datasets import make_s_curve
from sklearn.manifold import _t_sne
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.neighbors import NearestNeighbors

DATA = "data-raw/reference-data/"
FIXTURES = "tests/testthat/fixtures/"
curve, _ = make_s_curve(100, noise=0.05, random_state=0)
fresh, _ = make_s_curve(8, noise=0.05, random_state=1)
for name, value in {"scurve": curve, "scurve_new": fresh}.items():
    np.savetxt(FIXTURES + "manifold_" + name + ".csv", value, fmt="%.17g",
               delimiter=",", header="x,y,z", comments="")
curve = np.loadtxt(FIXTURES + "manifold_scurve.csv", delimiter=",", skiprows=1)
fresh = np.loadtxt(FIXTURES + "manifold_scurve_new.csv", delimiter=",",
                   skiprows=1)
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
cars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)[:, 1:]
scaled = (cars - cars.mean(0)) / cars.std(0)
out = {}

# Isomap
m = manifold.Isomap(n_neighbors=8, eigen_solver="dense").fit(curve)
out["manifold_isomap_embedding"] = m.embedding_
out["manifold_isomap_dist"] = m.dist_matrix_[:5]
out["manifold_isomap_eigenvalues"] = m.kernel_pca_.eigenvalues_
out["manifold_isomap_error"] = m.reconstruction_error()
out["manifold_isomap_transform"] = m.transform(fresh)
m = manifold.Isomap(n_neighbors=None, radius=0.9, n_components=3,
                    eigen_solver="dense").fit(curve)
out["manifold_isomap_radius"] = m.embedding_
out["manifold_isomap_radius_transform"] = m.transform(fresh)
m = manifold.Isomap(n_neighbors=6, p=1, eigen_solver="dense").fit(curve)
out["manifold_isomap_manhattan"] = m.embedding_
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    m = manifold.Isomap(n_neighbors=2, eigen_solver="dense").fit(scaled)
out["manifold_isomap_joined"] = m.embedding_
out["manifold_isomap_joined_dist"] = m.dist_matrix_

# Locally linear embedding
for method in ["standard", "hessian", "modified", "ltsa"]:
    m = manifold.LocallyLinearEmbedding(n_neighbors=10, method=method,
                                        eigen_solver="dense").fit(curve)
    out["manifold_lle_" + method] = m.embedding_
    out["manifold_lle_" + method + "_error"] = m.reconstruction_error_
    if method == "standard":
        out["manifold_lle_standard_transform"] = m.transform(fresh)
m = manifold.LocallyLinearEmbedding(n_neighbors=7, n_components=3, reg=0.01,
                                    eigen_solver="dense").fit(curve)
out["manifold_lle_reg"] = m.embedding_
out["manifold_lle_reg_error"] = m.reconstruction_error_

# Spectral embedding (ARPACK, scikit-learn's default solver)
m = manifold.SpectralEmbedding(random_state=0).fit(curve)
out["manifold_spectral_nn"] = m.embedding_
out["manifold_spectral_nn_affinity"] = m.affinity_matrix_.toarray()[:5]
m = manifold.SpectralEmbedding(n_components=3, n_neighbors=6,
                               random_state=0).fit(curve)
out["manifold_spectral_nn6"] = m.embedding_
m = manifold.SpectralEmbedding(affinity="rbf", gamma=0.5,
                               random_state=0).fit(curve)
out["manifold_spectral_rbf"] = m.embedding_
m = manifold.SpectralEmbedding(affinity="rbf", random_state=0).fit(scaled)
out["manifold_spectral_rbf_cars"] = m.embedding_

# Classical and SMACOF multidimensional scaling
m = manifold.ClassicalMDS().fit(iris)
out["manifold_cmds_iris"], out["manifold_cmds_iris_eig"] = (m.embedding_,
                                                            m.eigenvalues_)
manhattan = pairwise_distances(scaled, metric="manhattan")
m = manifold.ClassicalMDS(n_components=3, metric="precomputed").fit(manhattan)
out["manifold_cmds_cars"], out["manifold_cmds_cars_eig"] = (m.embedding_,
                                                            m.eigenvalues_)
for name, model in {
        "metric": manifold.MDS(),
        "nonmetric": manifold.MDS(metric_mds=False),
        "normalized": manifold.MDS(normalized_stress=True),
        "random": manifold.MDS(init="random", n_init=3, random_state=0),
        "random_nonmetric": manifold.MDS(init="random", metric_mds=False,
                                         n_init=2, random_state=7)}.items():
    m = model.fit(curve)
    out["manifold_mds_" + name] = m.embedding_
    out["manifold_mds_" + name + "_stress"] = m.stress_
    out["manifold_mds_" + name + "_iter"] = m.n_iter_
m = manifold.MDS().fit(curve, init=curve[:, [0, 2]])
out["manifold_mds_given"], out["manifold_mds_given_stress"] = (m.embedding_,
                                                               m.stress_)

# t-SNE: joint probabilities, objective and gradient at a fixed embedding
sq = pairwise_distances(curve, squared=True)
P = _t_sne._joint_probabilities(sq, 20, 0)
out["manifold_tsne_P"] = P
start = curve[:, [0, 2]] * 0.5
kl, grad = _t_sne._kl_divergence(start.ravel(), P, 1, 100, 2)
out["manifold_tsne_kl"], out["manifold_tsne_grad"] = kl, grad.reshape(100, 2)
knn = NearestNeighbors(n_neighbors=31).fit(curve)
graph = knn.kneighbors_graph(mode="distance")
graph.data **= 2
P_nn = _t_sne._joint_probabilities_nn(graph, 10, 0)
out["manifold_tsne_P_nn"] = P_nn.toarray()[:10]
kl, grad = _t_sne._kl_divergence_bh(start.ravel().astype(np.float32), P_nn, 1,
                                    100, 2, angle=0.0)
out["manifold_tsne_kl_nn"], out["manifold_tsne_grad_nn"] = (kl,
                                                            grad.reshape(100, 2))
for name, model in {
        "exact": manifold.TSNE(method="exact", perplexity=20, random_state=0),
        "bh": manifold.TSNE(perplexity=10, random_state=0),
        "random": manifold.TSNE(method="exact", perplexity=20, init="random",
                                random_state=0)}.items():
    emb = model.fit_transform(curve)
    out["manifold_tsne_" + name + "_kl"] = model.kl_divergence_
    out["manifold_tsne_" + name + "_iter"] = model.n_iter_
    out["manifold_tsne_" + name + "_trust"] = manifold.trustworthiness(
        curve, emb, n_neighbors=10)
out["manifold_tsne_lr"] = manifold.TSNE(method="exact", perplexity=20,
                                        random_state=0).fit(curve).learning_rate_

# Trustworthiness
iso = out["manifold_isomap_embedding"]
out["manifold_trust_5"] = manifold.trustworthiness(curve, iso)
out["manifold_trust_12"] = manifold.trustworthiness(curve, iso, n_neighbors=12)
out["manifold_trust_flat"] = manifold.trustworthiness(curve, curve[:, [0, 2]])
out["manifold_trust_manhattan"] = manifold.trustworthiness(
    curve, iso, metric="manhattan")

with open(FIXTURES + "sklearn_manifold.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow([name, i + 1, j + 1, repr(float(v))])
