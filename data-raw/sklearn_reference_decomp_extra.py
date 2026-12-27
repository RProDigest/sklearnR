"""Write the scikit-learn results for the extra decomposition models.

Run from the package root:  python3 data-raw/sklearn_reference_decomp_extra.py

Inputs are R's own iris and mtcars, exported to data-raw/reference-data, and a
small simulated count matrix written to
tests/testthat/fixtures/decomp_extra_counts.csv for the topic models. Values
land in tests/testthat/fixtures/sklearn_decomp_extra.csv. Written with
scikit-learn 1.10.0 and NumPy 2.5.3.
"""
import csv
import warnings

import numpy as np
from sklearn import decomposition as dec
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import rbf_kernel

warnings.simplefilter("ignore", ConvergenceWarning)

DATA = "data-raw/reference-data/"
FIXTURES = "tests/testthat/fixtures/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
cars = mtcars[:, 1:]
scaled = (cars - cars.mean(0)) / cars.std(0)
zflowers = (iris - iris.mean(0)) / iris.std(0)
query = iris[::7] + 0.013
centred = iris - iris.mean(0)
white = centred @ np.linalg.inv(np.linalg.cholesky(centred.T @ centred / 150)).T
out = {}


def put(name, value):
    out["decomp_extra_" + name] = value


def w_start(k):
    return np.eye(k) + 0.3 * np.arange(k * k).reshape(k, k) / k**2


# IncrementalPCA
m = dec.IncrementalPCA(n_components=2, batch_size=40).fit(iris)
for a in ["components_", "explained_variance_", "explained_variance_ratio_",
          "singular_values_", "mean_", "var_", "noise_variance_",
          "n_samples_seen_"]:
    put("ipca_" + a, getattr(m, a))
put("ipca_transform", m.transform(query))
m = dec.IncrementalPCA(n_components=3, whiten=True, batch_size=10).fit(cars)
put("ipca_white_components", m.components_)
put("ipca_white_variance", m.explained_variance_)
put("ipca_white_noise", m.noise_variance_)
Z = m.transform(cars[:5])
put("ipca_white_transform", Z)
put("ipca_white_inverse", m.inverse_transform(Z))
put("ipca_white_covariance", m.get_covariance())
put("ipca_white_precision", m.get_precision())
m = dec.IncrementalPCA(n_components=2)
m.partial_fit(iris[:60])
m.partial_fit(iris[60:])
put("ipca_partial_components", m.components_)
put("ipca_partial_variance", m.explained_variance_)
put("ipca_partial_var", m.var_)
put("ipca_partial_seen", m.n_samples_seen_)
put("ipca_default_variance", dec.IncrementalPCA().fit(cars).explained_variance_)

# KernelPCA
m = dec.KernelPCA(n_components=3, kernel="rbf", gamma=0.5,
                  fit_inverse_transform=True, alpha=0.1).fit(iris)
put("kpca_rbf_values", m.eigenvalues_)
put("kpca_rbf_vectors", m.eigenvectors_)
put("kpca_rbf_transform", m.transform(query))
put("kpca_rbf_inverse", m.inverse_transform(m.transform(query)))
put("kpca_rbf_fit_transform", m.fit_transform(iris)[:5])
m = dec.KernelPCA(n_components=4, kernel="poly", degree=2, gamma=0.1,
                  coef0=1).fit(scaled)
put("kpca_poly_values", m.eigenvalues_)
put("kpca_poly_transform", m.transform(scaled[:5]))
m = dec.KernelPCA(kernel="linear").fit(scaled)
put("kpca_linear_values", m.eigenvalues_)
m = dec.KernelPCA(n_components=2, kernel="cosine").fit(iris)
put("kpca_cosine_values", m.eigenvalues_)
put("kpca_cosine_transform", m.transform(query))
m = dec.KernelPCA(n_components=2, kernel="sigmoid", gamma=0.01,
                  coef0=0).fit(scaled)
put("kpca_sigmoid_values", m.eigenvalues_)
put("kpca_sigmoid_transform", m.transform(scaled[:5]))
m = dec.KernelPCA(n_components=2, kernel="precomputed").fit(
    rbf_kernel(iris, gamma=0.2))
put("kpca_pre_values", m.eigenvalues_)
put("kpca_pre_transform", m.transform(rbf_kernel(query, iris, gamma=0.2)))
m = dec.KernelPCA(n_components=6, remove_zero_eig=True).fit(iris)
put("kpca_nonzero_values", m.eigenvalues_)

# TruncatedSVD
m = dec.TruncatedSVD(n_components=3, algorithm="arpack")
Z = m.fit_transform(cars)
put("tsvd_components", m.components_)
put("tsvd_singular", m.singular_values_)
put("tsvd_variance", m.explained_variance_)
put("tsvd_ratio", m.explained_variance_ratio_)
put("tsvd_scores", Z[:5])
m = dec.TruncatedSVD(n_components=2, random_state=0).fit(cars)
put("tsvd_random_singular", m.singular_values_)

# FactorAnalysis
m = dec.FactorAnalysis(n_components=3, svd_method="lapack").fit(scaled)
put("fa_components", m.components_)
put("fa_noise", m.noise_variance_)
put("fa_loglike", m.loglike_)
put("fa_n_iter", m.n_iter_)
put("fa_transform", m.transform(scaled[:5]))
put("fa_score", m.score(scaled))
put("fa_covariance", m.get_covariance())
put("fa_precision", m.get_precision())
for rotation in ["varimax", "quartimax"]:
    m = dec.FactorAnalysis(n_components=2, svd_method="lapack",
                           rotation=rotation).fit(scaled)
    put("fa_" + rotation, m.components_)
m = dec.FactorAnalysis(n_components=3).fit(scaled)
put("fa_random_noise", m.noise_variance_)
put("fa_random_components", m.components_)

# FastICA
for name, args in {
        "ica_par": dict(n_components=2),
        "ica_def": dict(n_components=3, algorithm="deflation", fun="exp"),
        "ica_cube": dict(n_components=3, fun="cube",
                         whiten="arbitrary-variance", whiten_solver="eigh"),
        "ica_alpha": dict(n_components=3, fun_args={"alpha": 1.5}),
        "ica_nowhite": dict(whiten=False)}.items():
    k = args.get("n_components", 4)
    m = dec.FastICA(w_init=w_start(k), tol=1e-10, max_iter=2000, **args)
    S = m.fit_transform(white if name == "ica_nowhite" else iris)
    put(name + "_n_iter", m.n_iter_)
    put(name + "_components", m.components_)
    put(name + "_mixing", m.mixing_)
    put(name + "_sources", S[:5])
    if name != "ica_nowhite":
        put(name + "_mean", m.mean_)
        put(name + "_whitening", m.whitening_)
        put(name + "_transform", m.transform(query))

# NMF
for name, args in {
        "nmf_cd": dict(n_components=2, init="nndsvd", tol=1e-6, max_iter=2000),
        "nmf_cd_pen": dict(n_components=3, init="nndsvda", alpha_W=0.01,
                           l1_ratio=0.5, tol=1e-6, max_iter=2000),
        "nmf_mu": dict(n_components=2, init="nndsvda", solver="mu",
                       max_iter=300),
        "nmf_kl": dict(n_components=2, init="nndsvda", solver="mu",
                       beta_loss="kullback-leibler", max_iter=300),
        "nmf_is": dict(n_components=2, init="nndsvda", solver="mu",
                       beta_loss="itakura-saito", max_iter=300),
        "nmf_beta": dict(n_components=2, init="nndsvda", solver="mu",
                         beta_loss=1.5, alpha_W=0.001, alpha_H=0.002,
                         l1_ratio=0.3, max_iter=300)}.items():
    m = dec.NMF(**args)
    W = m.fit_transform(iris)
    put(name + "_components", m.components_)
    put(name + "_W", W[:5])
    put(name + "_err", m.reconstruction_err_)
    put(name + "_n_iter", m.n_iter_)
    put(name + "_transform", m.transform(query))
W0 = np.full((150, 2), 0.5) + np.arange(300).reshape(150, 2) / 1000
H0 = np.array([[1.0, 0.5, 2.0, 0.3], [0.2, 1.0, 0.1, 0.8]])
m = dec.NMF(n_components=2, init="custom", tol=1e-6, max_iter=2000)
put("nmf_custom_W", m.fit_transform(iris, W=W0.copy(), H=H0.copy())[:5])
put("nmf_custom_components", m.components_)
put("nmf_random_err", dec.NMF(n_components=2, init="random", random_state=0,
                              tol=1e-6, max_iter=2000).fit(iris).reconstruction_err_)
put("nmf_nndsvdar_err", dec.NMF(n_components=2, init="nndsvdar", random_state=0,
                                tol=1e-6, max_iter=2000).fit(iris).reconstruction_err_)
for name, args in {
        "mbnmf": dict(n_components=2, batch_size=32, max_iter=30),
        "mbnmf_kl": dict(n_components=2, batch_size=32, max_iter=30,
                         beta_loss="kullback-leibler"),
        "mbnmf_fresh": dict(n_components=2, batch_size=50, max_iter=20,
                            fresh_restarts=True)}.items():
    m = dec.MiniBatchNMF(**args)
    W = m.fit_transform(iris)
    put(name + "_components", m.components_)
    put(name + "_W", W[:5])
    put(name + "_err", m.reconstruction_err_)
    put(name + "_steps", [m.n_iter_, m.n_steps_])
    put(name + "_transform", m.transform(query))
m = dec.MiniBatchNMF(n_components=2)
m.partial_fit(iris[:75])
m.partial_fit(iris[75:])
put("mbnmf_partial_components", m.components_)
put("mbnmf_partial_steps", m.n_steps_)

# Sparse coding
D3 = np.array([[1.0, 0.5, -0.2, 0.1], [0.0, 1.0, 0.6, -0.4],
               [0.3, -0.2, 1.0, 0.8]])
D3 /= np.linalg.norm(D3, axis=1)[:, None]
D5 = np.vstack([D3, [[0.5, 0.5, 0.5, 0.5], [-0.6, 0.2, 0.3, 0.7]]])
D5 /= np.linalg.norm(D5, axis=1)[:, None]
put("coder_D3", D3)
put("coder_D5", D5)
Xc = zflowers[:20]
for name, D, args in [
        ("omp", D3, dict(transform_algorithm="omp", transform_n_nonzero_coefs=2)),
        ("omp_default", D5, dict()),
        ("omp5", D5, dict(transform_n_nonzero_coefs=3)),
        ("lasso_lars", D3, dict(transform_algorithm="lasso_lars",
                                transform_alpha=0.5)),
        ("lasso_lars5", D5, dict(transform_algorithm="lasso_lars",
                                 transform_alpha=0.2)),
        ("lasso_cd", D3, dict(transform_algorithm="lasso_cd",
                              transform_alpha=0.5)),
        ("lars", D3, dict(transform_algorithm="lars",
                          transform_n_nonzero_coefs=2)),
        ("lars5", D5, dict(transform_algorithm="lars",
                           transform_n_nonzero_coefs=3)),
        ("threshold", D5, dict(transform_algorithm="threshold",
                               transform_alpha=0.3, positive_code=True)),
        ("lars_pos", D3, dict(transform_algorithm="lasso_lars",
                              transform_alpha=0.1, positive_code=True)),
        ("cd_pos", D3, dict(transform_algorithm="lasso_cd",
                            transform_alpha=0.1, positive_code=True)),
        ("split", D3, dict(transform_algorithm="lasso_lars",
                           transform_alpha=0.3, split_sign=True))]:
    put("coder_" + name, dec.SparseCoder(D, **args).transform(Xc))

# Dictionary learning
m = dec.DictionaryLearning(n_components=3, alpha=0.5, max_iter=60)
code = m.fit_transform(zflowers)
put("dl_components", m.components_)
put("dl_error", m.error_)
put("dl_n_iter", m.n_iter_)
put("dl_code", code[:5])
put("dl_transform", m.transform(zflowers[:5]))
code0 = zflowers[:, :3] / 2
dict0 = D3 * 2
m = dec.DictionaryLearning(n_components=3, alpha=0.5, max_iter=40,
                           fit_algorithm="cd", code_init=code0,
                           dict_init=dict0,
                           transform_algorithm="lasso_cd")
code = m.fit_transform(zflowers)
put("dl_cd_components", m.components_)
put("dl_cd_error", m.error_)
put("dl_cd_code", code[:5])
put("dl_cd_transform", m.transform(zflowers[:5]))
m = dec.DictionaryLearning(n_components=2, alpha=0.2, max_iter=30,
                           fit_algorithm="cd", positive_code=True,
                           positive_dict=True, transform_algorithm="threshold",
                           transform_alpha=0.1).fit(iris)
put("dl_pos_components", m.components_)
put("dl_pos_error", m.error_)
put("dl_pos_transform", m.transform(iris[:5]))

m = dec.MiniBatchDictionaryLearning(n_components=3, alpha=0.5, batch_size=30,
                                    shuffle=False, dict_init=D3, max_iter=5,
                                    transform_algorithm="lasso_lars")
m.fit(zflowers)
put("mbdl_components", m.components_)
put("mbdl_steps", [m.n_iter_, m.n_steps_])
put("mbdl_transform", m.transform(zflowers[:5]))
m = dec.MiniBatchDictionaryLearning(n_components=3, alpha=0.5, dict_init=D3,
                                    fit_algorithm="cd")
m.partial_fit(zflowers[:50])
m.partial_fit(zflowers[50:])
put("mbdl_partial_components", m.components_)
put("mbdl_partial_steps", m.n_steps_)
m = dec.MiniBatchDictionaryLearning(n_components=3, alpha=0.5, batch_size=30,
                                    random_state=0, max_iter=20).fit(zflowers)
code = dec.sparse_encode(zflowers, m.components_, algorithm="lasso_lars",
                         alpha=0.5)
put("mbdl_random_cost",
    0.5 * np.sum((zflowers - code @ m.components_) ** 2) + 0.5 * np.abs(code).sum())

# Sparse PCA
m = dec.SparsePCA(n_components=3, alpha=1).fit(scaled)
put("spca_components", m.components_)
put("spca_error", m.error_)
put("spca_n_iter", m.n_iter_)
put("spca_transform", m.transform(scaled[:5]))
put("spca_inverse", m.inverse_transform(m.transform(scaled[:5])))
U0 = scaled[:, :2] / 3
V0 = D3[:2, :].repeat(3, axis=1)[:, :10]
m = dec.SparsePCA(n_components=2, alpha=0.5, method="cd", U_init=U0,
                  V_init=V0, max_iter=200).fit(scaled)
put("spca_cd_components", m.components_)
put("spca_cd_error", m.error_)
m = dec.MiniBatchSparsePCA(n_components=3, alpha=1, shuffle=False,
                           max_iter=10).fit(scaled)
put("mbspca_components", m.components_)
put("mbspca_n_iter", m.n_iter_)
put("mbspca_transform", m.transform(scaled[:5]))

# Latent Dirichlet allocation on simulated counts
rng = np.random.RandomState(4)
topics = rng.dirichlet(np.full(15, 0.3), size=3)
mix = rng.dirichlet(np.full(3, 0.5), size=80)
counts = np.vstack([rng.multinomial(rng.poisson(60) + 10, p @ topics)
                    for p in mix]).astype(float)
np.savetxt(FIXTURES + "decomp_extra_counts.csv", counts, fmt="%d",
           delimiter=",", header=",".join(f"w{j + 1}" for j in range(15)),
           comments="")
m = dec.LatentDirichletAllocation(n_components=3, max_iter=30,
                                  random_state=0).fit(counts)
put("lda_perplexity", m.perplexity(counts))
put("lda_bound", m.bound_)
put("lda_components", m.components_)
put("lda_exp_dirichlet", m.exp_dirichlet_component_)
put("lda_transform", m.transform(counts[:5]))
put("lda_raw", m.transform(counts[:5], normalize=False))
put("lda_score", m.score(counts))
m = dec.LatentDirichletAllocation(n_components=3, learning_method="online",
                                  batch_size=20, max_iter=20,
                                  random_state=0).fit(counts)
put("lda_online_perplexity", m.perplexity(counts))
m = dec.LatentDirichletAllocation(n_components=3, total_samples=80,
                                  random_state=0)
for _ in range(10):
    m.partial_fit(counts[:40])
    m.partial_fit(counts[40:])
put("lda_partial_perplexity", m.perplexity(counts))
m = dec.LatentDirichletAllocation(n_components=3, max_iter=200,
                                  evaluate_every=1, perp_tol=0.01,
                                  random_state=0).fit(counts)
put("lda_eval_perplexity", m.perplexity(counts))

with open(FIXTURES + "sklearn_decomp_extra.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow([name, i + 1, j + 1, repr(float(v))])
