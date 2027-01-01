"""Write the scikit-learn results for the methods beyond fit, predict and
transform: inverse transforms, staged predictions, decision paths, pruning,
learning in batches, neighbour graphs, elastic net paths and others.

Run from the package root:  python data-raw/sklearn_reference_methods.py

Numbers land in tests/testthat/fixtures/sklearn_methods.csv and output feature
names in tests/testthat/fixtures/methods_feature_names.csv. Written with
scikit-learn 1.10.0 and NumPy 2.5.3.
"""
import csv
import warnings

import numpy as np
import sklearn
from sklearn import (cluster, covariance, cross_decomposition, decomposition,
                     discriminant_analysis, ensemble, linear_model, manifold,
                     naive_bayes, neighbors, tree)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
DATA = "data-raw/reference-data/"
FIX = "tests/testthat/fixtures/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
species = np.repeat(["setosa", "versicolor", "virginica"], 50)
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
air = np.genfromtxt(DATA + "airquality.csv", delimiter=",", skip_header=1)[:, :3]
mpg, cars = mtcars[:, 0], mtcars[:, 1:]
scaled = (cars - cars.mean(0)) / cars.std(0)
two = slice(50, 150)
query = iris[::7] + 0.013
batches = [slice(0, None, 3), slice(1, None, 3), slice(2, None, 3)]
out, names = {}, {}

# Going back to the original features, and PCA as a probabilistic model
for k in [2, 4]:
    pca = decomposition.PCA(k).fit(iris)
    out[f"pca_inverse_{k}"] = pca.inverse_transform(pca.transform(query))
    out[f"pca_samples_{k}"] = pca.score_samples(query)
    out[f"pca_score_{k}"] = pca.score(query)
    out[f"pca_covariance_{k}"] = pca.get_covariance()
    out[f"pca_precision_{k}"] = pca.get_precision()
    out[f"pca_noise_{k}"] = pca.noise_variance_
scaler = StandardScaler()
for b in batches:
    scaler.partial_fit(iris[b][:20])
out["scaler_mean"], out["scaler_var"] = scaler.mean_, scaler.var_
imputer = SimpleImputer(add_indicator=True).fit(air)
out["imputer_rows"] = imputer.transform(air[:12])
fa = cluster.FeatureAgglomeration(3).fit(scaled)
out["agglo_inverse"] = fa.inverse_transform(fa.transform(scaled))
for name, target in {"one": mpg, "two": cars[:, [5, 1]]}.items():
    pls = cross_decomposition.PLSRegression(2, tol=1e-12).fit(cars, target)
    x, y = pls.inverse_transform(*pls.transform(cars, target))
    out["pls_inverse_x_" + name], out["pls_inverse_y_" + name] = x, y
pipe = make_pipeline(StandardScaler(), decomposition.PCA(2)).fit(iris)
out["pipe_inverse"] = pipe.inverse_transform(pipe.transform(query))
out["pipe_samples"] = pipe.score_samples(query)

# Probabilities on the log scale, far from the training data
far = query * 6
qda = discriminant_analysis.QuadraticDiscriminantAnalysis().fit(iris, species)
lda = discriminant_analysis.LinearDiscriminantAnalysis().fit(iris, species)
nc = neighbors.NearestCentroid().fit(iris, species)
out["qda_log"] = qda.predict_log_proba(far)
out["lda_log"] = lda.predict_log_proba(far)
out["centroid_log"] = nc.predict_log_proba(far)

# Naive Bayes in batches, the classes of the first batch incomplete
counts = np.floor(iris * 2)
order = np.r_[0:30, 50:80, 30:50, 80:150]
chunks = np.array_split(order, 4)
for name, model, X in [
        ("gaussian", naive_bayes.GaussianNB(), iris),
        ("multinomial", naive_bayes.MultinomialNB(), counts),
        ("complement", naive_bayes.ComplementNB(), counts),
        ("bernoulli", naive_bayes.BernoulliNB(binarize=3), iris),
        ("categorical", naive_bayes.CategoricalNB(), np.floor(iris))]:
    for i, rows in enumerate(chunks):
        model.partial_fit(X[rows], species[rows],
                          classes=np.unique(species) if i == 0 else None)
    out["nb_joint_" + name] = model.predict_joint_log_proba(X[::7])
    out["nb_log_" + name] = model.predict_log_proba(X[::7])

# The perceptron and mini-batch k-means in batches
m = linear_model.Perceptron(shuffle=False)
mb = linear_model.Perceptron(shuffle=False, eta0=0.5)
for rows in [np.arange(0, 150, 2), np.arange(1, 150, 2)]:
    m.partial_fit(iris[rows], species[rows], classes=np.unique(species))
    r = rows[rows >= 50]
    mb.partial_fit(iris[r], species[r], classes=np.unique(species[two]))
out["perceptron_coef"] = np.c_[m.coef_, m.intercept_]
out["perceptron_binary"] = np.c_[mb.coef_, mb.intercept_]
km = cluster.MiniBatchKMeans(3, init=iris[[0, 60, 120]], n_init=1)
for b in batches:
    km.partial_fit(iris[b])
out["minibatch_centres"] = km.cluster_centers_
out["minibatch_inertia"], out["minibatch_steps"] = km.inertia_, km.n_steps_

# Staged predictions
gb = dict(n_estimators=8, learning_rate=0.5, max_depth=2, random_state=0)
m = ensemble.GradientBoostingRegressor(**gb).fit(scaled, mpg)
out["gbr_staged"] = np.array(list(m.staged_predict(scaled))).T
Z = iris[two, :2] + 0.01 * iris[two, 2:]
m = ensemble.GradientBoostingClassifier(**gb).fit(Z, species[two])
out["gbc_staged_decision"] = np.column_stack(
    list(m.staged_decision_function(Z)))
out["gbc_staged_proba"] = np.array([p[:, 1] for p in m.staged_predict_proba(Z)]).T
out["gbc_log"] = m.predict_log_proba(Z)
for name, X, y in [("two", Z, species[two]),
                   ("three", iris[:, :2] + 0.01 * iris[:, 2:], species)]:
    m = ensemble.AdaBoostClassifier(n_estimators=6, random_state=0).fit(X, y)
    d = list(m.staged_decision_function(X))
    out["ada_staged_decision_" + name] = np.column_stack(d)
    out["ada_staged_proba_" + name] = np.column_stack(
        list(m.staged_predict_proba(X)))
    out["ada_staged_score_" + name] = list(m.staged_score(X, y))

# Trees: how deep each row's path is, the leaves' sizes, and pruning. The waves
# and uneven weights keep splits from tying, which is checked.
def one_tree(model, X, y, w):
    grown = {tuple(model.set_params(random_state=s).fit(
        X, y, sample_weight=w).tree_.threshold) for s in range(20)}
    assert len(grown) == 1
    return model


wave = np.arange(1, 151)
Z = iris[:, :2] + 0.05 * np.c_[np.sin(1.7 * wave), np.sin(2.3 * wave)]
uneven = 1 + (37 * wave % 101) / 100
t = one_tree(tree.DecisionTreeClassifier(min_samples_leaf=6), Z, species,
             uneven)
out["tree_path_length"] = np.asarray(t.decision_path(Z).sum(axis=1)).ravel()
out["tree_path_nodes"] = np.sort(
    np.asarray(t.decision_path(Z).sum(axis=0)).ravel())
for name, model, X, y, sw in [
        ("gini", tree.DecisionTreeClassifier(min_samples_leaf=6), Z, species,
         uneven),
        ("regression", tree.DecisionTreeRegressor(min_samples_leaf=6), Z,
         iris[:, 2] + 0.05 * np.sin(wave), uneven)]:
    p = one_tree(model, X, y, sw).cost_complexity_pruning_path(
        X, y, sample_weight=sw)
    out["prune_" + name] = np.c_[p.ccp_alphas, p.impurities]

# Neighbour graphs
nn = neighbors.NearestNeighbors(n_neighbors=4, radius=0.6).fit(cars[:, [4, 3]])
q = cars[:5, [4, 3]] + 0.01
for mode in ["connectivity", "distance"]:
    out["knn_graph_" + mode] = nn.kneighbors_graph(q, mode=mode).toarray()
    out["knn_graph_self_" + mode] = nn.kneighbors_graph(mode=mode).toarray()
    out["radius_graph_" + mode] = nn.radius_neighbors_graph(
        q, mode=mode).toarray()
    out["radius_graph_self_" + mode] = nn.radius_neighbors_graph(
        radius=0.4, mode=mode).toarray()

# Elastic net paths
y0 = mpg - mpg.mean()
tight = dict(tol=1e-12, max_iter=100000)
a, c, g = linear_model.ElasticNet.path(scaled, y0, l1_ratio=0.7, n_alphas=6,
                                       eps=0.01, **tight)
out["enet_alphas"], out["enet_coefs"] = a, c
a, c, g = linear_model.LassoCV.path(scaled, y0, alphas=[0.1, 2, 0.5], **tight)
out["lasso_alphas"], out["lasso_coefs"] = a, c
Y = scaled[:, [5, 1]]
a, c, g = linear_model.MultiTaskElasticNet.path(
    scaled[:, [2, 3, 4]], Y, n_alphas=4, eps=0.05, **tight)
out["multi_alphas"], out["multi_coefs_1"], out["multi_coefs_4"] = (
    a, c[:, :, 1], c[:, :, 3])

# Robust covariance: both steps again on a fitted model
robust = scaled[:, :4]
mcd = covariance.MinCovDet(random_state=0).fit(robust)
out["mcd_dist_0"] = mcd.dist_.copy()        # the next step changes it in place
out["mcd_corrected"] = mcd.correct_covariance(robust)
out["mcd_dist_1"] = mcd.dist_.copy()
loc, cov, sup = mcd.reweight_covariance(robust)
out["mcd_location"], out["mcd_reweighted"], out["mcd_support"] = loc, cov, sup
out["mcd_covariance"], out["mcd_dist_2"] = mcd.covariance_, mcd.dist_

# The mean and covariance that Gaussian process samples come from
kernel = ConstantKernel(2.0) * RBF(0.8) + WhiteKernel(0.1)
gp = GaussianProcessRegressor(kernel, optimizer=None, normalize_y=True).fit(
    cars[:, [4]], mpg)
at = np.array([[2.0], [2.2], [4.5]])
out["gp_mean"], out["gp_cov"] = gp.predict(at, return_cov=True)

# Scores through wrappers
st = ensemble.StackingClassifier(
    [("nb", naive_bayes.GaussianNB()),
     ("lda", discriminant_analysis.LinearDiscriminantAnalysis())],
    final_estimator=linear_model.RidgeClassifier()).fit(iris, species)
out["stack_decision"] = st.decision_function(query)

# Output feature names
count, rows = np.abs(iris), iris[:, :2]
for model, X, y in [
        (cluster.KMeans(3, random_state=0), iris, None),
        (cluster.BisectingKMeans(3, random_state=0), iris, None),
        (cluster.MiniBatchKMeans(3, random_state=0), iris, None),
        (cluster.FeatureAgglomeration(2), iris, None),
        (decomposition.PCA(2), iris, None),
        (decomposition.IncrementalPCA(2), iris, None),
        (decomposition.KernelPCA(3), iris, None),
        (decomposition.TruncatedSVD(2), iris, None),
        (decomposition.FactorAnalysis(2), iris, None),
        (decomposition.FastICA(2, random_state=0), iris, None),
        (decomposition.NMF(2, random_state=0), count, None),
        (decomposition.LatentDirichletAllocation(3, random_state=0), count,
         None),
        (decomposition.SparsePCA(2, random_state=0), iris, None),
        (decomposition.DictionaryLearning(3, random_state=0), iris, None),
        (decomposition.SparseCoder(np.eye(4)), iris, None),
        (manifold.Isomap(n_components=3), iris, None),
        (manifold.LocallyLinearEmbedding(n_components=2), iris, None),
        (manifold.TSNE(random_state=0, max_iter=250), iris[:40], None),
        (neighbors.KNeighborsTransformer(), iris[:9], None),
        (neighbors.RadiusNeighborsTransformer(), iris[:9], None),
        (cross_decomposition.PLSRegression(2), cars, mpg),
        (cross_decomposition.CCA(1), cars[:, :3], cars[:, 3:5]),
        (cross_decomposition.PLSSVD(2), cars[:, :3], cars[:, 3:5]),
        (StandardScaler(), iris, None),
        (SimpleImputer(add_indicator=True), air, None),
        (OneHotEncoder(drop="if_binary"), cars[:, [0, 7]], None),
        (ensemble.StackingClassifier(
            [("nb", naive_bayes.GaussianNB()),
             ("r", linear_model.RidgeClassifier())], passthrough=True), iris,
         species),
        (ensemble.StackingRegressor([("r", linear_model.Ridge())]), cars, mpg)]:
    names[type(model).__name__] = model.fit(X, y).get_feature_names_out()
names["pipeline"] = make_pipeline(
    SimpleImputer(add_indicator=True), StandardScaler()).fit(
        air).get_feature_names_out(["a", "b", "c"])

assert all(np.ndim(v) < 3 for v in out.values()), [
    k for k, v in out.items() if np.ndim(v) > 2]
with open(FIX + "sklearn_methods.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow(["methods_" + name, i + 1, j + 1, repr(float(v))])
with open(FIX + "methods_feature_names.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "position", "feature"])
    for name, value in names.items():
        for i, v in enumerate(value):
            w.writerow([name, i + 1, v])
print(f"Written with scikit-learn {sklearn.__version__}, NumPy {np.__version__}")
