"""Write the scikit-learn results for the models added in sklearnR 0.4.0.

Run from the package root:  python data-raw/sklearn_reference_models.py

Inputs are R's own iris and mtcars, exported to data-raw/reference-data.
Values land in tests/testthat/fixtures/sklearn_models.csv; row numbers and
cluster labels are written as scikit-learn gives them (labels from 0).
"""
import csv

import numpy as np
import sklearn
from sklearn import (calibration, cluster, cross_decomposition,
                     discriminant_analysis, ensemble, gaussian_process,
                     isotonic, kernel_ridge, linear_model, naive_bayes,
                     neighbors, semi_supervised, svm, tree)

DATA = "data-raw/reference-data/"
iris = np.genfromtxt(DATA + "iris.csv", delimiter=",", skip_header=1,
                     usecols=range(4))
species = np.repeat(["setosa", "versicolor", "virginica"], 50)
mtcars = np.loadtxt(DATA + "mtcars.csv", delimiter=",", skiprows=1)
mpg, cars = mtcars[:, 0], mtcars[:, 1:]
wt_hp = cars[:, [4, 2]]
scaled = (cars - cars.mean(0)) / cars.std(0)
two = slice(50, 150)
tight = dict(tol=1e-12, max_iter=100000)
out = {}

# Linear models
m = linear_model.Ridge(alpha=1).fit(cars, mpg)
out["ridge_coef"], out["ridge_intercept"] = m.coef_, m.intercept_
m = linear_model.Ridge(alpha=2).fit(wt_hp, cars[:, [5, 0]])
out["ridge_multi_coef"], out["ridge_multi_intercept"] = m.coef_, m.intercept_
m = linear_model.RidgeClassifier(alpha=1).fit(iris, species)
out["ridgeclf_coef"], out["ridgeclf_intercept"] = m.coef_, m.intercept_
out["ridgeclf_decision"] = m.decision_function(iris)
m = linear_model.RidgeCV(alphas=[0.01, 0.1, 1, 10, 100]).fit(cars, mpg)
out["ridgecv_alpha"], out["ridgecv_coef"] = m.alpha_, m.coef_
for name, model in {
        "lasso": linear_model.Lasso(alpha=0.5, **tight),
        "enet": linear_model.ElasticNet(alpha=0.5, l1_ratio=0.3, **tight),
        "bayes": linear_model.BayesianRidge(),
        "huber": linear_model.HuberRegressor(),
        "omp": linear_model.OrthogonalMatchingPursuit(n_nonzero_coefs=3)}.items():
    X = wt_hp if name == "huber" else cars
    m = model.fit(X, mpg)
    out[name + "_coef"], out[name + "_intercept"] = m.coef_, m.intercept_
    if name == "bayes":
        out["bayes_precisions"] = [m.alpha_, m.lambda_]
        out["bayes_std"] = m.predict(cars[:5], return_std=True)[1]
    if name == "huber":
        out["huber_scale"] = m.scale_
for name, model in {
        "poisson": linear_model.PoissonRegressor(alpha=0.1, **tight),
        "gamma": linear_model.GammaRegressor(alpha=0.1, **tight),
        "tweedie": linear_model.TweedieRegressor(power=1.5, alpha=0.1, **tight),
        "normal": linear_model.TweedieRegressor(power=0, alpha=0.1, **tight)}.items():
    m = model.fit(wt_hp, mpg)
    out[name + "_coef"], out[name + "_intercept"] = m.coef_, m.intercept_
    out[name + "_score"] = m.score(wt_hp, mpg)
m = linear_model.Perceptron(shuffle=False).fit(iris, species)
out["perceptron_coef"], out["perceptron_intercept"] = m.coef_, m.intercept_
out["perceptron_iter"] = m.n_iter_
m = svm.LinearSVC(**tight).fit(iris, species)
out["linearsvc_coef"], out["linearsvc_intercept"] = m.coef_, m.intercept_

# Discriminant analysis and naive Bayes
for name, model in {
        "lda": discriminant_analysis.LinearDiscriminantAnalysis(),
        "qda": discriminant_analysis.QuadraticDiscriminantAnalysis(),
        "qda_reg": discriminant_analysis.QuadraticDiscriminantAnalysis(
            reg_param=0.1),
        "gnb": naive_bayes.GaussianNB(),
        "mnb": naive_bayes.MultinomialNB(alpha=0.5),
        "cnb": naive_bayes.ComplementNB(),
        "bnb": naive_bayes.BernoulliNB(binarize=3)}.items():
    out[name + "_proba"] = model.fit(iris, species).predict_proba(iris)
m = discriminant_analysis.LinearDiscriminantAnalysis().fit(iris[two],
                                                           species[two])
out["lda_binary_coef"], out["lda_binary_intercept"] = m.coef_, m.intercept_
codes = np.c_[cars[:, 6], cars[:, 8] - 3, cars[:, 9] - 1]
out["catnb_proba"] = naive_bayes.CategoricalNB().fit(
    codes, cars[:, 0]).predict_proba(codes)

# Neighbours and kernels
query = iris[::7] + 0.013
out["knn_proba"] = neighbors.KNeighborsClassifier().fit(
    iris, species).predict_proba(query)
out["knn_distance_proba"] = neighbors.KNeighborsClassifier(
    7, weights="distance").fit(iris, species).predict_proba(query)
out["knn_regress"] = neighbors.KNeighborsRegressor(3).fit(
    scaled, mpg).predict(scaled[:8] + 0.01)
out["radius_regress"] = neighbors.RadiusNeighborsRegressor(radius=2.5).fit(
    scaled, mpg).predict(scaled[:8] + 0.01)
out["radius_proba"] = neighbors.RadiusNeighborsClassifier(radius=0.8).fit(
    iris, species).predict_proba(query)
out["centroid_predict"] = [
    list(np.unique(species)).index(p) for p in
    neighbors.NearestCentroid().fit(iris, species).predict(query)]
m = neighbors.NearestCentroid().fit(iris, species)
out["centroid_spread"] = m.within_class_std_dev_
out["centroid_decision"] = m.decision_function(query)
out["centroid_proba"] = m.predict_proba(query)
m = neighbors.NearestCentroid().fit(iris[two], species[two])
out["centroid_binary_decision"] = m.decision_function(iris[two])
out["centroid_binary_proba"] = m.predict_proba(iris[two])
for kernel in ["rbf", "poly", "laplacian"]:
    out["kernelridge_" + kernel] = kernel_ridge.KernelRidge(
        kernel=kernel, alpha=0.3).fit(scaled, mpg).predict(scaled)
out["svc_decision"] = svm.SVC().fit(iris, species).decision_function(iris)
out["svc_ovo"] = svm.SVC(kernel="poly", decision_function_shape="ovo",
                         C=0.5).fit(iris, species).decision_function(iris)
out["svc_binary"] = svm.SVC(kernel="linear").fit(
    iris[two], species[two]).decision_function(iris[two])
out["nusvc_decision"] = svm.NuSVC(nu=0.3).fit(iris, species).decision_function(iris)
out["svr_predict"] = svm.SVR(C=10).fit(scaled, mpg).predict(scaled)
out["nusvr_predict"] = svm.NuSVR(C=10).fit(scaled, mpg).predict(scaled)
out["oneclass_decision"] = svm.OneClassSVM(nu=0.2).fit(iris).decision_function(iris)
x = np.linspace(0, 5, 12)[:, None]
grid = np.linspace(-0.5, 5.5, 9)[:, None]
m = gaussian_process.GaussianProcessRegressor().fit(x, np.sin(x[:, 0]))
mean, std = m.predict(grid, return_std=True)
out["gp_mean"], out["gp_std"] = mean, std
out["gp_lml"] = m.log_marginal_likelihood_value_
m = cross_decomposition.PLSRegression(n_components=3).fit(cars, mpg)
out["pls_coef"], out["pls_scores"] = m.coef_, m.transform(cars)
m = cross_decomposition.PLSRegression(n_components=2).fit(
    wt_hp, cars[:, [5, 0]])
out["pls2_coef"], out["pls2_predict"] = m.coef_, m.predict(wt_hp)
iso_x = np.array([1, 2, 2, 3, 4, 5, 6, 7, 8, 8])
iso_y = np.array([1, 3, 2, 2, 4, 3.5, 7, 6, 5, 9])
out["isotonic"] = isotonic.IsotonicRegression().fit(iso_x, iso_y).predict(
    np.array([1, 1.5, 2, 4.5, 7.9, 8]))
out["isotonic_down"] = isotonic.IsotonicRegression(increasing=False).fit(
    iso_x, -iso_y).predict(iso_x)

# Trees and boosting
m = tree.DecisionTreeClassifier(max_depth=3, random_state=0).fit(iris, species)
out["tree_proba"], out["tree_importance"] = (m.predict_proba(iris),
                                             m.feature_importances_)
m = tree.DecisionTreeRegressor(max_depth=3, random_state=0).fit(wt_hp, mpg)
out["tree_regress"], out["tree_regress_importance"] = (
    m.predict(wt_hp), m.feature_importances_)
m = ensemble.GradientBoostingRegressor(n_estimators=30, random_state=0).fit(
    wt_hp, mpg)
out["gbr_predict"] = m.predict(wt_hp)
m = ensemble.GradientBoostingClassifier(n_estimators=10, random_state=0).fit(
    iris, species)
out["gbc_proba"] = m.predict_proba(iris)
m = ensemble.GradientBoostingClassifier(n_estimators=10, random_state=0).fit(
    iris[two], species[two])
out["gbc_binary_proba"] = m.predict_proba(iris[two])
m = ensemble.AdaBoostClassifier(n_estimators=10, random_state=0).fit(
    iris, species)
out["ada_proba"], out["ada_weights"] = m.predict_proba(iris), m.estimator_weights_

# Meta-estimators built from deterministic members
from sklearn import multiclass, multioutput
members = [("nb", naive_bayes.GaussianNB()),
           ("lda", discriminant_analysis.LinearDiscriminantAnalysis())]
out["voting_soft"] = ensemble.VotingClassifier(
    members, voting="soft", weights=[1, 2]).fit(iris, species).predict_proba(query)
out["voting_hard"] = [list(np.unique(species)).index(p) for p in
                      ensemble.VotingClassifier(members + [
                          ("tree", tree.DecisionTreeClassifier(max_depth=1))])
                      .fit(iris, species).predict(iris)]
out["voting_regress"] = ensemble.VotingRegressor(
    [("ridge", linear_model.Ridge()), ("knn", neighbors.KNeighborsRegressor())]
).fit(scaled, mpg).predict(scaled)
out["stacking_proba"] = ensemble.StackingClassifier(
    members, final_estimator=naive_bayes.GaussianNB()).fit(
    iris, species).predict_proba(query)
out["stacking_regress"] = ensemble.StackingRegressor(
    [("ridge", linear_model.Ridge()), ("knn", neighbors.KNeighborsRegressor())]
).fit(scaled, mpg).predict(scaled)
out["ovr_proba"] = multiclass.OneVsRestClassifier(naive_bayes.GaussianNB()).fit(
    iris, species).predict_proba(query)
out["ovo_decision"] = multiclass.OneVsOneClassifier(
    discriminant_analysis.LinearDiscriminantAnalysis()).fit(
    iris, species).decision_function(query)
out["multioutput"] = multioutput.MultiOutputRegressor(
    linear_model.Ridge()).fit(wt_hp, cars[:, [5, 0]]).predict(wt_hp)

# Semi-supervised and calibration
partial = np.where(np.arange(150) % 10 == 0, np.arange(150) // 50, -1)
for name, model in {"propagation": semi_supervised.LabelPropagation(),
                    "spreading": semi_supervised.LabelSpreading()}.items():
    m = model.fit(iris, partial)
    out[name + "_dist"] = m.label_distributions_
    out[name + "_proba"] = m.predict_proba(query)
sepals = iris[two, :2]
for method in ["sigmoid", "isotonic"]:
    m = calibration.CalibratedClassifierCV(naive_bayes.GaussianNB(), cv=3,
                                           method=method).fit(sepals,
                                                              species[two])
    out["calibrated_" + method] = m.predict_proba(sepals)

# Clustering
m = cluster.KMeans(3, init=iris[[0, 50, 100]], n_init=1).fit(iris)
out["kmeans_centres"], out["kmeans_labels"] = m.cluster_centers_, m.labels_
out["kmeans_inertia"] = m.inertia_
out["dbscan_labels"] = cluster.DBSCAN(eps=0.5, min_samples=5).fit(iris).labels_
out["dbscan_scaled"] = cluster.DBSCAN(eps=1.5, min_samples=3).fit(scaled).labels_
m = cluster.MeanShift().fit(iris)
out["meanshift_centres"], out["meanshift_labels"] = (m.cluster_centers_,
                                                     m.labels_)
out["bandwidth"] = cluster.estimate_bandwidth(iris)
m = cluster.AffinityPropagation(random_state=0).fit(scaled)
out["affinity_labels"] = m.labels_
out["affinity_centres"] = m.cluster_centers_indices_ + 1
for linkage in ["ward", "complete", "average", "single"]:
    out["agglo_" + linkage] = cluster.AgglomerativeClustering(
        4, linkage=linkage).fit(iris).labels_
out["agglo_threshold"] = cluster.AgglomerativeClustering(
    None, distance_threshold=3).fit(iris).labels_
out["feature_agglo"] = cluster.FeatureAgglomeration(3).fit(scaled).labels_
out["spectral"] = cluster.SpectralClustering(3, random_state=0).fit(iris).labels_

with open("tests/testthat/fixtures/sklearn_models.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["name", "row", "col", "value"])
    for name, value in out.items():
        value = np.asarray(value, dtype=float)
        value = value.reshape(-1, 1) if value.ndim < 2 else value
        for (i, j), v in np.ndenumerate(value):
            w.writerow([name, i + 1, j + 1, repr(float(v))])
with open("tests/testthat/fixtures/VERSION_models", "w") as f:
    f.write(f"scikit-learn {sklearn.__version__}, NumPy {np.__version__}\n")
