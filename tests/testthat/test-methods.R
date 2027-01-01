mref <- function(object, name, tolerance = 1e-9) {
  expect_ref(object, paste0("methods_", name), tolerance)
}
far_query <- query * 6
air <- as.matrix(airquality[1:3])
side_by_side <- function(stages) unname(do.call(cbind, stages))

test_that("PCA goes back to the features and scores rows", {
  for (k in c(2, 4)) {
    pca <- PCA$new(k)$fit(flowers)
    back <- pca$inverse_transform(pca$transform(query))
    mref(back, paste0("pca_inverse_", k))
    expect_identical(colnames(back), colnames(flowers))
    mref(pca$score_samples(query), paste0("pca_samples_", k), 1e-8)
    mref(pca$score(query), paste0("pca_score_", k))
    mref(pca$get_covariance(), paste0("pca_covariance_", k))
    mref(pca$get_precision(), paste0("pca_precision_", k), 1e-8)
    mref(pca$noise_variance_, paste0("pca_noise_", k))
  }
  expect_error(pca$inverse_transform(query[, 1:2]), "4 columns")
  expect_error(PCA$new()$inverse_transform(query), "Call fit first")
  expect_error(PCA$new()$score(query), "Call fit first")
})

test_that("StandardScaler learns in batches and can be undone", {
  scaler <- StandardScaler$new()
  for (i in 1:3) scaler$partial_fit(flowers[seq(i, 150, 3)[1:20], ])
  mref(scaler$mean_, "scaler_mean")
  mref(scaler$var_, "scaler_var")
  expect_equal(scaler$n_samples_seen_, 60)
  expect_equal(scaler$inverse_transform(scaler$transform(flowers)), flowers)
  expect_true(all(is.na(scaler$inverse_transform(matrix(NA_real_, 1, 4)))))
  expect_error(scaler$partial_fit(flowers[, 1:2]), "Feature count")
  whole <- StandardScaler$new()$fit(flowers)
  expect_equal(StandardScaler$new()$partial_fit(flowers)$scale_, whole$scale_)
  expect_error(StandardScaler$new()$inverse_transform(flowers),
               "Call fit first")
})

test_that("SimpleImputer puts missing values back", {
  imputer <- SimpleImputer$new(add_indicator = TRUE)$fit(air)
  Z <- imputer$transform(air[1:12, ])
  mref(Z, "imputer_rows")
  back <- imputer$inverse_transform(Z)
  expect_equal(unname(back), unname(air[1:12, ]))
  expect_identical(colnames(back), colnames(air))
  expect_error(SimpleImputer$new()$fit(air)$inverse_transform(air),
               "add_indicator = TRUE")
  expect_error(imputer$inverse_transform(air), "5 columns")
  pets <- data.frame(pet = c("cat", NA, "dog", "cat"), age = c(1, 2, NA, 4))
  imputer <- SimpleImputer$new("most_frequent", add_indicator = TRUE)
  expect_equal(imputer$inverse_transform(imputer$fit_transform(pets)), pets)
  empty <- cbind(a = c(1, NA, 3), b = NA_real_, c = c(NA, 5, 6))
  imputer <- SimpleImputer$new(add_indicator = TRUE)
  suppressWarnings(Z <- imputer$fit_transform(empty))
  expect_identical(imputer$inverse_transform(Z), empty)
  expect_identical(imputer$get_feature_names_out(), colnames(Z))
})

test_that("OneHotEncoder goes back to the categories", {
  X <- data.frame(vendor = c("A", "B", "C", "A"), band = c(800, 1800, 800, 800),
                  on = "yes")
  for (drop in list(NULL, "first", "if_binary")) {
    encoder <- OneHotEncoder$new(drop = drop)
    Z <- encoder$fit_transform(X)
    expect_equal(encoder$inverse_transform(Z), X)
    expect_identical(encoder$get_feature_names_out(), colnames(Z))
  }
  encoder <- OneHotEncoder$new()$fit(X)
  expect_error(encoder$inverse_transform(matrix(0, 1, 6)),
               "Rows 1 cannot be inverted")
  expect_error(encoder$inverse_transform(matrix(0, 1, 2)), "6 columns")
  ignore <- OneHotEncoder$new(handle_unknown = "ignore")$fit(X)
  new <- data.frame(vendor = "Z", band = 800, on = "yes")
  expect_identical(ignore$inverse_transform(ignore$transform(new))$vendor,
                   NA_character_)
  dropping <- OneHotEncoder$new(drop = "first", handle_unknown = "ignore")
  dropping$fit(X)
  expect_identical(dropping$inverse_transform(matrix(0, 1, 3))$vendor, "A")
  missing <- data.frame(v = c("a", NA, "b"))
  encoder <- OneHotEncoder$new()
  expect_identical(encoder$inverse_transform(encoder$fit_transform(missing)),
                   missing)
  numbers <- OneHotEncoder$new()
  expect_equal(unname(numbers$inverse_transform(
    numbers$fit_transform(cars[, c("cyl", "am")]))),
    unname(cars[, c("cyl", "am")]))
})

test_that("feature clusters, PLS and pipelines go back too", {
  fa <- FeatureAgglomeration$new(3)$fit(scaled_cars)
  mref(fa$inverse_transform(fa$transform(scaled_cars)), "agglo_inverse")
  targets <- list(one = mpg, two = cars[, c("qsec", "disp")])
  for (name in names(targets)) {
    pls <- PLSRegression$new(2, tol = 1e-12)$fit(cars, targets[[name]])
    Z <- pls$transform(cars, targets[[name]])
    back <- pls$inverse_transform(Z$x_scores, Z$y_scores)
    mref(back$X, paste0("pls_inverse_x_", name), 1e-7)
    mref(back$Y, paste0("pls_inverse_y_", name), 1e-7)
    expect_identical(pls$inverse_transform(Z$x_scores), back$X)
  }
  pipe <- Pipeline$new(list(StandardScaler$new(), PCA$new(2)))$fit(flowers)
  mref(pipe$inverse_transform(pipe$transform(query)), "pipe_inverse")
  mref(pipe$score_samples(query), "pipe_samples", 1e-8)
  expect_equal(pipe$score(query), mean(pipe$score_samples(query)))
  model <- Pipeline$new(list(StandardScaler$new(), GaussianNB$new()))
  expect_null(model$inverse_transform)
  expect_null(model$transform)
  expect_error(Pipeline$new(list(StandardScaler$new()))$
                 inverse_transform(query), "Call fit first")
})

test_that("log probabilities match scikit-learn and do not underflow", {
  qda <- QuadraticDiscriminantAnalysis$new()$fit(flowers, species)
  mref(qda$predict_log_proba(far_query), "qda_log", 1e-6)
  lda <- LinearDiscriminantAnalysis$new()$fit(flowers, species)
  mref(lda$predict_log_proba(far_query), "lda_log", 1e-6)
  nc <- NearestCentroid$new()$fit(flowers, species)
  mref(nc$predict_log_proba(far_query), "centroid_log", 1e-7)
  for (new in list(LogisticRegression, MLPClassifier, DecisionTreeClassifier,
                   RandomForestClassifier, BaggingClassifier)) {
    m <- suppressWarnings(new$new()$fit(flowers, species))
    expect_equal(m$predict_log_proba(query), log(m$predict_proba(query)))
  }
  expect_null(KNeighborsClassifier$new()$predict_log_proba)
  pipe <- Pipeline$new(list(StandardScaler$new(), LogisticRegression$new()))
  search <- GridSearchCV$new(pipe, list(logisticregression__C = 1:2), cv = 3)
  for (m in list(pipe, search, RFE$new(LogisticRegression$new()),
                 SelfTrainingClassifier$new(LogisticRegression$new()))) {
    m$fit(flowers, species)
    expect_equal(m$predict_log_proba(query), log(m$predict_proba(query)))
  }
  chain <- ClassifierChain$new(LogisticRegression$new())
  chain$fit(cars[, 1:3], cars[, c("vs", "am")])
  expect_equal(chain$predict_log_proba(cars[, 1:3]),
               log(chain$predict_proba(cars[, 1:3])))
})

test_that("naive Bayes in batches matches scikit-learn", {
  order <- c(1:30, 51:80, 31:50, 81:150)
  chunks <- split(order, rep(1:4, c(38, 38, 37, 37)))
  every <- seq(1, 150, 7)
  models <- list(
    gaussian = list(GaussianNB$new(), flowers),
    multinomial = list(MultinomialNB$new(), floor(flowers * 2)),
    complement = list(ComplementNB$new(), floor(flowers * 2)),
    bernoulli = list(BernoulliNB$new(binarize = 3), flowers),
    categorical = list(CategoricalNB$new(), floor(flowers)))
  for (name in names(models)) {
    m <- models[[name]][[1]]
    X <- models[[name]][[2]]
    expect_error(m$partial_fit(X[1:9, ], species[1:9]), "classes must be given")
    m <- m$clone()
    for (rows in chunks) {
      m$partial_fit(X[rows, ], species[rows], classes = levels(species))
    }
    mref(m$predict_joint_log_proba(X[every, ]), paste0("nb_joint_", name), 1e-8)
    mref(m$predict_log_proba(X[every, ]), paste0("nb_log_", name), 1e-8)
    expect_error(m$partial_fit(X[1:9, ], rep("rose", 9)), "not in classes")
    expect_error(m$partial_fit(X[1:9, ], species[1:9], classes = 1:2),
                 "do not match")
    # fitting again forgets the batches
    again <- m$fit(X, species)$predict_proba(X)
    expect_equal(again, m$clone()$fit(X, species)$predict_proba(X))
    whole <- m$clone()$partial_fit(X, species, levels(species))
    expect_equal(whole$predict_proba(X), again)
  }
})

test_that("Perceptron and MiniBatchKMeans in batches match scikit-learn", {
  m <- Perceptron$new(shuffle = FALSE)
  b <- Perceptron$new(shuffle = FALSE, eta0 = 0.5)
  for (rows in list(seq(1, 150, 2), seq(2, 150, 2))) {
    m$partial_fit(flowers[rows, ], species[rows], classes = levels(species))
    r <- rows[rows > 50]
    b$partial_fit(flowers[r, ], species[r], classes = levels(species)[2:3])
  }
  mref(cbind(m$coef_, m$intercept_), "perceptron_coef")
  mref(cbind(b$coef_, b$intercept_), "perceptron_binary")
  m$fit(flowers, species)$partial_fit(flowers, species)
  expect_identical(dim(m$coef_), c(3L, 4L))
  km <- MiniBatchKMeans$new(3, init = flowers[c(1, 61, 121), ], n_init = 1)
  for (i in 1:3) km$partial_fit(flowers[seq(i, 150, 3), ])
  mref(km$cluster_centers_, "minibatch_centres")
  mref(km$inertia_, "minibatch_inertia")
  mref(km$n_steps_, "minibatch_steps")
  km <- MiniBatchKMeans$new(3, random_state = 1)
  for (i in 1:3) km$partial_fit(flowers[seq(i, 150, 3), ])
  full <- KMeans$new(3, random_state = 1)$fit(flowers)
  expect_lt(-km$score(flowers), 2 * full$inertia_)
  km$fit(flowers)$partial_fit(flowers)
  expect_identical(dim(km$cluster_centers_), c(3L, 4L))
  expect_error(MiniBatchKMeans$new(8)$partial_fit(flowers[1:3, ]),
               "at least n_clusters rows")
})

test_that("staged predictions match scikit-learn", {
  gb <- list(n_estimators = 8, learning_rate = 0.5, max_depth = 2)
  m <- do.call(GradientBoostingRegressor$new, gb)$fit(scaled_cars, mpg)
  staged <- m$staged_predict(scaled_cars)
  mref(side_by_side(staged), "gbr_staged", 1e-8)
  expect_equal(staged[[8]], m$predict(scaled_cars))
  expect_identical(dim(m$apply(scaled_cars)), c(32L, 8L))
  two <- versicolor_virginica
  Z <- flowers[, 1:2] + 0.01 * flowers[, 3:4]
  m <- do.call(GradientBoostingClassifier$new, gb)$fit(Z[two, ], species[two])
  mref(side_by_side(m$staged_decision_function(Z[two, ])),
       "gbc_staged_decision", 1e-8)
  p <- m$staged_predict_proba(Z[two, ])
  mref(side_by_side(lapply(p, function(p) p[, 2])), "gbc_staged_proba", 1e-8)
  expect_equal(unname(p[[8]]), unname(m$predict_proba(Z[two, ])))
  mref(m$predict_log_proba(Z[two, ]), "gbc_log", 1e-7)
  expect_identical(m$staged_predict(Z[two, ])[[8]], m$predict(Z[two, ]))
  m <- do.call(GradientBoostingClassifier$new, gb)$fit(Z, species)
  expect_identical(dim(m$apply(Z)), c(150L, 8L, 3L))
  expect_identical(dim(m$staged_decision_function(Z)[[1]]), c(150L, 3L))
  for (name in c("two", "three")) {
    rows <- if (name == "two") two else 1:150
    m <- AdaBoostClassifier$new(n_estimators = 6)$fit(Z[rows, ], species[rows])
    d <- m$staged_decision_function(Z[rows, ])
    mref(side_by_side(d), paste0("ada_staged_decision_", name))
    expect_equal(d[[length(d)]], m$decision_function(Z[rows, ]))
    mref(side_by_side(m$staged_predict_proba(Z[rows, ])),
         paste0("ada_staged_proba_", name))
    mref(m$staged_score(Z[rows, ], species[rows]),
         paste0("ada_staged_score_", name))
  }
  m <- AdaBoostRegressor$new(n_estimators = 5, random_state = 1)$fit(cars, mpg)
  s <- m$staged_score(cars, mpg)
  expect_equal(s[length(s)], m$score(cars, mpg))
  expect_error(AdaBoostClassifier$new()$staged_predict(Z), "Call fit first")
  expect_error(GradientBoostingClassifier$new()$apply(Z), "Call fit first")
})

test_that("tree paths and pruning match scikit-learn", {
  skip_if_not_installed("Matrix")
  wave <- 1:150
  Z <- flowers[, 1:2] + 0.05 * cbind(sin(1.7 * wave), sin(2.3 * wave))
  w <- 1 + (37 * wave) %% 101 / 100
  m <- DecisionTreeClassifier$new(min_samples_leaf = 6)
  m$fit(Z, species, sample_weight = w)
  path <- m$decision_path(Z)
  expect_s4_class(path, "dgCMatrix")
  mref(Matrix::rowSums(path), "tree_path_length")
  mref(sort(Matrix::colSums(path)), "tree_path_nodes")
  expect_true(all(path[cbind(1:150, m$apply(Z))] == 1))
  prune <- function(model, X, y, w = NULL) {
    p <- model$cost_complexity_pruning_path(X, y, sample_weight = w)
    cbind(p$ccp_alphas, p$impurities)
  }
  mref(prune(m, Z, species, w), "prune_gini")
  mref(prune(DecisionTreeRegressor$new(min_samples_leaf = 6), Z,
             flowers[, 3] + 0.05 * sin(wave), w),
       "prune_regression")
  expect_null(m$clone()$tree_)
})

test_that("forest paths lead to the leaves that apply() gives", {
  skip_if_not_installed("Matrix")
  forests <- list(
    ExtraTreesClassifier$new(5, random_state = 1)$fit(flowers, species),
    ExtraTreesRegressor$new(5, random_state = 1)$fit(flowers, flowers[, 1]),
    RandomForestClassifier$new(5, random_state = 1)$fit(flowers, species),
    RandomForestRegressor$new(5, random_state = 1)$fit(flowers, flowers[, 1]),
    RandomTreesEmbedding$new(5, random_state = 1)$fit(flowers))
  for (m in forests) {
    leaves <- m$apply(flowers)
    expect_identical(dim(leaves), c(150L, 5L))
    path <- m$decision_path(flowers)
    expect_length(path$n_nodes_ptr, 6)
    expect_identical(ncol(path$indicator), as.integer(path$n_nodes_ptr[6]))
    for (b in 1:5) {
      nodes <- (path$n_nodes_ptr[b] + 1):path$n_nodes_ptr[b + 1]
      tree <- path$indicator[, nodes]
      expect_true(all(tree[, 1] == 1), info = m$name)           # the root
      expect_true(all(tree[cbind(1:150, leaves[, b])] == 1), info = m$name)
      # a node holds the rows of its two children
      expect_equal(length(unique(leaves[, b])),
                   sum(!duplicated(as.matrix(tree))), info = m$name)
    }
  }
})

test_that("neighbour graphs match scikit-learn", {
  skip_if_not_installed("Matrix")
  X <- cars[, c("wt", "drat")]
  nn <- NearestNeighbors$new(n_neighbors = 4, radius = 0.6)$fit(X)
  q <- X[1:5, ] + 0.01
  for (mode in c("connectivity", "distance")) {
    mref(as.matrix(nn$kneighbors_graph(q, mode = mode)),
         paste0("knn_graph_", mode))
    mref(as.matrix(nn$kneighbors_graph(mode = mode)),
         paste0("knn_graph_self_", mode))
    mref(as.matrix(nn$radius_neighbors_graph(q, mode = mode)),
         paste0("radius_graph_", mode))
    mref(as.matrix(nn$radius_neighbors_graph(radius = 0.4, mode = mode)),
         paste0("radius_graph_self_", mode))
  }
  expect_error(nn$kneighbors_graph(q, mode = "both"), "mode must be")
  knn <- KNeighborsClassifier$new()$fit(flowers, species)
  expect_identical(dim(knn$kneighbors_graph(flowers[1:2, ], 3)), c(2L, 150L))
  expect_null(knn$radius_neighbors_graph)
  lof <- LocalOutlierFactor$new(n_neighbors = 5)$fit(flowers)
  expect_equal(unique(Matrix::rowSums(lof$kneighbors_graph())), 5)
  expect_equal(nrow(nn$radius_neighbors_graph(q, radius = 1e-9)), 5)
})

test_that("elastic net paths match scikit-learn", {
  y0 <- mpg - mean(mpg)
  p <- ElasticNet$new()$path(scaled_cars, y0, l1_ratio = 0.7, n_alphas = 6,
                             eps = 0.01, tol = 1e-12, max_iter = 1e5)
  mref(p$alphas, "enet_alphas")
  mref(p$coefs, "enet_coefs", 1e-6)
  expect_true(all(p$dual_gaps < 1e-6))
  expect_identical(rownames(p$coefs), colnames(cars))
  p <- LassoCV$new()$path(scaled_cars, y0, alphas = c(0.1, 2, 0.5),
                          tol = 1e-12, max_iter = 1e5)
  mref(p$alphas, "lasso_alphas")
  mref(p$coefs, "lasso_coefs", 1e-6)
  Y <- scaled_cars[, c("qsec", "disp")]
  p <- MultiTaskElasticNet$new()$path(
    scaled_cars[, 3:5], Y, n_alphas = 4, eps = 0.05, tol = 1e-12,
    max_iter = 1e5)
  mref(p$alphas, "multi_alphas")
  mref(p$coefs[, , 2], "multi_coefs_1", 1e-6)
  mref(p$coefs[, , 4], "multi_coefs_4", 1e-6)
  expect_error(MultiTaskLasso$new()$path(scaled_cars, y0), "needs a numeric")
  expect_error(Lasso$new()$path(scaled_cars, y0, alphas = -1), "non-negative")
})

test_that("the steps of MinCovDet can be run again", {
  X <- scaled_cars[, 1:4]
  for (new in list(MinCovDet, EllipticEnvelope)) {
    mcd <- new$new(random_state = 0)$fit(X)
    mref(mcd$dist_, "mcd_dist_0", 1e-7)
    mref(mcd$correct_covariance(X), "mcd_corrected", 1e-8)
    mref(mcd$dist_, "mcd_dist_1", 1e-7)
    r <- mcd$reweight_covariance(X)
    mref(r$location, "mcd_location")
    mref(r$covariance, "mcd_reweighted")
    mref(as.numeric(r$support), "mcd_support")
    mref(mcd$covariance_, "mcd_covariance")
    mref(mcd$dist_, "mcd_dist_2", 1e-7)
  }
  expect_error(mcd$reweight_covariance(X[1:9, ]), "fitted on")
  expect_error(MinCovDet$new()$correct_covariance(X), "Call fit first")
})

test_that("Gaussian process samples have the predicted mean and covariance", {
  gp <- GaussianProcessRegressor$new(0.8, 2, 0.1, optimizer = NULL,
                                     normalize_y = TRUE)
  at <- matrix(c(2, 2.2, 4.5))
  prior <- gp$sample_y(at, 20000)
  expect_equal(stats::var(t(prior))[1, 1], 2.1, tolerance = 0.05)
  gp$fit(cars[, "wt", drop = FALSE], mpg)
  colnames(at) <- "wt"
  S <- gp$sample_y(at, 20000, random_state = 3)
  expect_identical(dim(S), c(3L, 20000L))
  mref(rowMeans(S), "gp_mean", 0.15)
  mref(stats::cov(t(S)), "gp_cov", 0.15)
  expect_identical(gp$sample_y(at, 2), gp$sample_y(at, 2))
})

test_that("stacking and self-training pass decision scores on", {
  members <- list(nb = GaussianNB$new(), lda = LinearDiscriminantAnalysis$new())
  stack <- StackingClassifier$new(members, RidgeClassifier$new())
  expect_error(stack$decision_function(query), "Call fit first")
  mref(stack$fit(flowers, species)$decision_function(query), "stack_decision")
  expect_null(StackingClassifier$new(members, GaussianNB$new())$
                decision_function)
  self <- SelfTrainingClassifier$new(LinearDiscriminantAnalysis$new())
  self$fit(flowers, species)
  expect_equal(self$decision_function(query),
               self$estimator_$decision_function(query))
  expect_null(SelfTrainingClassifier$new(GaussianNB$new())$decision_function)
})

test_that("output feature names match scikit-learn or transform()", {
  table <- utils::read.csv(test_path("fixtures", "methods_feature_names.csv"))
  expected <- split(table$feature, table$name)
  plain <- function(X) unname(X)
  counts <- abs(plain(flowers))
  members <- list(nb = GaussianNB$new(), r = RidgeClassifier$new())
  # these name their columns in R's way
  in_r_style <- c("PCA", "IncrementalPCA", "SparsePCA", "TruncatedSVD",
                  "FactorAnalysis", "FastICA", "Isomap",
                  "LocallyLinearEmbedding", "StackingClassifier",
                  "StackingRegressor")
  three <- plain(cars[, 1:3])
  pair <- plain(cars[, 4:5])
  cases <- list(
    list(KMeans$new(3)), list(BisectingKMeans$new(3)),
    list(MiniBatchKMeans$new(3)), list(FeatureAgglomeration$new(2)),
    list(PCA$new(2)), list(IncrementalPCA$new(2)), list(KernelPCA$new(3)),
    list(TruncatedSVD$new(2)), list(FactorAnalysis$new(2)),
    list(FastICA$new(2)), list(NMF$new(2), counts),
    list(LatentDirichletAllocation$new(3), counts), list(SparsePCA$new(2)),
    list(DictionaryLearning$new(3)), list(SparseCoder$new(diag(4))),
    list(Isomap$new(n_components = 3)),
    list(LocallyLinearEmbedding$new(n_components = 2)),
    list(TSNE$new(random_state = 0, max_iter = 250), plain(flowers[1:40, ])),
    list(KNeighborsTransformer$new(), plain(flowers[1:9, ])),
    list(RadiusNeighborsTransformer$new(), plain(flowers[1:9, ])),
    list(PLSRegression$new(2), plain(cars), mpg), list(CCA$new(1), three, pair),
    list(PLSSVD$new(2), three, pair), list(StandardScaler$new()),
    list(SimpleImputer$new(add_indicator = TRUE), plain(air)),
    list(OneHotEncoder$new(drop = "if_binary"), plain(cars[, c("cyl", "am")])),
    list(StackingClassifier$new(members, passthrough = TRUE), plain(flowers),
         species),
    list(StackingRegressor$new(list(r = Ridge$new())), plain(cars), mpg))
  for (case in cases) {
    m <- case[[1]]
    X <- if (length(case) > 1) case[[2]] else plain(flowers)
    suppressWarnings(if (length(case) > 2) m$fit(X, case[[3]]) else m$fit(X))
    got <- m$get_feature_names_out()
    if (m$name %in% in_r_style) {
      expect_identical(got, colnames(m$transform(X)), info = m$name)
      expect_length(got, length(expected[[m$name]]))
      next
    }
    want <- expected[[m$name]]
    if (m$name == "OneHotEncoder") want <- sub("[.]0$", "", want)
    expect_identical(got, want, info = m$name)
  }
  pipe <- Pipeline$new(list(SimpleImputer$new(add_indicator = TRUE),
                            StandardScaler$new()))$fit(plain(air))
  expect_identical(pipe$get_feature_names_out(c("a", "b", "c")),
                   expected$pipeline)
})

test_that("feature names follow a pipeline and are checked", {
  scaler <- StandardScaler$new()$fit(flowers)
  expect_identical(scaler$get_feature_names_out(), colnames(flowers))
  expect_error(scaler$get_feature_names_out(letters[1:4]), "must match")
  expect_error(StandardScaler$new()$get_feature_names_out(), "Call fit first")
  # the scaler's input columns are the components, whatever R calls them
  pipe <- Pipeline$new(list(PCA$new(3), StandardScaler$new(),
                            SelectKBest$new(k = 2)))$fit(flowers, species)
  expect_length(pipe$get_feature_names_out(), 2)
  expect_match(pipe$get_feature_names_out(), "^PC[1-3]$")
  model <- Pipeline$new(list(StandardScaler$new(), LogisticRegression$new()))
  expect_error(model$fit(flowers, species)$get_feature_names_out(),
               "logisticregression has no get_feature_names_out")
  lda <- Pipeline$new(list(StandardScaler$new(),
                           LinearDiscriminantAnalysis$new()))
  Z <- lda$fit_transform(flowers, species)
  expect_identical(colnames(Z), lda$get_feature_names_out())
  expect_equal(lda$transform(flowers), Z)
  km <- Pipeline$new(list(StandardScaler$new(),
                          KMeans$new(3, random_state = 1)))
  prep <- ColumnTransformer$new(list(list("pca", PCA$new(2), 1:4)))
  expect_identical(prep$fit(flowers)$get_feature_names_out(),
                   c("pca__PC1", "pca__PC2"))
  labels <- km$fit_predict(flowers)
  expect_identical(labels, km$steps_$kmeans$labels_)
  search <- GridSearchCV$new(lda, list(
    lineardiscriminantanalysis__n_components = 1:2), cv = 3)
  expect_identical(nrow(search$fit(flowers, species)$transform(query)),
                   nrow(query))
})

test_that("discriminant analysis copes with collinear features", {
  X <- cbind(flowers, total = rowSums(flowers))
  lda <- LinearDiscriminantAnalysis$new()
  expect_equal(lda$fit(X, species)$decision_function(X),
               LinearDiscriminantAnalysis$new()$fit(flowers, species)$
                 decision_function(flowers), tolerance = 1e-6)
})
