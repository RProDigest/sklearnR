# OPTICS, HDBSCAN, Birch, Gaussian mixtures and spectral biclustering against
# data-raw/sklearn_reference_cluster_mixture.py

cm_ref <- function(name) ref(paste0("cluster_mixture_", name))
cm_expect <- function(object, name, tolerance = 1e-8) {
  expect_ref(object, paste0("cluster_mixture_", name), tolerance)
}
# relative to the largest reference value, for precisions that run large
cm_expect_rel <- function(object, name, tolerance) {
  expected <- cm_ref(name)
  object <- unname(object)
  if (!is.matrix(expected)) object <- as.vector(object)
  expect_identical(dim(object), dim(expected))
  expect_lt(max(abs(object - expected)) / max(abs(expected)), tolerance)
}
cm_finite <- function(x) ifelse(is.infinite(x), -1, x)
# (k, d, d) arrays as the (k * d, d) matrices the reference script writes
cm_stack <- function(a) {
  if (length(dim(a)) != 3) return(as.matrix(a))
  do.call(rbind, lapply(seq_len(dim(a)[1]), function(j) a[j, , ]))
}
cm_fixture <- function(name) {
  unname(as.matrix(utils::read.csv(
    test_path("fixtures", paste0("cluster_mixture_", name, ".csv")),
    header = FALSE)))
}
# TRUE when the fitted biclusters are exactly the planted ones (consensus
# score 1)
cm_same_biclusters <- function(model, rows, cols) {
  key <- function(r, c) {
    apply(cbind(r, c) != 0, 1, function(x) paste(which(x), collapse = ","))
  }
  nrow(model$rows_) == nrow(rows) &&
    setequal(key(model$rows_, model$columns_), key(rows, cols))
}

test_that("OPTICS matches scikit-learn", {
  cases <- list(
    optics_iris = list(flowers, list()),
    optics_xi = list(scaled_cars, list(min_samples = 3, xi = 0.1,
                                       min_cluster_size = 0.1,
                                       predecessor_correction = FALSE)),
    optics_dbscan = list(scaled_cars, list(min_samples = 3, max_eps = 3,
                                           cluster_method = "dbscan",
                                           eps = 1.5)),
    optics_manhattan = list(flowers, list(min_samples = 8, p = 1, max_eps = 2)),
    optics_frac = list(flowers, list(min_samples = 0.05, xi = 0.02)))
  for (name in names(cases)) {
    m <- do.call(OPTICS$new, cases[[name]][[2]])$fit(cases[[name]][[1]])
    cm_expect(m$labels_, paste0(name, "_labels"))
    cm_expect(cm_finite(m$reachability_), paste0(name, "_reach"), 1e-12)
    cm_expect(cm_finite(m$core_distances_), paste0(name, "_core"), 1e-12)
    # sklearnR counts rows and positions from 1 and marks "none" with NA;
    # scikit-learn counts from 0 and uses -1
    cm_expect(m$ordering_ - 1L, paste0(name, "_ordering"))
    cm_expect(ifelse(is.na(m$predecessor_), -1L, m$predecessor_ - 1L),
              paste0(name, "_predecessor"))
    if (!is.null(m$cluster_hierarchy_)) {
      cm_expect(m$cluster_hierarchy_ - 1L, paste0(name, "_hierarchy"))
    }
  }
  expect_identical(OPTICS$new()$fit_predict(flowers),
                   OPTICS$new()$fit(flowers)$labels_)
})

test_that("OPTICS takes precomputed distances and checks its settings", {
  D <- as.matrix(stats::dist(flowers))
  a <- OPTICS$new(metric = "precomputed")$fit(D)
  b <- OPTICS$new()$fit(flowers)
  expect_identical(a$labels_, b$labels_)
  expect_identical(a$ordering_, b$ordering_)
  m <- OPTICS$new()
  expect_identical(m$clone()$set_params(min_samples = 10)$fit(flowers)$labels_,
                   OPTICS$new(min_samples = 10)$fit(flowers)$labels_)
  expect_null(m$labels_)
  expect_error(OPTICS$new(min_samples = 200)$fit(flowers), "no greater")
  expect_error(OPTICS$new(min_samples = 1)$fit(flowers), "at least 2")
  expect_error(OPTICS$new(cluster_method = "kmeans")$fit(flowers), "xi")
  expect_error(OPTICS$new(cluster_method = "dbscan", max_eps = 1,
                          eps = 2)$fit(flowers), "max_eps")
  expect_error(OPTICS$new(metric = "hamming")$fit(flowers), "metric")
  expect_error(OPTICS$new(xi = 2)$fit(flowers), "xi")
  expect_warning(OPTICS$new(max_eps = 0)$fit(flowers), "reachability")
})

test_that("HDBSCAN matches scikit-learn", {
  cases <- list(
    hdbscan_iris = list(flowers, list()),
    hdbscan_leaf = list(flowers, list(min_cluster_size = 10,
                                      cluster_selection_method = "leaf")),
    hdbscan_cars = list(scaled_cars, list(min_cluster_size = 3,
                                          min_samples = 2)),
    hdbscan_single = list(scaled_cars, list(min_cluster_size = 4,
                                            allow_single_cluster = TRUE)),
    hdbscan_eps = list(flowers, list(cluster_selection_epsilon = 0.5)),
    hdbscan_epsleaf = list(flowers, list(min_cluster_size = 6,
                                         cluster_selection_epsilon = 0.4,
                                         cluster_selection_method = "leaf")),
    hdbscan_max = list(scaled_cars, list(min_cluster_size = 2,
                                         max_cluster_size = 5)),
    hdbscan_alpha = list(flowers, list(alpha = 1.5, min_samples = 3)),
    hdbscan_brute = list(flowers, list(alpha = 1.5, min_samples = 3,
                                       algorithm = "brute")),
    hdbscan_manhattan = list(scaled_cars, list(min_cluster_size = 3,
                                               metric = "manhattan")),
    hdbscan_cosine = list(scaled_cars, list(min_cluster_size = 3,
                                            metric = "cosine")),
    hdbscan_minkowski = list(flowers, list(metric = "minkowski",
                                           metric_params = list(p = 3))))
  for (name in names(cases)) {
    m <- do.call(HDBSCAN$new, cases[[name]][[2]])$fit(cases[[name]][[1]])
    cm_expect(m$labels_, paste0(name, "_labels"))
    cm_expect(m$probabilities_, paste0(name, "_prob"), 1e-10)
  }
  m <- HDBSCAN$new(store_centers = "both")$fit(flowers)
  cm_expect(m$centroids_, "hdbscan_centroids", 1e-12)
  cm_expect(m$medoids_, "hdbscan_medoids", 1e-12)
  cm_expect(m$dbscan_clustering(0.5, min_cluster_size = 5), "hdbscan_cut")
})

test_that("HDBSCAN sets aside rows with missing or infinite values", {
  gappy <- flowers
  gappy[c(4, 41), 2] <- NaN
  gappy[101, 3] <- Inf
  m <- HDBSCAN$new()$fit(gappy)
  cm_expect(m$labels_, "hdbscan_gappy_labels")
  cm_expect(ifelse(is.nan(m$probabilities_), -1, m$probabilities_),
            "hdbscan_gappy_prob", 1e-10)
  cm_expect(m$dbscan_clustering(0.5), "hdbscan_gappy_cut")
})

test_that("HDBSCAN checks its settings", {
  D <- as.matrix(stats::dist(flowers))
  expect_true(same_partition(HDBSCAN$new(metric = "precomputed")$fit(D)$labels_,
                             HDBSCAN$new()$fit(flowers)$labels_))
  expect_error(HDBSCAN$new(min_cluster_size = 1)$fit(flowers), "at least 2")
  expect_error(HDBSCAN$new(min_samples = 151)$fit(flowers), "at most")
  expect_error(HDBSCAN$new(cluster_selection_method = "top")$fit(flowers),
               "eom")
  expect_error(HDBSCAN$new(metric = "precomputed",
                           store_centers = "centroid")$fit(D), "precomputed")
  expect_error(HDBSCAN$new(metric = "cosine",
                           algorithm = "kd_tree")$fit(flowers), "brute")
  expect_error(HDBSCAN$new()$dbscan_clustering(0.5), "fit")
  m <- HDBSCAN$new(min_cluster_size = 10)
  expect_identical(m$clone()$fit(flowers)$labels_, m$fit(flowers)$labels_)
  m$set_params(min_cluster_size = 20)
  expect_identical(m$params$min_cluster_size, 20)
})

test_that("Birch matches scikit-learn", {
  m <- Birch$new()$fit(flowers)
  cm_expect(m$subcluster_centers_, "birch_centres", 1e-12)
  cm_expect(m$subcluster_labels_, "birch_sublabels")
  cm_expect(m$labels_, "birch_labels")
  cm_expect(m$predict(query), "birch_predict")
  cm_expect(m$transform(query), "birch_transform", 1e-12)
  expect_identical(m$fit_predict(flowers), m$labels_)
  # The two node-splitting cases below meet distances that tie exactly in
  # theory; on macOS rounding breaks those ties another way than on the
  # machine that wrote the scikit-learn results, so another tree is grown.
  skip_on_os("mac")
  m <- Birch$new(threshold = 15, branching_factor = 3,
                 n_clusters = NULL)$fit(cars)
  cm_expect(m$subcluster_centers_, "birch_split_centres", 1e-10)
  cm_expect(m$labels_, "birch_split_labels")
  m <- Birch$new(threshold = 0.3, branching_factor = 4,
                 n_clusters = 5)$fit(flowers)
  cm_expect(m$subcluster_centers_, "birch_deep_centres", 1e-12)
  cm_expect(m$labels_, "birch_deep_labels")
})

test_that("Birch learns in batches and reclusters", {
  m <- Birch$new(threshold = 0.4, branching_factor = 5)
  for (rows in split(1:150, rep(1:3, each = 50))) m$partial_fit(flowers[rows, ])
  cm_expect(m$subcluster_centers_, "birch_partial_centres", 1e-12)
  cm_expect(m$labels_, "birch_partial_labels")
  m$set_params(n_clusters = 4)$partial_fit()
  cm_expect(m$subcluster_labels_, "birch_partial_sublabels")
  hc <- AgglomerativeClustering$new(3)
  b <- Birch$new(n_clusters = hc)$fit(flowers)
  expect_true(same_partition(b$subcluster_labels_, cm_ref("birch_sublabels")))
  expect_null(hc$labels_)
  expect_identical(dim(Birch$new()$fit_transform(flowers)),
                   c(150L, nrow(b$subcluster_centers_)))
  expect_warning(Birch$new(threshold = 10, n_clusters = 3)$fit(flowers),
                 "fewer than")
  expect_null(Birch$new(compute_labels = FALSE)$fit(flowers)$labels_)
  expect_error(Birch$new(branching_factor = 1)$fit(flowers), "branching")
  expect_error(Birch$new(n_clusters = "three")$fit(flowers), "n_clusters")
  expect_error(Birch$new()$partial_fit(), "fit")
  expect_error(Birch$new()$fit(flowers)$predict(cars), "changed")
  expect_identical(m$clone()$fit(flowers)$params$n_clusters, 4)
})

test_that("GaussianMixture matches scikit-learn from a fixed start", {
  cv <- stats::cov(flowers) / 4
  starts <- list(
    full = aperm(array(solve(cv), c(4, 4, 3)), c(3, 1, 2)),
    tied = solve(cv),
    diag = matrix(1 / diag(cv), 3, 4, byrow = TRUE),
    spherical = rep(1 / mean(diag(cv)), 3))
  onehot <- diag(3)[as.integer(species), ]
  some <- flowers[seq(1, 150, 5), ]
  for (kind in names(starts)) {
    for (resp in c(FALSE, TRUE)) {
      m <- if (resp) {
        GaussianMixture$new(3, covariance_type = kind, init_params = onehot,
                            tol = 1e-10, max_iter = 1000)
      } else {
        GaussianMixture$new(3, covariance_type = kind,
                            weights_init = c(0.3, 0.3, 0.4),
                            means_init = flowers[c(1, 51, 101), ],
                            precisions_init = starts[[kind]], tol = 1e-10,
                            max_iter = 1000)
      }
      m$fit(flowers)
      name <- paste0(if (resp) "gmm_resp_" else "gmm_", kind)
      cm_expect(m$weights_, paste0(name, "_weights"), 1e-10)
      cm_expect(m$means_, paste0(name, "_means"), 1e-10)
      cm_expect(cm_stack(m$covariances_), paste0(name, "_cov"), 1e-10)
      cm_expect_rel(cm_stack(m$precisions_),
                paste0(name, "_prec"), 1e-10)
      cm_expect(cm_stack(m$precisions_cholesky_), paste0(name, "_chol"), 1e-9)
      cm_expect(c(m$converged_, m$n_iter_, m$lower_bound_),
                paste0(name, "_info"), 1e-10)
      cm_expect(m$predict_proba(some), paste0(name, "_proba"), 1e-9)
      cm_expect(m$score_samples(some), paste0(name, "_score_samples"), 1e-9)
      cm_expect(m$predict(flowers), paste0(name, "_predict"))
      if (!resp) {
        cm_expect(c(m$score(flowers), m$aic(flowers), m$bic(flowers)),
                  paste0(name, "_ic"), 1e-9)
        cm_expect(m$lower_bounds_, paste0(name, "_bounds"), 1e-10)
      }
    }
  }
  expect_identical(m$fit_predict(flowers), m$predict(flowers))
})

test_that("GaussianMixture warm starts as scikit-learn does", {
  m <- GaussianMixture$new(2, covariance_type = "diag", reg_covar = 0.1,
                           means_init = scaled_cars[1:2, ],
                           weights_init = c(0.5, 0.5),
                           precisions_init = matrix(1, 2, 10), max_iter = 4,
                           tol = 0, warm_start = TRUE)
  expect_warning(m$fit(scaled_cars), "converge")
  expect_warning(m$fit(scaled_cars), "converge")
  cm_expect(m$means_, "gmm_warm_means", 1e-10)
  cm_expect(m$covariances_, "gmm_warm_cov", 1e-10)
  cm_expect(c(m$converged_, m$n_iter_, m$lower_bound_), "gmm_warm_info", 1e-10)
})

test_that("GaussianMixture random starts are seeded and near scikit-learn", {
  skip_on_cran()
  for (init in c("kmeans", "k-means++", "random_from_data", "random")) {
    a <- GaussianMixture$new(3, init_params = init, n_init = 5,
                             random_state = 0)$fit(flowers)
    b <- GaussianMixture$new(3, init_params = init, n_init = 5,
                             random_state = 0)$fit(flowers)
    expect_identical(a$means_, b$means_)
    tag <- sub("\\+\\+", "pp", gsub("-", "", init))
    expect_lt(abs(a$lower_bound_ - cm_ref(paste0("gmm_lb_", tag))),
              if (init == "random") 0.01 else 0.002)
  }
  s <- a$sample(400)
  expect_identical(dim(s$X), c(400L, 4L))
  expect_identical(s, a$sample(400))
  expect_setequal(unique(s$y), 0:2)
  expect_lt(max(abs(colMeans(s$X) - colMeans(flowers))), 0.3)
})

test_that("GaussianMixture checks its settings", {
  expect_error(GaussianMixture$new(3, covariance_type = "banded")$fit(flowers),
               "covariance_type")
  expect_error(GaussianMixture$new(200)$fit(flowers), "n_components")
  expect_error(GaussianMixture$new(2, weights_init = c(0.5, 0.6))$fit(flowers),
               "sum to 1")
  expect_error(GaussianMixture$new(2, means_init = flowers[1:3, ])$fit(flowers),
               "shape")
  expect_error(GaussianMixture$new(2, covariance_type = "diag",
                                   precisions_init = rep(1, 2))$fit(flowers),
               "shape")
  expect_error(GaussianMixture$new(2, init_params = diag(2))$fit(flowers),
               "responsibilities")
  expect_error(GaussianMixture$new(2, init_params = "spectral")$fit(flowers),
               "init_params")
  expect_error(GaussianMixture$new(2)$predict(flowers), "fit")
  m <- GaussianMixture$new(2, random_state = 1)
  expect_equal(m$clone()$set_params(n_components = 3)$fit(flowers)$means_,
               GaussianMixture$new(3, random_state = 1)$fit(flowers)$means_)
})

test_that("BayesianGaussianMixture matches scikit-learn from a fixed start", {
  onehot <- diag(3)[as.integer(species), ]
  some <- flowers[seq(1, 150, 5), ]
  check <- function(m, name) {
    cm_expect(m$weights_, paste0(name, "_weights"), 1e-10)
    cm_expect(m$means_, paste0(name, "_means"), 1e-10)
    cm_expect(cm_stack(m$covariances_), paste0(name, "_cov"), 1e-10)
    cm_expect_rel(cm_stack(m$precisions_),
              paste0(name, "_prec"), 1e-10)
    cm_expect(cm_stack(m$precisions_cholesky_), paste0(name, "_chol"), 1e-9)
    cm_expect(c(m$converged_, m$n_iter_, m$lower_bound_), paste0(name, "_info"),
              1e-8)
    cm_expect(m$predict_proba(some), paste0(name, "_proba"), 1e-9)
    cm_expect(m$score_samples(some), paste0(name, "_score_samples"), 1e-9)
    cm_expect(m$predict(flowers), paste0(name, "_predict"))
  }
  for (prior in c("process", "distribution")) {
    for (kind in c("full", "tied", "diag", "spherical")) {
      name <- paste0("bgmm_", prior, "_", kind)
      m <- BayesianGaussianMixture$new(
        n_components = 3, covariance_type = kind,
        weight_concentration_prior_type = paste0("dirichlet_", prior),
        init_params = onehot, tol = 1e-6, max_iter = 1000)$fit(flowers)
      check(m, name)
      wc <- m$weight_concentration_
      cm_expect(if (is.list(wc)) do.call(rbind, wc) else wc,
                paste0(name, "_wc"), 1e-9)
      cm_expect(m$mean_precision_, paste0(name, "_meanprec"), 1e-9)
      cm_expect(m$degrees_of_freedom_, paste0(name, "_dof"), 1e-9)
      cm_expect(m$covariance_prior_, paste0(name, "_cov_prior"), 1e-12)
    }
  }
  priors <- list(full = diag(4) * 0.3, diag = rep(0.3, 4), spherical = 0.3,
                 tied = diag(4) * 0.3)
  for (kind in names(priors)) {
    m <- BayesianGaussianMixture$new(
      n_components = 3, covariance_type = kind,
      covariance_prior = priors[[kind]], weight_concentration_prior = 0.5,
      mean_precision_prior = 0.2, mean_prior = colMeans(flowers) + 0.1,
      degrees_of_freedom_prior = 6, reg_covar = 1e-4, init_params = onehot,
      tol = 1e-6, max_iter = 1000)$fit(flowers)
    check(m, paste0("bgmm_prior_", kind))
  }
  expect_equal(m$mean_prior_, colMeans(flowers) + 0.1)
  expect_identical(m$degrees_of_freedom_prior_, 6)
})

test_that("BayesianGaussianMixture prunes surplus components", {
  skip_on_cran()
  bgmm <- function() {
    BayesianGaussianMixture$new(n_components = 6, n_init = 3,
                                random_state = 0, max_iter = 500)$fit(flowers)
  }
  a <- bgmm()
  b <- bgmm()
  expect_identical(a$weights_, b$weights_)
  expect_gt(a$lower_bound_, cm_ref("bgmm_lb_kmeans") - 10)
  w <- sort(a$weights_, decreasing = TRUE)
  expect_lt(max(abs(w[1:2] - cm_ref("bgmm_weights_kmeans")[1:2])), 0.05)
  expect_lt(sum(w[5:6]), 0.02)
  expect_null(a$bic)
})

test_that("BayesianGaussianMixture checks its priors", {
  expect_error(BayesianGaussianMixture$new(
    weight_concentration_prior_type = "pitman_yor")$fit(flowers), "dirichlet")
  expect_error(BayesianGaussianMixture$new(
    degrees_of_freedom_prior = 2)$fit(flowers), "greater than 3")
  expect_error(BayesianGaussianMixture$new(
    mean_prior = c(1, 2))$fit(flowers), "shape")
  expect_error(BayesianGaussianMixture$new(
    covariance_type = "diag", covariance_prior = rep(-1, 4))$fit(flowers),
    "positive")
  expect_error(BayesianGaussianMixture$new(
    covariance_prior = -diag(4))$fit(flowers), "positive definite")
})

test_that("spectral biclustering recovers planted biclusters", {
  expect_identical(cm_ref("cocluster_consensus"), 1)
  X <- cm_fixture("biclusters")
  rows <- cm_fixture("biclusters_rows")
  cols <- cm_fixture("biclusters_cols")
  for (svd in c("randomized", "arpack")) {
    m <- SpectralCoclustering$new(4, svd_method = svd, random_state = 0)$fit(X)
    expect_true(cm_same_biclusters(m, rows, cols))
  }
  m2 <- SpectralCoclustering$new(4, mini_batch = TRUE, random_state = 0)$fit(X)
  expect_true(cm_same_biclusters(m2, rows, cols))
  a <- SpectralCoclustering$new(4, random_state = 3)$fit(X)
  b <- SpectralCoclustering$new(4, random_state = 3)$fit(X)
  expect_identical(a$row_labels_, b$row_labels_)
  idx <- m$get_indices(0)
  expect_identical(idx[[1]], which(m$rows_[1, ]))
  expect_identical(m$get_shape(0), lengths(idx))
  expect_identical(m$get_submatrix(0, X), X[idx[[1]], idx[[2]], drop = FALSE])
  expect_identical(m$biclusters_, list(m$rows_, m$columns_))

  X <- cm_fixture("checkerboard")
  rows <- cm_fixture("checkerboard_rows")
  cols <- cm_fixture("checkerboard_cols")
  for (method in c("bistochastic", "scale", "log")) {
    expect_identical(cm_ref(paste0("bicluster_consensus_", method)), 1)
    m <- SpectralBiclustering$new(c(4, 3), method = method,
                                  random_state = 0)$fit(X)
    expect_true(cm_same_biclusters(m, rows, cols))
  }
  m <- SpectralBiclustering$new(c(4, 3), svd_method = "arpack",
                                mini_batch = TRUE, random_state = 0)$fit(X)
  expect_true(cm_same_biclusters(m, rows, cols))
  expect_identical(dim(m$rows_), c(12L, 120L))
})

test_that("spectral biclustering checks its settings", {
  X <- abs(matrix(stats::rnorm(200), 20)) + 1
  expect_error(SpectralBiclustering$new(n_best = 7)$fit(X), "n_best")
  expect_error(SpectralBiclustering$new(method = "rank")$fit(X), "method")
  expect_error(SpectralBiclustering$new(c(2, 3, 4))$fit(X), "n_clusters")
  expect_error(SpectralCoclustering$new(30)$fit(X), "n_clusters")
  expect_error(SpectralCoclustering$new(2, svd_method = "lanczos")$fit(X),
               "svd_method")
  m <- SpectralCoclustering$new(2, random_state = 0)$fit(X)
  expect_error(m$get_indices(2), "from 0 to 1")
  expect_error(SpectralCoclustering$new()$get_indices(0), "fit")
  expect_identical(m$clone()$set_params(n_clusters = 3)$params$n_clusters, 3)
})
