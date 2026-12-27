co_blobs <- as.matrix(utils::read.csv(
  test_path("fixtures", "covariance_outliers_blobs.csv")))
blobs <- co_blobs[, 1:3]
planted <- co_blobs[, 4]
co_ref <- function(name) ref(paste0("covariance_outliers_", name))
co_expect <- function(object, name, tolerance = 1e-10) {
  expect_ref(object * 1, paste0("covariance_outliers_", name), tolerance)
}
co_auc <- function(score, y) {
  r <- rank(score)
  pos <- sum(y == 1)
  (sum(r[y == 1]) - pos * (pos + 1) / 2) / (pos * sum(y == 0))
}

test_that("seeded draws follow NumPy's legacy RandomState stream", {
  r <- co_rng(42)
  expect_ref(r$double(5), "covariance_outliers_rng_uniform", 1e-15)
  expect_ref(r$gauss(5), "covariance_outliers_rng_normal", 1e-15)
  expect_ref(r$permutation(12), "covariance_outliers_rng_permutation", 0.5)
  expect_ref(r$randint(7, 6), "covariance_outliers_rng_randint", 0.5)
})

test_that("empirical and shrunk covariances match scikit-learn", {
  m <- EmpiricalCovariance$new()$fit(flowers)
  co_expect(m$covariance_, "emp_cov", 1e-12)
  co_expect(m$precision_, "emp_prec", 1e-10)
  co_expect(m$mahalanobis(query), "emp_maha", 1e-10)
  co_expect(m$error_norm(diag(4)), "emp_error_frob", 1e-12)
  co_expect(m$error_norm(diag(4), "spectral", scaling = FALSE,
                         squared = FALSE), "emp_error_spec", 1e-12)
  co_expect(EmpiricalCovariance$new()$fit(flowers[1:100, ])$
              score(flowers[101:150, ]), "emp_score", 1e-10)
  co_expect(EmpiricalCovariance$new(assume_centered = TRUE)$fit(flowers)$
              covariance_, "emp_centred_cov", 1e-12)
  m <- ShrunkCovariance$new(shrinkage = 0.3)$fit(scaled_cars)
  co_expect(m$covariance_, "shrunk_cov", 1e-12)
  co_expect(m$score(scaled_cars), "shrunk_score", 1e-10)
  expect_null(EmpiricalCovariance$new(store_precision = FALSE)$fit(flowers)$
                precision_)
  expect_equal(EmpiricalCovariance$new(store_precision = FALSE)$
                 fit(flowers)$get_precision(), unname(solve(cov(flowers) *
                                                       149 / 150)),
               ignore_attr = TRUE, tolerance = 1e-10)
})

test_that("Ledoit-Wolf and OAS match scikit-learn", {
  for (name in c("lw", "oas")) {
    E <- if (name == "lw") LedoitWolf else OAS
    m <- E$new()$fit(scaled_cars[, 1:6] + cars[, 1:6])
    co_expect(m$covariance_, paste0(name, "_cov"), 1e-9)
    co_expect(m$shrinkage_, paste0(name, "_shrinkage"), 1e-14)
    co_expect(m$precision_, paste0(name, "_prec"), 1e-12)
    m <- E$new()$fit(flowers)
    co_expect(m$shrinkage_, paste0(name, "_iris_shrinkage"), 1e-14)
    co_expect(m$mahalanobis(query), paste0(name, "_iris_maha"), 1e-10)
    co_expect(m$score(query), paste0(name, "_iris_score"), 1e-10)
    co_expect(E$new(assume_centered = TRUE)$fit(flowers)$covariance_,
              paste0(name, "_centred_cov"), 1e-12)
    one <- flowers[, 3, drop = FALSE]
    co_expect(E$new(assume_centered = TRUE)$fit(one)$covariance_,
              paste0(name, "_one_cov"), 1e-12)
    co_expect(E$new()$fit(one)$covariance_, paste0(name, "_one"), 1e-12)
  }
})

test_that("the covariance functions match scikit-learn's", {
  X <- cars[, 1:5]
  co_expect(empirical_covariance(X), "fun_emp", 1e-9)
  co_expect(shrunk_covariance(empirical_covariance(X), 0.2), "fun_shrunk",
            1e-9)
  lw <- ledoit_wolf(X)
  co_expect(lw$shrunk_cov, "fun_lw", 1e-9)
  co_expect(lw$shrinkage, "fun_lw_shrinkage", 1e-14)
  o <- oas(X)
  co_expect(o$shrunk_cov, "fun_oas", 1e-9)
  co_expect(o$shrinkage, "fun_oas_shrinkage", 1e-14)
  expect_identical(colnames(empirical_covariance(mtcars[1:3])),
                   c("mpg", "cyl", "disp"))
})

test_that("GraphicalLasso matches scikit-learn's coordinate descent", {
  cases <- list(gl = list(alpha = 0.2), gl_large = list(alpha = 0.5),
                gl_tight = list(alpha = 0.3, tol = 1e-12, enet_tol = 1e-12,
                                max_iter = 1000))
  for (name in names(cases)) {
    model <- do.call(GraphicalLasso$new, cases[[name]])
    if (name == "gl_large") {
      # scikit-learn stops at max_iter here too, with the same warning
      expect_warning(m <- model$fit(scaled_cars), "did not converge")
    } else {
      m <- model$fit(scaled_cars)
    }
    if (name == "gl_tight") {
      # With tol = 1e-12 the duality gap is close to rounding error, so the
      # iteration it stops at differs between computers; the converged
      # estimate agrees either way.
      co_expect(m$covariance_, paste0(name, "_cov"), 1e-10)
      co_expect(m$precision_, paste0(name, "_prec"), 1e-9)
      next
    }
    co_expect(m$covariance_, paste0(name, "_cov"), 1e-12)
    co_expect(m$precision_, paste0(name, "_prec"), 1e-11)
    expect_identical(m$n_iter_, as.integer(co_ref(paste0(name, "_n_iter"))))
    co_expect(m$costs_, paste0(name, "_costs"), 1e-10)
  }
  m <- GraphicalLasso$new(alpha = 0.05, tol = 1e-12, enet_tol = 1e-12,
                          max_iter = 1000)$fit(flowers)
  co_expect(m$covariance_, "gl_tight_iris_cov", 1e-10)
  co_expect(m$precision_, "gl_tight_iris_prec", 1e-9)
  co_expect(GraphicalLasso$new(alpha = 0.3, covariance = "precomputed")$
              fit(cor(flowers))$precision_, "gl_pre_prec", 1e-12)
  co_expect(GraphicalLasso$new(alpha = 0)$fit(flowers)$precision_,
            "gl_zero_prec", 1e-10)
  expect_warning(m <- GraphicalLasso$new(alpha = 0.1)$fit(flowers),
                 "did not converge")
  co_expect(m$precision_, "gl_iris_prec", 1e-8)
  co_expect(m$score(query), "gl_iris_score", 1e-10)
})

test_that("GraphicalLassoCV picks scikit-learn's alpha", {
  skip_on_cran()
  m <- GraphicalLassoCV$new()$fit(scaled_cars)
  co_expect(m$alpha_, "glcv_alpha", 1e-14)
  co_expect(m$cv_results_$alphas, "glcv_alphas", 1e-14)
  for (column in c("mean", "split0")) {
    got <- m$cv_results_[[paste0(column, "_test_score")]]
    want <- co_ref(paste0("glcv_", column))
    expect_identical(is.finite(got), is.finite(want))
    expect_lt(max(abs(got - want)[is.finite(want)]), 1e-9)
  }
  co_expect(m$precision_, "glcv_prec", 1e-10)
  expect_warning(m <- GraphicalLassoCV$new(alphas = c(0.02, 0.1, 0.3, 0.6),
                                          cv = 3)$fit(flowers),
                 "did not converge")
  co_expect(m$alpha_, "glcv_grid_alpha", 1e-14)
  co_expect(m$cv_results_$mean_test_score, "glcv_grid_mean", 1e-9)
  co_expect(m$covariance_, "glcv_grid_cov", 1e-10)
  expect_named(m$cv_results_, c("alphas", paste0("split", 0:2, "_test_score"),
                                "mean_test_score", "std_test_score"))
})

test_that("MinCovDet reproduces scikit-learn's FastMCD for the same seed", {
  sets <- list(blobs = blobs, cars = scaled_cars[, 1:4])
  for (name in names(sets)) {
    m <- MinCovDet$new(random_state = 0)$fit(sets[[name]])
    co_expect(m$raw_support_, paste0("mcd_", name, "_raw_support"), 0.5)
    co_expect(m$raw_location_, paste0("mcd_", name, "_raw_location"), 1e-12)
    co_expect(m$raw_covariance_, paste0("mcd_", name, "_raw_cov"), 1e-12)
    co_expect(m$location_, paste0("mcd_", name, "_location"), 1e-12)
    co_expect(m$covariance_, paste0("mcd_", name, "_cov"), 1e-12)
    co_expect(m$support_, paste0("mcd_", name, "_support"), 0.5)
    co_expect(m$dist_, paste0("mcd_", name, "_dist"), 1e-9)
  }
  for (seed in 0:4) {
    co_expect(MinCovDet$new(random_state = seed)$fit(blobs)$location_,
              sprintf("mcd_seed%d_location", seed), 1e-12)
  }
  m <- MinCovDet$new(random_state = 1, support_fraction = 0.8,
                     assume_centered = TRUE)$fit(blobs)
  co_expect(m$covariance_, "mcd_centred_cov", 1e-12)
  co_expect(m$dist_, "mcd_centred_dist", 1e-9)
  # one feature: the raw window has tied ends, which scikit-learn's sort breaks
  # its own way, but the reweighted estimate is the same
  m <- MinCovDet$new(random_state = 0)$fit(blobs[, 2, drop = FALSE])
  co_expect(m$location_, "mcd_one_location", 1e-12)
  co_expect(m$covariance_, "mcd_one_cov", 1e-12)
  co_expect(m$support_, "mcd_one_support", 0.5)
  co_expect(m$dist_, "mcd_one_dist", 1e-10)
})

test_that("MinCovDet's reweighting matches scikit-learn given its raw support", {
  support <- co_ref("mcd_blobs_raw_support") == 1
  raw <- list(location = colMeans(blobs[support, ]),
              covariance = co_empirical(blobs[support, ]),
              support = support)
  centred <- sweep(blobs, 2, raw$location)
  raw$dist <- rowSums((centred %*% co_pinvh(raw$covariance)) * centred)
  fit <- co_mcd_finish(blobs, raw, FALSE, TRUE)
  co_expect(fit$raw_location_, "mcd_blobs_raw_location", 1e-12)
  co_expect(fit$raw_covariance_, "mcd_blobs_raw_cov", 1e-12)
  co_expect(fit$location_, "mcd_blobs_location", 1e-12)
  co_expect(fit$covariance_, "mcd_blobs_cov", 1e-12)
  co_expect(fit$support_, "mcd_blobs_support", 0.5)
  co_expect(fit$dist_, "mcd_blobs_dist", 1e-9)
})

test_that("MinCovDet handles more than 500 rows as scikit-learn does", {
  skip_on_cran()
  big <- as.matrix(utils::read.csv(
    test_path("fixtures", "covariance_outliers_blobs_big.csv")))
  m <- MinCovDet$new(random_state = 0)$fit(big)
  co_expect(m$raw_location_, "mcd_big_raw_location", 1e-12)
  co_expect(m$raw_covariance_, "mcd_big_raw_cov", 1e-12)
  co_expect(m$location_, "mcd_big_location", 1e-12)
  co_expect(m$covariance_, "mcd_big_cov", 1e-12)
})

test_that("MinCovDet is reproducible and robust without a NumPy seed", {
  set.seed(3)
  a <- MinCovDet$new()$fit(blobs)$location_
  set.seed(3)
  b <- MinCovDet$new()$fit(blobs)$location_
  expect_identical(a, b)
  robust <- co_ref("mcd_blobs_location")
  expect_lt(max(abs(a - robust)), 0.05)
  expect_lt(max(abs(a - robust)),
            max(abs(colMeans(blobs) - robust)) / 2)
})

test_that("EllipticEnvelope matches scikit-learn", {
  m <- EllipticEnvelope$new(contamination = 0.05, random_state = 0)$fit(blobs)
  co_expect(m$offset_, "ee_offset", 1e-10)
  co_expect(m$decision_function(blobs), "ee_decision", 1e-9)
  co_expect(m$predict(blobs), "ee_predict", 0.5)
  co_expect(m$score(blobs, 1 - 2 * planted), "ee_score", 1e-12)
  expect_identical(m$fit_predict(blobs), m$predict(blobs))
  expect_equal(m$score_samples(blobs), -m$mahalanobis(blobs))
})

test_that("covariance estimators check their input and parameters", {
  expect_error(ShrunkCovariance$new(shrinkage = 2)$fit(flowers), "shrinkage")
  expect_error(GraphicalLasso$new(mode = "lars")$fit(flowers), "lars")
  expect_error(GraphicalLasso$new(alpha = -1)$fit(flowers), "alpha")
  expect_error(GraphicalLasso$new()$fit(flowers[, 1, drop = FALSE]),
               "two features")
  expect_error(GraphicalLassoCV$new(alphas = c(-1, 1))$fit(flowers), "alphas")
  expect_error(MinCovDet$new(support_fraction = 1.5)$fit(flowers),
               "support_fraction")
  expect_error(EllipticEnvelope$new(contamination = 0.7)$fit(flowers),
               "contamination")
  expect_error(EmpiricalCovariance$new()$mahalanobis(flowers), "fit first")
  expect_error(EmpiricalCovariance$new()$fit(iris), "numeric")
  m <- LedoitWolf$new()$fit(flowers)
  expect_error(m$mahalanobis(flowers[, 1:3]), "Feature")
  expect_error(m$error_norm(diag(4), norm = "nuclear"), "norms")
  expect_error(shrunk_covariance(flowers), "square")
})

test_that("covariance estimators clone and take new parameters", {
  m <- ShrunkCovariance$new(shrinkage = 0.1)
  m$set_params(shrinkage = 0.3)$fit(scaled_cars)
  co_expect(m$covariance_, "shrunk_cov", 1e-12)
  copy <- m$clone()
  expect_null(copy$covariance_)
  expect_identical(copy$params$shrinkage, 0.3)
  e <- EllipticEnvelope$new(random_state = 0)$set_params(contamination = 0.05)
  co_expect(e$fit(blobs)$offset_, "ee_offset", 1e-10)
  expect_error(m$set_params(alpha = 1), "no parameter")
})

test_that("IsolationForest ranks outliers as scikit-learn's does", {
  skip_on_cran()
  mild <- blobs
  mild[planted == 1, ] <- mild[planted == 1, ] * 0.35
  auc <- vapply(0:9, function(s) {
    co_auc(-IsolationForest$new(random_state = s)$fit(mild)$
             score_samples(mild), planted)
  }, 0)
  expect_lt(abs(mean(auc) - co_ref("iforest_auc")), 0.01)
  auc <- vapply(0:9, function(s) {
    m <- IsolationForest$new(max_samples = 64, max_features = 2,
                             bootstrap = TRUE, random_state = s)$fit(mild)
    co_auc(-m$score_samples(mild), planted)
  }, 0)
  expect_lt(abs(mean(auc) - co_ref("iforest_auc_sub")), 0.01)
  score <- mean(vapply(0:9, function(s) {
    mean(IsolationForest$new(random_state = s)$fit(blobs)$score_samples(blobs))
  }, 0))
  expect_lt(abs(score - co_ref("iforest_mean_score")), 0.01)
})

test_that("IsolationForest scores, offsets and seeds behave as scikit-learn's", {
  expect_equal(co_average_path_length(c(1, 2, 3, 10, 256)),
               co_ref("iforest_c"), tolerance = 1e-14)
  m <- IsolationForest$new(n_estimators = 30, random_state = 0)$fit(blobs)
  expect_identical(m$offset_, -0.5)
  expect_identical(m$max_samples_, 160L)
  expect_true(all(m$score_samples(blobs) < 0 & m$score_samples(blobs) > -1))
  expect_equal(m$decision_function(blobs), m$score_samples(blobs) + 0.5)
  again <- IsolationForest$new(n_estimators = 30, random_state = 0)$fit(blobs)
  expect_identical(m$score_samples(blobs), again$score_samples(blobs))
  expect_false(identical(m$score_samples(blobs), IsolationForest$new(
    n_estimators = 30, random_state = 1)$fit(blobs)$score_samples(blobs)))
  m <- IsolationForest$new(n_estimators = 50, contamination = 0.05,
                           random_state = 0)
  flagged <- m$fit_predict(blobs) == -1
  expect_identical(sum(flagged), as.integer(co_ref("iforest_flagged")))
  expect_true(all(which(flagged) > 150))
  expect_identical(m$clone()$params$contamination, 0.05)
  m <- IsolationForest$new(max_samples = 0.5, max_features = 2L)$fit(blobs)
  expect_identical(m$max_samples_, 80L)
  expect_true(all(lengths(m$estimators_features_) == 2))
  expect_warning(IsolationForest$new(max_samples = 500L)$fit(blobs),
                 "greater than")
  expect_error(IsolationForest$new(contamination = 0.9)$fit(blobs),
               "contamination")
  expect_error(IsolationForest$new(max_samples = "half")$fit(blobs),
               "max_samples")
})

test_that("LocalOutlierFactor matches scikit-learn", {
  m <- LocalOutlierFactor$new()$fit(blobs)
  co_expect(m$negative_outlier_factor_, "lof_nof", 1e-10)
  co_expect(m$offset_, "lof_offset", 1e-14)
  m <- LocalOutlierFactor$new(n_neighbors = 10, contamination = 0.05)
  co_expect(m$fit_predict(blobs), "lof_predict", 0.5)
  co_expect(m$offset_, "lof_cont_offset", 1e-10)
  co_expect(LocalOutlierFactor$new(n_neighbors = 15, p = 1)$fit(blobs)$
              negative_outlier_factor_, "lof_p1_nof", 1e-10)
  co_expect(LocalOutlierFactor$new(n_neighbors = 8, p = 3)$fit(scaled_cars)$
              negative_outlier_factor_, "lof_p3_nof", 1e-10)
  new <- blobs[seq(1, 160, 9), ] * 1.1 + 0.05
  m <- LocalOutlierFactor$new(novelty = TRUE, contamination = 0.1)$fit(blobs)
  co_expect(m$score_samples(new), "lof_novel_score", 1e-10)
  co_expect(m$decision_function(new), "lof_novel_decision", 1e-10)
  co_expect(m$predict(new), "lof_novel_predict", 0.5)
})

test_that("LocalOutlierFactor keeps the two modes apart and checks input", {
  outlier <- LocalOutlierFactor$new(n_neighbors = 5)$fit(blobs)
  expect_error(outlier$predict(blobs), "novelty = FALSE")
  expect_error(outlier$score_samples(blobs), "novelty = FALSE")
  novel <- LocalOutlierFactor$new(n_neighbors = 5, novelty = TRUE)
  expect_error(novel$fit_predict(blobs), "novelty = TRUE")
  hit <- outlier$kneighbors(blobs[1:2, ] + 1e-6)
  expect_identical(hit$indices[, 1], 1:2)
  expect_false(any(outlier$kneighbors()$indices[, 1] == seq_len(160)))
  expect_warning(m <- LocalOutlierFactor$new(n_neighbors = 50)$
                   fit(blobs[1:20, ]), "greater than")
  expect_identical(m$n_neighbors_, 19)
  expect_error(LocalOutlierFactor$new(contamination = 0.6)$fit(blobs),
               "contamination")
  expect_error(LocalOutlierFactor$new(n_neighbors = 0)$fit(blobs),
               "n_neighbors")
  copy <- novel$clone()$set_params(n_neighbors = 20, contamination = 0.1)
  new <- blobs[seq(1, 160, 9), ] * 1.1 + 0.05
  co_expect(copy$fit(blobs)$predict(new), "lof_novel_predict", 0.5)
})

test_that("KernelDensity matches scikit-learn's exact densities", {
  kernels <- c("gaussian", "tophat", "epanechnikov", "exponential", "linear",
               "cosine")
  for (kernel in kernels) {
    m <- KernelDensity$new(kernel = kernel, bandwidth = 1.3)$fit(blobs)
    co_expect(m$score_samples(blobs[seq(1, 160, 11), ]),
              paste0("kde_blobs_", kernel), 1e-12)
    got <- KernelDensity$new(kernel = kernel, bandwidth = 0.6)$
      fit(flowers)$score_samples(query)
    if (kernel == "cosine") {
      # scikit-learn's cosine normalisation is NaN with four features
      expect_true(all(is.nan(got)) && all(is.nan(co_ref("kde_cosine"))))
    } else {
      expect_identical(is.finite(got), is.finite(co_ref(paste0("kde_",
                                                               kernel))))
      co_expect(got, paste0("kde_", kernel), 1e-12)
    }
  }
  m <- KernelDensity$new(bandwidth = "scott")$fit(flowers)
  co_expect(m$bandwidth_, "kde_scott", 1e-15)
  co_expect(m$score(query), "kde_scott_score", 1e-10)
  m <- KernelDensity$new(bandwidth = "silverman")$fit(scaled_cars)
  co_expect(m$bandwidth_, "kde_silverman", 1e-15)
  co_expect(m$score_samples(scaled_cars), "kde_silverman_samples", 1e-12)
  co_expect(KernelDensity$new(bandwidth = 0.8, metric = "manhattan")$
              fit(flowers)$score_samples(query), "kde_manhattan", 1e-12)
  co_expect(KernelDensity$new(bandwidth = 0.8, metric = "chebyshev",
                              kernel = "epanechnikov")$
              fit(flowers)$score_samples(query), "kde_chebyshev", 1e-12)
})

test_that("KernelDensity samples as scikit-learn does for the same seed", {
  m <- KernelDensity$new(bandwidth = 0.4)$fit(flowers)
  co_expect(m$sample(6, random_state = 0), "kde_sample_gaussian", 1e-14)
  m <- KernelDensity$new(bandwidth = 0.4, kernel = "tophat")$fit(flowers)
  co_expect(m$sample(6, random_state = 3), "kde_sample_tophat", 1e-14)
  set.seed(1)
  a <- m$sample(4)
  set.seed(1)
  expect_identical(m$sample(4), a)
  expect_identical(dim(a), c(4L, 4L))
  expect_error(KernelDensity$new(kernel = "linear")$fit(flowers)$sample(2),
               "gaussian and tophat")
  expect_error(KernelDensity$new(bandwidth = -1)$fit(flowers), "bandwidth")
  expect_error(KernelDensity$new(kernel = "box")$fit(flowers), "kernel")
  expect_error(KernelDensity$new(metric = "cosine")$fit(flowers), "metric")
  copy <- m$clone()$set_params(kernel = "gaussian")
  co_expect(copy$fit(flowers)$sample(6, random_state = 0),
            "kde_sample_gaussian", 1e-14)
})

test_that("BernoulliRBM reproduces scikit-learn's fit for the same seed", {
  skip_on_cran()
  digits <- as.matrix(utils::read.csv(
    test_path("fixtures", "covariance_outliers_digits.csv")))
  make <- function(n_iter) {
    BernoulliRBM$new(n_components = 16, learning_rate = 0.05,
                     batch_size = 12, n_iter = n_iter, random_state = 0)
  }
  m <- make(5)$fit(digits)
  co_expect(m$components_, "rbm_components", 1e-12)
  co_expect(m$intercept_hidden_, "rbm_hidden", 1e-12)
  co_expect(m$intercept_visible_, "rbm_visible", 1e-12)
  co_expect(m$h_samples_, "rbm_h_samples", 0.5)
  co_expect(m$transform(digits[1:5, ]), "rbm_transform", 1e-12)
  co_expect(m$score_samples(digits[1:20, ]), "rbm_score", 1e-10)
  expect_identical(m$score_samples(digits[1:20, ]),
                   m$score_samples(digits[1:20, ]))
  co_expect(m$gibbs(digits[1:3, ]), "rbm_gibbs", 0.5)
  pl <- vapply(c(1, 5, 20), function(k) {
    mean(make(k)$fit(digits)$score_samples(digits))
  }, 0)
  co_expect(pl, "rbm_pl", 1e-9)
  expect_gt(pl[2], pl[1])
  m <- BernoulliRBM$new(n_components = 8, random_state = 1)
  m$partial_fit(digits[1:40, ])$partial_fit(digits[41:70, ])
  co_expect(m$components_, "rbm_partial_components", 1e-12)
  co_expect(m$intercept_visible_, "rbm_partial_visible", 1e-12)
})

test_that("BernoulliRBM learns, reproduces seeds and checks input", {
  X <- flowers / 8
  set.seed(5)
  a <- BernoulliRBM$new(n_components = 3, n_iter = 3)$fit(X)$components_
  set.seed(5)
  b <- BernoulliRBM$new(n_components = 3, n_iter = 3)$fit(X)$components_
  expect_identical(a, b)
  m <- BernoulliRBM$new(n_components = 3, n_iter = 2, random_state = 0)
  h <- m$fit_transform(X)
  expect_identical(dim(h), c(150L, 3L))
  expect_true(all(h > 0 & h < 1))
  expect_true(is.logical(m$gibbs(X[1:2, ])))
  expect_identical(m$clone()$params$n_components, 3)
  expect_null(m$clone()$components_)
  expect_error(m$transform(X[, 1:3]), "Feature")
  expect_error(BernoulliRBM$new(n_components = 0)$fit(X), "n_components")
  expect_error(BernoulliRBM$new(learning_rate = -1)$fit(X), "learning_rate")
  expect_error(BernoulliRBM$new()$transform(X), "fit first")
  fresh <- BernoulliRBM$new(n_components = 2, random_state = 0)
  fresh$partial_fit(X)
  expect_identical(fresh$n_features_in_, 4L)
  expect_identical(dim(fresh$components_), c(2L, 4L))
})
