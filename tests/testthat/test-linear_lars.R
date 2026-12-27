rel_diff <- function(object, name) {
  max(abs(unname(as.vector(object)) / ref(name) - 1))
}

expect_lars <- function(m, prefix, tol = 1e-9,
                        attrs = c("coef_", "intercept_", "alphas_", "active_",
                                  "coef_path_", "n_iter_")) {
  for (a in attrs) {
    value <- m[[a]]
    if (a == "active_") {          # sklearnR counts columns from 1
      value <- if (is.list(value)) lapply(value, `-`, 1L) else value - 1L
    }
    expect_ref(value, paste0("linear_lars_", prefix, "_", sub("_$", "", a)),
               tol)
  }
}

test_that("Lars follows scikit-learn's path step for step", {
  expect_lars(Lars$new()$fit(cars, mpg), "lars")
  expect_lars(Lars$new(n_nonzero_coefs = 3)$fit(cars, mpg), "lars3")
  m <- Lars$new(fit_path = FALSE)$fit(cars, mpg)
  # scikit-learn keeps a one-row coef_ here; sklearnR returns a vector
  expect_ref(matrix(m$coef_, 1), "linear_lars_nopath_coef")
  expect_lars(m, "nopath", attrs = c("intercept_", "alphas_", "n_iter_"))
  expect_null(m$coef_path_)
  expect_named(m$coef_, colnames(cars))
  expect_equal(m$predict(cars[1:3, ]),
               drop(cars[1:3, ] %*% m$coef_) + m$intercept_)
  # more columns than rows: scikit-learn's degenerate-regressor branch
  msgs <- character(0)
  wide <- withCallingHandlers(Lars$new()$fit(cars[1:8, ], mpg[1:8]),
                              warning = function(w) {
                                msgs <<- c(msgs, conditionMessage(w))
                                invokeRestart("muffleWarning")
                              })
  expect_length(msgs, 3)        # three warnings, as in scikit-learn
  expect_match(msgs, "degenerate")
  expect_lars(wide, "wide", 1e-8)
})

test_that("Lars fits one path per response column", {
  m <- Lars$new(n_nonzero_coefs = 2)$fit(wt_hp, cars[, c("qsec", "cyl")])
  expect_ref(m$coef_, "linear_lars_multi_coef", 1e-12)
  expect_ref(m$intercept_, "linear_lars_multi_intercept", 1e-12)
  expect_ref(m$coef_path_[[1]], "linear_lars_multi_path0", 1e-12)
  expect_ref(m$alphas_[[2]], "linear_lars_multi_alphas1", 1e-12)
  expect_identical(dim(m$predict(wt_hp)), c(32L, 2L))
})

test_that("LassoLars matches scikit-learn, drops included", {
  m <- LassoLars$new(alpha = 0.01)$fit(cars, mpg)
  expect_lars(m, "lasso", 1e-9)
  expect_gt(length(m$alphas_), length(m$active_) + 1)   # a feature left
  expect_lars(LassoLars$new(alpha = 0.05, positive = TRUE)$fit(cars, mpg),
              "lasso_pos")
  expect_lars(LassoLars$new(alpha = 0.001, fit_intercept = FALSE)$fit(
    flowers[, 2:4], flowers[, 1]), "lasso_noint")
  wide <- LassoLars$new(alpha = 0.001)$fit(cars[1:8, ], mpg[1:8])
  expect_lars(wide, "lasso_wide", 1e-8)
  # LassoLars with alpha = 0 ends at least squares
  ols <- LinearRegression$new()$fit(flowers[, 2:4], flowers[, 1])
  expect_equal(LassoLars$new(alpha = 0)$fit(flowers[, 2:4], flowers[, 1])$coef_,
               ols$coef_, tolerance = 1e-10)
})

test_that("lars_path returns scikit-learn's alphas, active set and path", {
  Xc <- sweep(cars, 2, colMeans(cars))
  yc <- mpg - mean(mpg)
  args <- list(lar = list(method = "lar"), lasso = list(method = "lasso"),
               lasso_min = list(method = "lasso", alpha_min = 0.2),
               lasso_pos = list(method = "lasso", positive = TRUE),
               lar_short = list(method = "lar", max_iter = 4))
  for (name in names(args)) {
    r <- do.call(lars_path, c(list(Xc, yc, return_n_iter = TRUE), args[[name]]))
    r$active <- r$active - 1L          # sklearnR counts columns from 1
    for (a in c("alphas", "active", "coefs", "n_iter")) {
      expect_ref(r[[a]], paste0("linear_lars_path_", name, "_", a), 1e-9)
    }
  }
  last <- lars_path(Xc, yc, method = "lasso", alpha_min = 0.2,
                    return_path = FALSE)
  expect_ref(last$alphas, "linear_lars_path_last_alpha", 1e-12)
  expect_ref(last$coefs, "linear_lars_path_last_coef", 1e-12)
  expect_null(last$n_iter)
  same <- lars_path(Xc, yc, Gram = crossprod(Xc), Xy = crossprod(Xc, yc))
  expect_equal(same$coefs, lars_path(Xc, yc)$coefs)
})

test_that("LarsCV and LassoLarsCV choose scikit-learn's alpha", {
  attrs <- c("alpha_", "cv_alphas_", "mse_path_", "coef_", "intercept_")
  expect_lars(LarsCV$new()$fit(cars, mpg), "larscv", 1e-9, attrs)
  m <- LassoLarsCV$new()$fit(cars, mpg)
  expect_lars(m, "lassocv", 1e-9, attrs)
  expect_identical(dim(m$mse_path_), c(length(m$cv_alphas_), 5L))
  expect_false(is.null(m$coef_path_))
  expect_lars(LassoLarsCV$new(cv = 3)$fit(flowers[, 2:4], flowers[, 1]),
              "lassocv3", 1e-10, attrs)
  expect_lars(LassoLarsCV$new(positive = TRUE)$fit(cars, mpg), "lassocv_pos",
              1e-10, attrs)
  shuffled <- LassoLarsCV$new(cv = KFold$new(4, shuffle = TRUE,
                                             random_state = 1))$fit(cars, mpg)
  expect_identical(ncol(shuffled$mse_path_), 4L)
})

test_that("LassoLarsIC matches scikit-learn's criteria", {
  attrs <- c("alpha_", "alphas_", "criterion_", "coef_", "intercept_",
             "noise_variance_")
  expect_lars(LassoLarsIC$new("aic")$fit(cars, mpg), "aic", 1e-9, attrs)
  expect_lars(LassoLarsIC$new("bic")$fit(cars, mpg), "bic", 1e-9, attrs)
  expect_lars(LassoLarsIC$new("bic", positive = TRUE)$fit(cars, mpg),
              "bic_pos", 1e-10, attrs)
  expect_lars(LassoLarsIC$new(noise_variance = 4)$fit(flowers[, 2:4],
                                                      flowers[, 1]),
              "aic_noise", 1e-10, attrs)
  expect_error(LassoLarsIC$new()$fit(cars[1:8, ], mpg[1:8]),
               "noise_variance")
})

test_that("ARDRegression follows scikit-learn's updates", {
  attrs <- c("coef_", "intercept_", "alpha_", "sigma_", "n_iter_")
  m <- ARDRegression$new()$fit(cars, mpg)
  expect_lars(m, "ard", 1e-9, attrs)
  expect_lt(rel_diff(m$lambda_, "linear_lars_ard_lambda"), 1e-9)
  expect_ref(m$predict_std(cars[1:5, ]), "linear_lars_ard_std", 1e-10)
  m <- ARDRegression$new(compute_score = TRUE, threshold_lambda = 100)$fit(
    cars, mpg)
  expect_lars(m, "ard_score", 1e-9, c(attrs, "scores_"))
  expect_true(any(m$coef_ == 0))
  expect_ref(m$predict_std(cars[1:5, ]), "linear_lars_ard_score_std", 1e-10)
  expect_null(ARDRegression$new()$fit(cars, mpg)$scores_)
  # fewer rows than features: the Woodbury update
  wide <- ARDRegression$new()$fit(cars[1:8, ], mpg[1:8])
  expect_lars(wide, "ard_wide", 1e-8, attrs)
  expect_lt(rel_diff(wide$lambda_, "linear_lars_ard_wide_lambda"), 1e-6)
  iris_fit <- ARDRegression$new(fit_intercept = FALSE)$fit(flowers[, 2:4],
                                                           flowers[, 1])
  expect_lars(iris_fit, "ard_iris", 1e-10, c(attrs, "lambda_"))
})

test_that("QuantileRegressor reaches scikit-learn's unique optimum", {
  cases <- list(
    q50 = list(wt_hp, mpg, list(quantile = 0.5, alpha = 0)),
    q90 = list(wt_hp, mpg, list(quantile = 0.9, alpha = 0)),
    q25_pen = list(cars, mpg, list(quantile = 0.25, alpha = 0.05)),
    q70_noint = list(wt_hp, mpg, list(quantile = 0.7, alpha = 0,
                                      fit_intercept = FALSE)),
    iris = list(flowers[, 2:4], flowers[, 1], list(quantile = 0.3, alpha = 0)),
    iris_pen = list(flowers[, 2:4], flowers[, 1],
                    list(quantile = 0.6, alpha = 0.01)))
  for (name in names(cases)) {
    k <- cases[[name]]
    m <- do.call(QuantileRegressor$new, k[[3]])$fit(k[[1]], k[[2]])
    prefix <- paste0("linear_lars_quantile_", name)
    expect_ref(m$coef_, paste0(prefix, "_coef"), 1e-10)
    expect_ref(m$intercept_, paste0(prefix, "_intercept"), 1e-10)
    r <- k[[2]] - m$predict(k[[1]])
    q <- k[[3]]$quantile
    loss <- mean(pmax(q * r, (q - 1) * r)) + k[[3]]$alpha * sum(abs(m$coef_))
    expect_ref(loss, paste0(prefix, "_loss"), 1e-12)
  }
  # a penalty large enough zeroes every coefficient, leaving the median
  m <- QuantileRegressor$new(alpha = 100)$fit(wt_hp, mpg)
  expect_equal(unname(m$coef_), c(0, 0))
  expect_equal(m$intercept_, stats::median(mpg))
  expect_error(QuantileRegressor$new(quantile = 1)$fit(wt_hp, mpg), "quantile")
  expect_error(QuantileRegressor$new(solver = "revised simplex")$fit(wt_hp, mpg),
               "solver")
})

ransac_line <- function() {
  x <- seq(0, 10, length.out = 50)
  y <- 2 * x + 1 + 0.1 * sin(0:49)
  y[seq(1, 50, 7)] <- y[seq(1, 50, 7)] + 20
  list(X = cbind(x = x), y = y)
}

test_that("RANSACRegressor finds scikit-learn's consensus set", {
  d <- ransac_line()
  m <- RANSACRegressor$new(random_state = 0)$fit(d$X, d$y)
  expect_identical(m$inlier_mask_, ref("linear_lars_ransac_mask") == 1)
  expect_ref(m$estimator_$coef_, "linear_lars_ransac_coef", 1e-12)
  expect_ref(m$estimator_$intercept_, "linear_lars_ransac_intercept", 1e-12)
  expect_equal(m$predict(d$X), m$estimator_$predict(d$X))
  expect_lte(m$n_trials_, 100)
  sq <- RANSACRegressor$new(random_state = 0, loss = "squared_error",
                            residual_threshold = 1)$fit(d$X, d$y)
  expect_identical(sq$inlier_mask_, ref("linear_lars_ransac_sq_mask") == 1)
})

test_that("RANSACRegressor is reproducible and robust", {
  y <- mpg
  y[c(3, 9, 20)] <- 80
  a <- RANSACRegressor$new(random_state = 4)$fit(wt_hp, y)
  b <- RANSACRegressor$new(random_state = 4)$fit(wt_hp, y)
  expect_identical(a$inlier_mask_, b$inlier_mask_)
  expect_identical(a$n_trials_, b$n_trials_)
  expect_false(any(a$inlier_mask_[c(3, 9, 20)]))
  expect_gt(a$score(wt_hp[-c(3, 9, 20), ], mpg[-c(3, 9, 20)]), 0.7)
  # a custom base estimator, validity checks and stop rules
  m <- RANSACRegressor$new(Ridge$new(alpha = 0.1), min_samples = 0.2,
                           is_data_valid = function(X, y) TRUE,
                           is_model_valid = function(model, X, y) TRUE,
                           stop_n_inliers = 20, random_state = 2)$fit(wt_hp, y)
  expect_gte(sum(m$inlier_mask_), 20)
  expect_identical(m$estimator_$name, "Ridge")
  never <- function(X, y) FALSE
  expect_error(RANSACRegressor$new(is_data_valid = never, max_trials = 5,
                                   random_state = 1)$fit(wt_hp, y),
               "consensus")
  expect_error(suppressWarnings(
    RANSACRegressor$new(is_data_valid = never, max_skips = 2,
                        random_state = 1)$fit(wt_hp, y)), "max_skips")
  expect_identical(
    RANSACRegressor$new(is_data_valid = function(X, y) y[1] < 30,
                        random_state = 1)$fit(wt_hp, y)$estimator_$name,
    "LinearRegression")
  expect_error(RANSACRegressor$new(Ridge$new())$fit(wt_hp, y), "min_samples")
  expect_error(RANSACRegressor$new(min_samples = 40)$fit(wt_hp, y),
               "larger than")
  expect_error(RANSACRegressor$new(loss = "huber")$fit(wt_hp, y), "loss")
})

test_that("TheilSenRegressor matches scikit-learn when every subset is used", {
  attrs <- c("coef_", "intercept_", "breakdown_", "n_iter_",
             "n_subpopulation_")
  wt <- cars[, "wt", drop = FALSE]
  expect_lars(TheilSenRegressor$new()$fit(wt, mpg), "theilsen_wt", 1e-10,
              attrs)
  expect_lars(TheilSenRegressor$new()$fit(wt_hp, mpg), "theilsen_wthp", 1e-10,
              attrs)
  expect_lars(TheilSenRegressor$new(fit_intercept = FALSE)$fit(wt_hp, mpg),
              "theilsen_noint", 1e-8, attrs)
  expect_lars(TheilSenRegressor$new(n_subsamples = 3)$fit(wt, mpg),
              "theilsen_sub3", 1e-10, attrs)
  expect_lars(TheilSenRegressor$new(fit_intercept = FALSE)$fit(wt, mpg),
              "theilsen_one", 1e-12, attrs)
  expect_error(TheilSenRegressor$new(n_subsamples = 1)$fit(wt_hp, mpg),
               "at least")
  expect_error(TheilSenRegressor$new(n_subsamples = 40)$fit(wt_hp, mpg),
               "exceeds")
})

test_that("TheilSenRegressor with random subsets is reproducible", {
  X <- flowers[, 2:3]
  a <- TheilSenRegressor$new(random_state = 0)$fit(X, flowers[, 1])
  b <- TheilSenRegressor$new(random_state = 0)$fit(X, flowers[, 1])
  expect_identical(a$coef_, b$coef_)
  expect_identical(a$n_subpopulation_, 10000L)
  expect_ref(a$breakdown_, "linear_lars_theilsen_random_breakdown", 1e-12)
  expect_ref(a$score(X, flowers[, 1]), "linear_lars_theilsen_random_score",
             0.01)
})

test_that("the LARS and robust models clone, reset and check input", {
  models <- list(Lars$new(), LassoLars$new(alpha = 0.1), LarsCV$new(),
                 LassoLarsCV$new(), LassoLarsIC$new(), ARDRegression$new(),
                 QuantileRegressor$new(alpha = 0),
                 RANSACRegressor$new(random_state = 1),
                 TheilSenRegressor$new())
  for (m in models) {
    copy <- m$clone()
    expect_null(copy$coef_)
    expect_error(copy$predict(wt_hp), "fit first")
    copy$fit(wt_hp, mpg)
    expect_length(copy$predict(wt_hp), 32)
    expect_error(copy$fit(wt_hp, mpg[-1]), "target")
    expect_error(copy$set_params(no_such = 1), "no parameter")
  }
  m <- LassoLars$new()$set_params(alpha = 0.5)
  expect_identical(m$params$alpha, 0.5)
  expect_error(Lars$new(n_nonzero_coefs = 0.5)$fit(cars, mpg), "max_iter")
  expect_error(LassoLars$new(alpha = -1)$fit(cars, mpg), "alpha")
  expect_error(lars_path(cars, mpg, method = "lar", positive = TRUE),
               "positive")
  expect_error(lars_path(cars, mpg, method = "ridge"), "method")
  expect_error(LassoLarsIC$new("cp")$fit(cars, mpg), "criterion")
  expect_error(Lars$new()$fit(cars, rep("a", 32)), "numeric")
})

test_that("jitter is reproducible under random_state", {
  a <- Lars$new(jitter = 1e-3, random_state = 3)$fit(cars, mpg)
  b <- Lars$new(jitter = 1e-3, random_state = 3)$fit(cars, mpg)
  expect_identical(a$coef_, b$coef_)
  expect_false(identical(a$coef_, Lars$new()$fit(cars, mpg)$coef_))
})
