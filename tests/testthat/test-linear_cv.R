tight <- list(tol = 1e-12, max_iter = 1e5)
fit_tight <- function(maker, ..., X, y) {
  do.call(maker$new, c(list(...), tight))$fit(X, y)
}
# rows of l1 ratios by alphas, as scikit-learn writes a 3-d path
flat_path <- function(a) matrix(aperm(a, c(2, 1, 3)), dim(a)[1] * dim(a)[2])
task_y <- cbind(mpg = mpg, qsec = cars[, "qsec"], drat = cars[, "drat"])
task_X <- cars[, c("cyl", "disp", "hp", "wt", "vs", "am", "gear", "carb")]

test_that("LassoCV builds scikit-learn's grid and picks its alpha", {
  m <- fit_tight(LassoCV, X = cars, y = mpg)
  expect_ref(m$alphas_, "linear_cv_lasso_alphas", 1e-10)
  expect_equal(m$alpha_, ref("linear_cv_lasso_alpha"))
  expect_ref(m$mse_path_, "linear_cv_lasso_mse_path", 1e-8)
  expect_ref(m$coef_, "linear_cv_lasso_coef", 1e-9)
  expect_ref(m$intercept_, "linear_cv_lasso_intercept", 1e-8)
  expect_lt(m$dual_gap_, 1e-12 * sum((mpg - mean(mpg))^2) / 32)
  expect_named(m$coef_, colnames(cars))

  given <- fit_tight(LassoCV, alphas = c(0.05, 2, 0.5, 0.01, 1), cv = 3,
                     X = scaled_cars, y = mpg)
  expect_ref(given$alphas_, "linear_cv_lasso_given_alphas", 1e-15)
  expect_equal(given$alpha_, ref("linear_cv_lasso_given_alpha"))
  expect_ref(given$mse_path_, "linear_cv_lasso_given_mse_path", 1e-9)
  expect_ref(given$coef_, "linear_cv_lasso_given_coef", 1e-9)
  expect_ref(given$intercept_, "linear_cv_lasso_given_intercept", 1e-9)

  origin <- fit_tight(LassoCV, alphas = 30, eps = 1e-2, fit_intercept = FALSE,
                      cv = 4, X = scaled_cars, y = mpg - mean(mpg))
  expect_ref(origin$alphas_, "linear_cv_lasso_origin_alphas", 1e-10)
  expect_equal(origin$alpha_, ref("linear_cv_lasso_origin_alpha"))
  expect_ref(origin$mse_path_, "linear_cv_lasso_origin_mse_path", 1e-9)
  expect_ref(origin$coef_, "linear_cv_lasso_origin_coef", 1e-9)
  expect_equal(origin$intercept_, 0)
})

test_that("ElasticNetCV matches scikit-learn for one and several l1 ratios", {
  m <- fit_tight(ElasticNetCV, X = cars, y = mpg)
  expect_equal(m$l1_ratio_, 0.5)
  expect_ref(m$alphas_, "linear_cv_enet_alphas", 1e-10)
  expect_equal(m$alpha_, ref("linear_cv_enet_alpha"))
  expect_ref(m$mse_path_, "linear_cv_enet_mse_path", 1e-8)
  expect_ref(m$coef_, "linear_cv_enet_coef", 1e-9)
  expect_ref(m$intercept_, "linear_cv_enet_intercept", 1e-8)

  ratios <- fit_tight(ElasticNetCV, l1_ratio = c(0.1, 0.5, 0.9), alphas = 40,
                      X = cars, y = mpg)
  expect_equal(dim(ratios$alphas_), c(3L, 40L))
  expect_equal(dim(ratios$mse_path_), c(3L, 40L, 5L))
  expect_ref(ratios$alphas_, "linear_cv_enet_ratios_alphas", 1e-9)
  expect_ref(flat_path(ratios$mse_path_), "linear_cv_enet_ratios_mse_path",
             1e-8)
  expect_equal(ratios$alpha_, ref("linear_cv_enet_ratios_alpha"))
  expect_equal(ratios$l1_ratio_, ref("linear_cv_enet_ratios_l1_ratio"))
  expect_ref(ratios$coef_, "linear_cv_enet_ratios_coef", 1e-9)
  expect_ref(ratios$intercept_, "linear_cv_enet_ratios_intercept", 1e-8)

  given <- fit_tight(ElasticNetCV, l1_ratio = c(0.2, 1), alphas = c(0.1, 1, 3),
                     cv = 4, X = scaled_cars, y = mpg)
  expect_ref(given$alphas_, "linear_cv_enet_given_alphas", 1e-15)
  expect_ref(flat_path(given$mse_path_), "linear_cv_enet_given_mse_path", 1e-9)
  expect_equal(c(given$alpha_, given$l1_ratio_),
               c(ref("linear_cv_enet_given_alpha"),
                 ref("linear_cv_enet_given_l1_ratio")))
  expect_ref(given$coef_, "linear_cv_enet_given_coef", 1e-9)
})

test_that("multi-task lasso and elastic net reach scikit-learn's optimum", {
  m <- fit_tight(MultiTaskLasso, alpha = 0.5, X = task_X, y = task_y)
  expect_equal(dim(m$coef_), c(3L, 8L))
  expect_equal(dimnames(m$coef_), list(colnames(task_y), colnames(task_X)))
  expect_ref(m$coef_, "linear_cv_mtlasso_coef", 1e-9)
  expect_ref(m$intercept_, "linear_cv_mtlasso_intercept", 1e-8)
  expect_ref(m$predict(task_X[1:5, ]), "linear_cv_mtlasso_predict", 1e-8)
  expect_ref(m$score(task_X, task_y), "linear_cv_mtlasso_score", 1e-10)
  # whole features drop out of every task together
  expect_true(all(colSums(m$coef_ != 0) %in% c(0, 3)))
  expect_true(any(colSums(m$coef_ != 0) == 0))

  e <- fit_tight(MultiTaskElasticNet, alpha = 0.5, l1_ratio = 0.3,
                 X = task_X, y = task_y)
  expect_ref(e$coef_, "linear_cv_mtenet_coef", 1e-9)
  expect_ref(e$intercept_, "linear_cv_mtenet_intercept", 1e-8)

  sx <- scale(task_X) * sqrt(32 / 31)
  o <- fit_tight(MultiTaskLasso, alpha = 0.2, fit_intercept = FALSE,
                 X = sx, y = sweep(task_y, 2, colMeans(task_y)))
  expect_ref(o$coef_, "linear_cv_mtlasso_origin_coef", 1e-9)
  expect_equal(o$intercept_, c(0, 0, 0))
})

test_that("multi-task CV estimators match scikit-learn", {
  m <- fit_tight(MultiTaskLassoCV, X = task_X, y = task_y)
  expect_ref(m$alphas_, "linear_cv_mtlassocv_alphas", 1e-10)
  expect_equal(m$alpha_, ref("linear_cv_mtlassocv_alpha"))
  expect_ref(m$mse_path_, "linear_cv_mtlassocv_mse_path", 1e-8)
  expect_ref(m$coef_, "linear_cv_mtlassocv_coef", 1e-9)
  expect_ref(m$intercept_, "linear_cv_mtlassocv_intercept", 1e-8)

  e <- fit_tight(MultiTaskElasticNetCV, l1_ratio = c(0.2, 0.8), alphas = 30,
                 cv = 4, X = task_X, y = task_y)
  expect_ref(e$alphas_, "linear_cv_mtenetcv_alphas", 1e-10)
  expect_ref(flat_path(e$mse_path_), "linear_cv_mtenetcv_mse_path", 1e-8)
  expect_equal(c(e$alpha_, e$l1_ratio_),
               c(ref("linear_cv_mtenetcv_alpha"),
                 ref("linear_cv_mtenetcv_l1_ratio")))
  expect_ref(e$coef_, "linear_cv_mtenetcv_coef", 1e-9)
  expect_ref(e$intercept_, "linear_cv_mtenetcv_intercept", 1e-8)
})

test_that("RidgeClassifierCV matches scikit-learn", {
  grid <- c(0.01, 0.1, 1, 10, 100)
  m <- RidgeClassifierCV$new(alphas = grid)$fit(flowers, species)
  expect_equal(m$alpha_, ref("linear_cv_ridgeclf_alpha"))
  expect_ref(m$best_score_, "linear_cv_ridgeclf_best_score", 1e-12)
  expect_ref(m$coef_, "linear_cv_ridgeclf_coef", 1e-10)
  expect_ref(m$intercept_, "linear_cv_ridgeclf_intercept", 1e-10)
  expect_ref(m$decision_function(flowers[seq(1, 150, 10), ]),
             "linear_cv_ridgeclf_decision", 1e-10)

  b <- RidgeClassifierCV$new(alphas = grid)$fit(flowers[versicolor_virginica, ],
                                                species[versicolor_virginica])
  expect_equal(nrow(b$coef_), 1)
  expect_equal(b$alpha_, ref("linear_cv_ridgeclf_binary_alpha"))
  expect_ref(b$best_score_, "linear_cv_ridgeclf_binary_best_score", 1e-12)
  expect_ref(b$coef_, "linear_cv_ridgeclf_binary_coef", 1e-10)
  expect_ref(b$intercept_, "linear_cv_ridgeclf_binary_intercept", 1e-10)

  k <- RidgeClassifierCV$new(alphas = c(0.001, 1, 30, 300), cv = 5)$fit(
    flowers, species)
  expect_equal(k$alpha_, ref("linear_cv_ridgeclf_cv_alpha"))
  expect_ref(k$best_score_, "linear_cv_ridgeclf_cv_best_score", 1e-12)
  expect_ref(k$coef_, "linear_cv_ridgeclf_cv_coef", 1e-10)
  expect_ref(k$intercept_, "linear_cv_ridgeclf_cv_intercept", 1e-10)
})

test_that("LogisticRegressionCV matches scikit-learn's L2 path", {
  X <- flowers[versicolor_virginica, ]
  y <- species[versicolor_virginica]
  m <- LogisticRegressionCV$new(tol = 1e-10)$fit(X, y)
  expect_ref(m$alphas_, "linear_cv_logit_alphas", 1e-12)
  expect_ref(m$Cs_, "linear_cv_logit_Cs", 1e-10)
  expect_ref(m$scores_, "linear_cv_logit_scores", 1e-12)
  expect_equal(c(m$alpha_, m$C_),
               c(ref("linear_cv_logit_alpha"), ref("linear_cv_logit_C")))
  expect_ref(m$coef_, "linear_cv_logit_coef", 1e-8)
  expect_ref(m$intercept_, "linear_cv_logit_intercept", 1e-8)
  expect_ref(matrix(aperm(m$coefs_paths_[, , 1, ], c(2, 1, 3)), 50),
             "linear_cv_logit_paths", 1e-6)
  expect_ref(m$predict_proba(X[seq(1, 100, 7), ]), "linear_cv_logit_proba",
             1e-9)

  multi <- LogisticRegressionCV$new(alphas = 6, tol = 1e-10)$fit(flowers,
                                                                 species)
  expect_ref(multi$alphas_, "linear_cv_logit_multi_alphas", 1e-12)
  expect_ref(multi$scores_, "linear_cv_logit_multi_scores", 1e-12)
  expect_equal(multi$alpha_, ref("linear_cv_logit_multi_alpha"))
  expect_ref(multi$coef_, "linear_cv_logit_multi_coef", 1e-9)
  expect_ref(multi$predict_proba(flowers[seq(1, 150, 7), ]),
             "linear_cv_logit_multi_proba", 1e-8)

  loss <- LogisticRegressionCV$new(alphas = c(3, 0.3, 30), cv = 4,
                                   scoring = "neg_log_loss",
                                   tol = 1e-10)$fit(flowers, species)
  expect_ref(loss$scores_, "linear_cv_logit_logloss_scores", 1e-9)
  expect_equal(loss$alpha_, ref("linear_cv_logit_logloss_alpha"))
  expect_ref(loss$coef_, "linear_cv_logit_logloss_coef", 1e-8)
  expect_ref(loss$predict_proba(flowers[seq(1, 150, 7), ]),
             "linear_cv_logit_logloss_proba", 1e-9)

  avg <- LogisticRegressionCV$new(refit = FALSE, tol = 1e-10)$fit(X, y)
  expect_equal(avg$alpha_, ref("linear_cv_logit_norefit_alpha"))
  expect_ref(avg$coef_, "linear_cv_logit_norefit_coef", 1e-8)
  expect_ref(avg$intercept_, "linear_cv_logit_norefit_intercept", 1e-8)

  cs <- LogisticRegressionCV$new(Cs = 5, tol = 1e-10)$fit(X, y)
  expect_ref(cs$Cs_, "linear_cv_logit_cs_Cs", 1e-12)
  expect_ref(cs$alphas_, "linear_cv_logit_cs_alphas", 1e-12)
  expect_ref(cs$scores_, "linear_cv_logit_cs_scores", 1e-12)
  expect_equal(cs$C_, ref("linear_cv_logit_cs_C"))
  expect_ref(cs$coef_, "linear_cv_logit_cs_coef", 1e-8)
})

test_that("OrthogonalMatchingPursuitCV matches scikit-learn", {
  m <- OrthogonalMatchingPursuitCV$new()$fit(cars, mpg)
  expect_equal(m$n_nonzero_coefs_, ref("linear_cv_omp_n_nonzero_coefs"))
  expect_ref(m$coef_, "linear_cv_omp_coef", 1e-10)
  expect_ref(m$intercept_, "linear_cv_omp_intercept", 1e-10)
  long <- OrthogonalMatchingPursuitCV$new(max_iter = 8, cv = KFold$new(4))$fit(
    scaled_cars, mpg)
  expect_equal(long$n_nonzero_coefs_, ref("linear_cv_omp_long_n_nonzero_coefs"))
  expect_ref(long$coef_, "linear_cv_omp_long_coef", 1e-10)
  expect_ref(long$intercept_, "linear_cv_omp_long_intercept", 1e-10)
})

test_that("default tolerances stop where scikit-learn stops", {
  m <- LassoCV$new()$fit(cars, mpg)
  expect_equal(m$alpha_, ref("linear_cv_lasso_default_alpha"))
  expect_equal(m$n_iter_, ref("linear_cv_lasso_default_n_iter"))
  expect_ref(m$dual_gap_, "linear_cv_lasso_default_dual_gap", 1e-9)
  expect_ref(m$coef_, "linear_cv_lasso_default_coef", 1e-6)
  expect_ref(m$intercept_, "linear_cv_lasso_default_intercept", 1e-4)
  for (name in c("mtlasso_default", "mtenet_default")) {
    maker <- if (name == "mtlasso_default") MultiTaskLasso else
      MultiTaskElasticNet
    fit <- maker$new()$fit(task_X, task_y)
    key <- paste0("linear_cv_", name)
    expect_equal(fit$n_iter_, ref(paste0(key, "_n_iter")))
    expect_ref(fit$dual_gap_, paste0(key, "_dual_gap"), 1e-12)
    expect_ref(fit$coef_, paste0(key, "_coef"), 1e-10)
    expect_ref(fit$intercept_, paste0(key, "_intercept"), 1e-9)
  }
})

test_that("cloning, parameters and data frames work", {
  m <- LassoCV$new(alphas = 10, cv = 3)
  m$fit(as.data.frame(scaled_cars), mpg)
  copy <- m$clone()
  expect_null(copy$coef_)
  expect_identical(copy$params, m$params)
  copy$set_params(alphas = c(0.1, 1))$fit(scaled_cars, mpg)
  expect_equal(copy$alphas_, c(1, 0.1))
  expect_equal(length(m$alphas_), 10)
  expect_equal(m$predict(scaled_cars[1:3, ]),
               drop(scaled_cars[1:3, ] %*% m$coef_) + m$intercept_)
  expect_error(m$set_params(n_alphas = 5), "has no parameter")

  r <- RidgeClassifierCV$new()$fit(iris[1:4], iris$Species)
  expect_equal(r$clone()$set_params(alphas = 5)$fit(iris[1:4],
                                                   iris$Species)$alpha_, 5)
  expect_true(all(r$predict(iris[1:4]) %in% levels(iris$Species)))
  expect_gt(r$score(iris[1:4], iris$Species), 0.8)

  lr <- LogisticRegressionCV$new(alphas = 3, cv = 3)
  fitted <- lr$fit(iris[51:150, 1:4], as.character(iris$Species[51:150]))
  expect_equal(dim(fitted$scores_), c(3L, 3L))
  expect_equal(dim(fitted$coefs_paths_), c(3L, 3L, 1L, 5L))
  expect_equal(unname(rowSums(fitted$predict_proba(iris[51:60, 1:4]))),
               rep(1, 10))
  expect_null(lr$clone()$n_features_in_)

  omp <- OrthogonalMatchingPursuitCV$new()$fit(cars, mpg)
  expect_equal(sum(omp$coef_ != 0), omp$n_nonzero_coefs_)
  expect_equal(omp$clone()$set_params(cv = 4)$params$cv, 4)

  mt <- MultiTaskElasticNetCV$new(alphas = 5, cv = 3)$fit(task_X, task_y)
  expect_equal(dim(mt$predict(task_X)), c(32L, 3L))
  expect_equal(colnames(mt$predict(task_X)), colnames(task_y))
  expect_equal(length(mt$alphas_), 5)
})

test_that("invalid input is rejected", {
  expect_error(MultiTaskLasso$new()$fit(task_X, mpg), "matrix of responses")
  expect_error(MultiTaskLassoCV$new()$fit(task_X, mpg), "for one response")
  expect_error(LassoCV$new()$fit(task_X, task_y), "one complete target")
  expect_error(ElasticNetCV$new(l1_ratio = 0)$fit(cars, mpg),
               "needs l1_ratio above 0")
  expect_error(ElasticNetCV$new(l1_ratio = 1.5)$fit(cars, mpg), "l1_ratio")
  expect_error(LassoCV$new(alphas = c(1, -1))$fit(cars, mpg), "alphas")
  expect_error(LassoCV$new(eps = 0)$fit(cars, mpg), "eps")
  expect_error(MultiTaskLasso$new(alpha = -1)$fit(task_X, task_y), "alpha")
  expect_warning(MultiTaskLasso$new(alpha = 0.01, max_iter = 2)$fit(task_X,
                                                                      task_y),
                 "did not converge")
  expect_error(RidgeClassifierCV$new(alphas = c(0, 1))$fit(flowers, species),
               "positive")
  expect_error(RidgeClassifierCV$new(scoring = "accuracy")$fit(flowers,
                                                               species),
               "scoring needs cv")
  expect_error(LogisticRegressionCV$new(l1_ratios = 0.5)$fit(flowers, species),
               "Only the L2 penalty")
  expect_error(LogisticRegressionCV$new(alphas = 3, Cs = 3)$fit(flowers,
                                                                species),
               "not both")
  expect_error(LogisticRegressionCV$new(scoring = "nope")$fit(flowers, species),
               "scoring must be")
  expect_error(OrthogonalMatchingPursuitCV$new(max_iter = 11)$fit(cars, mpg),
               "max_iter")
  expect_error(OrthogonalMatchingPursuitCV$new()$fit(cars[, 1, drop = FALSE],
                                                     mpg),
               "two features")
  expect_error(LassoCV$new()$fit(cars), "one complete target")
})
