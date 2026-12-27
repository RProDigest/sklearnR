# The data of data-raw/sklearn_reference_sgd.py: moved by decimal constants and
# rescaled by powers of two, so both languages hold exactly the same numbers
sgd_flowers <- sweep(sweep(flowers, 2, c(5.8, 3.05, 3.75, 1.2)), 2,
                     c(1, 2, 0.5, 1), "*")
sgd_cars <- sweep(sweep(cars, 2, c(6, 230, 146, 3.6, 3.2, 17.8, 0.4, 0.4, 3.7,
                                   2.8)), 2,
                  c(0.5, 1 / 128, 1 / 64, 2, 1, 0.5, 2, 2, 1, 0.5), "*")
sgd_two <- 51:130          # 50 versicolor, 30 virginica

expect_sgd <- function(m, name, one_class = FALSE, proba = NULL,
                       tolerance = 1e-9) {
  expect_ref(m$coef_, paste0("sgd_", name, "_coef"), tolerance)
  if (one_class) {
    expect_ref(m$offset_, paste0("sgd_", name, "_offset"), tolerance)
  } else {
    expect_ref(m$intercept_, paste0("sgd_", name, "_intercept"), tolerance)
  }
  expect_identical(c(m$n_iter_, m$t_), ref(paste0("sgd_", name, "_iter")))
  if (!is.null(proba)) {
    expect_ref(m$predict_proba(proba), paste0("sgd_", name, "_proba"),
               tolerance)
  }
}

test_that("SGDClassifier matches scikit-learn on three classes", {
  S <- SGDClassifier$new
  models <- list(
    hinge = S(shuffle = FALSE),
    log_l1 = S(loss = "log_loss", penalty = "l1", alpha = 0.001,
               shuffle = FALSE),
    mhuber_enet = S(loss = "modified_huber", penalty = "elasticnet",
                    l1_ratio = 0.5, learning_rate = "constant", eta0 = 0.05,
                    shuffle = FALSE),
    sqhinge_avg = S(loss = "squared_hinge", learning_rate = "invscaling",
                    eta0 = 0.1, average = TRUE, shuffle = FALSE),
    perceptron = S(loss = "perceptron", penalty = NULL,
                   learning_rate = "constant", eta0 = 1, shuffle = FALSE),
    pa1 = S(penalty = NULL, learning_rate = "pa1", eta0 = 1, shuffle = FALSE),
    pa2 = S(learning_rate = "pa2", eta0 = 0.5, shuffle = FALSE),
    weights = S(class_weight = c(setosa = 2, virginica = 0.5),
                shuffle = FALSE),
    notol = S(loss = "log_loss", tol = NULL, max_iter = 15, shuffle = FALSE),
    avg20 = S(loss = "log_loss", average = 20, alpha = 0.01, shuffle = FALSE),
    shuffled = S(random_state = 42),
    shuffled_log = S(loss = "log_loss", random_state = 7, average = TRUE),
    early = S(early_stopping = TRUE, random_state = 0, shuffle = FALSE),
    early_log = S(loss = "log_loss", early_stopping = TRUE, random_state = 3,
                  n_iter_no_change = 3, validation_fraction = 0.2))
  for (name in names(models)) {
    m <- suppressWarnings(models[[name]]$fit(sgd_flowers, species))
    has_proba <- m$params$loss %in% c("log_loss", "modified_huber")
    expect_sgd(m, name,
               proba = if (has_proba) sgd_flowers[seq(1, 150, 10), ])
  }
  m <- models$hinge
  expect_ref(m$decision_function(sgd_flowers[seq(1, 150, 10), ]),
             "sgd_hinge_decision")
  expect_identical(m$classes_, levels(species))
  expect_identical(colnames(m$coef_), colnames(flowers))
})

test_that("SGDClassifier matches scikit-learn on two classes", {
  S <- SGDClassifier$new
  models <- list(
    bin_balanced = S(learning_rate = "adaptive", eta0 = 0.1,
                     class_weight = "balanced", shuffle = FALSE),
    bin_log = S(loss = "log_loss", alpha = 0.01, shuffle = FALSE),
    bin_mhuber = S(loss = "modified_huber", average = 5, shuffle = FALSE),
    bin_huber = S(loss = "huber", epsilon = 0.5, learning_rate = "constant",
                  eta0 = 0.01, shuffle = FALSE),
    bin_eps = S(loss = "epsilon_insensitive", shuffle = FALSE),
    bin_sqeps = S(loss = "squared_epsilon_insensitive", epsilon = 0.2,
                  learning_rate = "invscaling", eta0 = 0.05, shuffle = FALSE),
    bin_sqerr = S(loss = "squared_error", learning_rate = "constant",
                  eta0 = 0.001, shuffle = FALSE),
    bin_early = S(loss = "log_loss", early_stopping = TRUE, random_state = 5,
                  shuffle = FALSE),
    bin_shuffled = S(loss = "hinge", penalty = "l1", random_state = 11))
  X <- sgd_flowers[sgd_two, ]
  y <- droplevels(species[sgd_two])
  for (name in names(models)) {
    m <- suppressWarnings(models[[name]]$fit(X, y))
    has_proba <- m$params$loss %in% c("log_loss", "modified_huber")
    expect_sgd(m, name, proba = if (has_proba) X[seq(1, 80, 8), ])
  }
  expect_length(m$decision_function(X), 80)
  expect_identical(dim(m$coef_), c(1L, 4L))
  expect_identical(levels(factor(m$predict(X))), levels(y))
})

test_that("SGDClassifier partial_fit and warm_start match scikit-learn", {
  chunks <- list(seq(1, 150, 3), seq(2, 150, 3), seq(3, 150, 3))
  models <- list(
    partial = SGDClassifier$new(shuffle = FALSE),
    partial_avg = SGDClassifier$new(shuffle = FALSE, average = TRUE,
                                    loss = "log_loss"),
    partial_bin_avg = SGDClassifier$new(shuffle = FALSE, average = TRUE))
  for (name in names(models)) {
    m <- models[[name]]
    for (k in 1:3) {
      rows <- chunks[[k]]
      if (name == "partial_bin_avg") rows <- rows[species[rows] != "setosa"]
      y <- as.character(species[rows])
      m$partial_fit(sgd_flowers[rows, ], y, classes = unique(y))
      expect_sgd(m, paste0(name, k))
    }
  }
  m <- SGDClassifier$new(random_state = 1)$fit(sgd_flowers, species)
  m$partial_fit(sgd_flowers[1:60, ], species[1:60])
  expect_sgd(m, "fit_then_partial")
  m <- SGDClassifier$new(loss = "log_loss", max_iter = 3, warm_start = TRUE,
                         shuffle = FALSE, average = TRUE)
  expect_warning(m$fit(sgd_flowers, species), "Maximum number of iteration")
  suppressWarnings(m$fit(sgd_flowers, species))
  expect_sgd(m, "warm")
})

test_that("SGDRegressor matches scikit-learn", {
  R <- SGDRegressor$new
  models <- list(
    reg = R(shuffle = FALSE),
    reg_huber_l1 = R(loss = "huber", penalty = "l1", alpha = 0.01,
                     learning_rate = "constant", eta0 = 0.005,
                     shuffle = FALSE),
    reg_eps_avg = R(loss = "epsilon_insensitive", epsilon = 0.5, average = 10,
                    shuffle = FALSE),
    reg_sqeps_enet = R(loss = "squared_epsilon_insensitive",
                       penalty = "elasticnet", l1_ratio = 0.7,
                       learning_rate = "adaptive", eta0 = 0.02,
                       shuffle = FALSE),
    reg_optimal = R(learning_rate = "optimal", alpha = 0.1, max_iter = 200,
                    shuffle = FALSE),
    reg_pa1 = R(loss = "epsilon_insensitive", penalty = NULL,
                learning_rate = "pa1", eta0 = 1, shuffle = FALSE),
    reg_pa2 = R(loss = "epsilon_insensitive", learning_rate = "pa2",
                eta0 = 0.1, shuffle = FALSE),
    reg_noint = R(fit_intercept = FALSE, tol = NULL, max_iter = 50,
                  shuffle = FALSE),
    reg_early = R(early_stopping = TRUE, random_state = 1, shuffle = FALSE),
    reg_shuffled = R(random_state = 3, average = TRUE))
  for (name in names(models)) {
    expect_sgd(suppressWarnings(models[[name]]$fit(sgd_cars, mpg)), name)
  }
  m <- R(shuffle = FALSE)
  m$partial_fit(sgd_cars[1:16, ], mpg[1:16])
  expect_sgd(m, "reg_partial1")
  m$partial_fit(sgd_cars[17:32, ], mpg[17:32])
  expect_sgd(m, "reg_partial2")
  m <- R(shuffle = FALSE, average = TRUE, max_iter = 4, warm_start = TRUE)
  suppressWarnings(m$fit(sgd_cars, mpg)$fit(sgd_cars, mpg))
  expect_sgd(m, "reg_warm")
  fit <- models$reg
  expect_equal(fit$predict(sgd_cars),
               drop(sgd_cars %*% fit$coef_) + fit$intercept_)
  expect_gt(fit$score(sgd_cars, mpg), 0.8)
  expect_identical(names(fit$coef_), colnames(cars))
})

test_that("SGDOneClassSVM matches scikit-learn", {
  O <- SGDOneClassSVM$new
  models <- list(
    oc = O(shuffle = FALSE),
    oc_avg = O(nu = 0.2, learning_rate = "constant", eta0 = 0.01,
               average = TRUE, shuffle = FALSE),
    oc_inv = O(nu = 0.1, learning_rate = "invscaling", eta0 = 0.05,
               shuffle = FALSE),
    oc_shuffled = O(nu = 0.3, random_state = 0))
  for (name in names(models)) {
    expect_sgd(suppressWarnings(models[[name]]$fit(sgd_flowers)), name,
               one_class = TRUE)
  }
  m <- models$oc
  query <- sgd_flowers[seq(1, 150, 10), ]
  expect_ref(m$decision_function(query), "sgd_oc_decision")
  expect_equal(m$score_samples(query), m$decision_function(query) + m$offset_)
  expect_identical(m$predict(query),
                   ifelse(m$decision_function(query) >= 0, 1L, -1L))
  expect_identical(m$fit_predict(sgd_flowers), m$predict(sgd_flowers))
  m <- O(shuffle = FALSE, nu = 0.2)
  m$partial_fit(sgd_flowers[seq(1, 150, 3), ])
  expect_sgd(m, "oc_partial1", one_class = TRUE)
  m$partial_fit(sgd_flowers[seq(2, 150, 3), ])
  expect_sgd(m, "oc_partial2", one_class = TRUE)
})

test_that("LinearSVR matches scikit-learn's unique optimum", {
  L <- LinearSVR$new
  models <- list(
    svr = L(dual = TRUE),
    svr_eps = L(epsilon = 0.5, C = 0.5),
    svr_sq = L(loss = "squared_epsilon_insensitive", epsilon = 0.3, C = 2,
               dual = FALSE),
    svr_sq_dual = L(loss = "squared_epsilon_insensitive", dual = TRUE),
    svr_noint = L(fit_intercept = FALSE),
    svr_scaling = L(intercept_scaling = 3, C = 0.2))
  for (name in names(models)) {
    m <- models[[name]]$fit(sgd_cars, mpg)
    expect_ref(m$coef_, paste0("sgd_", name, "_coef"), 1e-8)
    expect_ref(m$intercept_, paste0("sgd_", name, "_intercept"), 1e-8)
  }
  expect_identical(models$svr_noint$intercept_, 0)
  expect_equal(m$predict(sgd_cars), drop(sgd_cars %*% m$coef_) + m$intercept_)
  expect_error(L(dual = FALSE)$fit(sgd_cars, mpg), "dual = TRUE")
  expect_error(L(loss = "hinge")$fit(sgd_cars, mpg), "loss must be")
  expect_error(L(C = 0)$fit(sgd_cars, mpg), "C must be")
})

test_that("probabilities follow scikit-learn's formulas", {
  m <- SGDClassifier$new(loss = "modified_huber", random_state = 0)$fit(
    sgd_flowers, species)
  p <- m$predict_proba(sgd_flowers)
  expect_equal(unname(rowSums(p)), rep(1, 150))
  expect_identical(colnames(p), levels(species))
  expect_equal(m$predict_log_proba(sgd_flowers[1:3, ]), log(p[1:3, ]))
  expect_error(SGDClassifier$new(random_state = 0)$fit(sgd_flowers, species)$
                 predict_proba(sgd_flowers), "not available")
})

test_that("seeds give reproducible fits, and fits as good as scikit-learn's", {
  fit <- function(...) {
    SGDClassifier$new(...)$fit(sgd_flowers, species)
  }
  set.seed(1)
  a <- fit()
  set.seed(1)
  b <- fit()
  expect_identical(a$coef_, b$coef_)
  expect_identical(fit(random_state = 5)$coef_, fit(random_state = 5)$coef_)
  skip_on_cran()
  set.seed(2)
  accuracy <- mean(replicate(20, fit()$score(sgd_flowers, species)))
  expect_lt(abs(accuracy - ref("sgd_seed_accuracy")), 0.04)
  accuracy <- mean(replicate(20, fit(early_stopping = TRUE)$score(sgd_flowers,
                                                                  species)))
  expect_lt(abs(accuracy - ref("sgd_seed_early_accuracy")), 0.06)
  r2 <- mean(replicate(20, SGDRegressor$new()$fit(sgd_cars, mpg)$score(
    sgd_cars, mpg)))
  expect_lt(abs(r2 - ref("sgd_seed_r2")), 0.03)
})

test_that("the early-stopping rule stops after n_iter_no_change stale epochs", {
  # a validation score that never improves stops after exactly
  # n_iter_no_change epochs; one that always improves runs to max_iter
  Xt <- t(sgd_flowers)
  y <- ifelse(species == "setosa", 1, -1)
  base <- list(w = numeric(4), b = 0)
  run <- function(score, n_iter_no_change = 4, max_iter = 30, tol = 1e-3,
                  rate = "optimal") {
    sgd_plain(base, sgd_loss("hinge"), "l2", 1e-4, 0, Xt, y, logical(150),
              score, n_iter_no_change, max_iter, tol, TRUE, NULL, 1, 1, rate,
              0.01, 0.5, FALSE, 1, 0)$n_iter
  }
  # (the first epoch always counts as an improvement)
  expect_equal(run(function(w, b) 0.5), 5)
  expect_equal(run(function(w, b) 0.5, n_iter_no_change = 2), 3)
  k <- 0
  expect_equal(run(function(w, b) {
    k <<- k + 1
    k
  }), 30)
  k <- 0
  expect_equal(run(function(w, b) {
    k <<- k + 1
    k * 1e-4                       # improvements smaller than tol
  }), 5)
  expect_equal(run(function(w, b) 0.5, tol = -Inf), 30)
  # "adaptive" divides eta (0.01) by 5 instead of stopping while eta > 1e-6
  expect_equal(run(function(w, b) 0.5, n_iter_no_change = 1,
                   rate = "adaptive", max_iter = 100), 8)
  # the validation rows match scikit-learn's StratifiedShuffleSplit
  yy <- rep(0:2, c(50, 50, 30))
  expect_identical(which(sgd_validation_mask(yy, 0.1, 3, TRUE)) - 1L,
                   c(0L, 3L, 8L, 24L, 42L, 51L, 57L, 83L, 87L, 96L, 104L,
                     112L, 128L))
  expect_identical(which(sgd_validation_mask(1:32, 0.1, 3, FALSE)) - 1L,
                   c(5L, 14L, 17L, 20L))
})

test_that("SGD estimators check their input", {
  S <- SGDClassifier$new
  X <- sgd_flowers
  expect_error(S(loss = "nope")$fit(X, species), "loss must be")
  expect_error(S(penalty = "l3")$fit(X, species), "penalty must be")
  expect_error(S(alpha = 0)$fit(X, species), "alpha must be > 0")
  expect_error(S(learning_rate = "pa1", loss = "log_loss")$fit(X, species),
               "only works with loss 'hinge'")
  expect_error(S(penalty = "elasticnet", l1_ratio = NULL)$fit(X, species),
               "l1_ratio must be set")
  expect_error(S(eta0 = 0)$fit(X, species), "eta0")
  expect_error(S(average = 0)$fit(X, species), "average must be")
  expect_error(S(random_state = -1)$fit(X, species), "random_state")
  expect_error(S(class_weight = c(rose = 2))$fit(X, species), "class_weight")
  expect_error(S()$fit(X, rep("a", 150)), "two classes")
  expect_error(S()$partial_fit(X, species), "classes must be given")
  expect_error(S(early_stopping = TRUE)$partial_fit(X, species,
                                                    levels(species)),
               "early_stopping should be FALSE")
  expect_error(S(class_weight = "balanced")$partial_fit(X, species,
                                                         levels(species)),
               "not supported by partial_fit")
  m <- S(random_state = 0)$partial_fit(X[1:60, ], species[1:60],
                                       levels(species))
  expect_error(m$partial_fit(X[, 1:3], species), "Feature count")
  expect_error(m$partial_fit(X, species, classes = c("a", "b")),
               "do not match")
  expect_error(S()$predict(X), "Call fit first")
  expect_error(SGDRegressor$new(loss = "hinge")$fit(sgd_cars, mpg),
               "loss must be")
  expect_error(SGDRegressor$new(learning_rate = "pa2")$fit(sgd_cars, mpg),
               "epsilon_insensitive")
  expect_error(SGDRegressor$new()$fit(sgd_cars, rep("a", 32)), "numeric")
  expect_error(SGDRegressor$new(early_stopping = TRUE,
                                validation_fraction = 0.99)$fit(
    sgd_cars[1:5, ], mpg[1:5]), "empty")
  expect_error(SGDOneClassSVM$new(nu = 0)$fit(X), "nu")
  expect_error(SGDOneClassSVM$new(learning_rate = "pa1")$fit(X),
               "learning_rate must be")
  expect_warning(SGDRegressor$new(max_iter = 2)$fit(sgd_cars, mpg),
                 "Maximum number of iteration")
})

test_that("clone() and set_params() work for the SGD estimators", {
  m <- SGDClassifier$new(random_state = 0)$fit(sgd_flowers, species)
  copy <- m$clone()
  expect_null(copy$coef_)
  expect_identical(copy$params, m$params)
  copy$set_params(loss = "log_loss", alpha = 0.01)
  expect_identical(m$params$loss, "hinge")
  copy$fit(sgd_flowers, species)
  expect_false(identical(copy$coef_, m$coef_))
  expect_error(copy$set_params(gamma = 1), "no parameter")
  r <- SGDRegressor$new(random_state = 0)$set_params(loss = "huber")
  expect_identical(r$clone()$params$loss, "huber")
  o <- SGDOneClassSVM$new(nu = 0.3)
  expect_identical(o$clone()$params$nu, 0.3)
  s <- LinearSVR$new()$set_params(C = 3)
  expect_identical(s$clone()$params$C, 3)
  # numeric labels and data frames work too
  df <- as.data.frame(sgd_flowers)
  g <- SGDClassifier$new(random_state = 0)$fit(df, as.integer(species))
  expect_identical(g$classes_, 1:3)
  expect_true(all(g$predict(df) %in% 1:3))
})
