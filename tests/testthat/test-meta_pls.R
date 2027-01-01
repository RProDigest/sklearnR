# GaussianProcessClassifier, PLSCanonical, CCA, PLSSVD, OutputCodeClassifier,
# ClassifierChain and RegressorChain against scikit-learn 1.10.0
# (data-raw/sklearn_reference_meta_pls.py)

two <- 51:150
flowers_two <- flowers[two, ]
species_two <- droplevels(species[two])
query_two <- flowers[seq(51, 150, 7), ] + 0.013
class_code <- function(model, X) match(model$predict(X), model$classes_) - 1

# An L-BFGS-B run to a very tight tolerance, for comparing optima
mp_tight <- function(obj_func, initial_theta, bounds) {
  last <- NULL
  at <- function(t) {
    if (is.null(last) || !identical(last$t, t)) {
      last <<- c(list(t = t), obj_func(t, TRUE))
    }
    last
  }
  r <- stats::optim(initial_theta, function(t) at(t)$value,
                    function(t) at(t)$gradient, method = "L-BFGS-B",
                    lower = bounds[, 1], upper = bounds[, 2],
                    control = list(factr = 1, pgtol = 1e-12, maxit = 1e5,
                                   lmm = 10))
  list(theta = r$par, value = r$value)
}

test_that("GaussianProcessClassifier matches scikit-learn for two classes", {
  gpc <- GaussianProcessClassifier$new()$fit(flowers_two, species_two)
  expect_named(gpc$kernel_, c("constant_value", "length_scale"))
  expect_ref(log(gpc$kernel_), "meta_pls_gpc2_default_theta", 1e-8)
  expect_ref(gpc$log_marginal_likelihood(), "meta_pls_gpc2_default_lml", 1e-10)
  expect_ref(gpc$predict_proba(query_two), "meta_pls_gpc2_default_proba", 1e-8)
  expect_ref(class_code(gpc, query_two), "meta_pls_gpc2_default_predict", 0.5)
  tight <- GaussianProcessClassifier$new(optimizer = mp_tight)$fit(
    flowers_two, species_two)
  expect_ref(log(tight$kernel_), "meta_pls_gpc2_tight_theta", 1e-6)
  expect_ref(tight$log_marginal_likelihood_value_, "meta_pls_gpc2_tight_lml",
             1e-10)
  expect_ref(tight$predict_proba(query_two), "meta_pls_gpc2_tight_proba", 1e-7)
  fixed <- GaussianProcessClassifier$new(optimizer = NULL)$fit(
    flowers_two, species_two)
  expect_ref(log(fixed$kernel_), "meta_pls_gpc2_fixed_theta", 1e-12)
  expect_ref(fixed$log_marginal_likelihood_value_, "meta_pls_gpc2_fixed_lml",
             1e-10)
  expect_ref(fixed$predict_proba(query_two), "meta_pls_gpc2_fixed_proba", 1e-10)
  lat <- fixed$latent_mean_and_variance(query_two)
  expect_ref(lat$latent_mean, "meta_pls_gpc_latent_mean", 1e-10)
  expect_ref(lat$latent_var, "meta_pls_gpc_latent_var", 1e-10)
  expect_ref(fixed$log_marginal_likelihood(log(c(2, 0.5))),
             "meta_pls_gpc_lml_at", 1e-10)
  expect_equal(unname(rowSums(fixed$predict_proba(query_two))),
               rep(1, nrow(query_two)))
})

test_that("GaussianProcessClassifier matches scikit-learn for three classes", {
  gpc <- GaussianProcessClassifier$new()$fit(flowers, species)
  expect_identical(dim(gpc$kernel_), c(3L, 2L))
  expect_ref(log(gpc$kernel_), "meta_pls_gpc3_default_theta", 1e-8)
  expect_ref(gpc$log_marginal_likelihood_value_, "meta_pls_gpc3_default_lml",
             1e-10)
  expect_ref(gpc$predict_proba(query), "meta_pls_gpc3_default_proba", 1e-8)
  expect_ref(class_code(gpc, query), "meta_pls_gpc3_default_predict", 0.5)
  fixed <- GaussianProcessClassifier$new(optimizer = NULL)$fit(flowers, species)
  expect_ref(fixed$log_marginal_likelihood_value_, "meta_pls_gpc3_fixed_lml",
             1e-10)
  expect_ref(fixed$predict_proba(query), "meta_pls_gpc3_fixed_proba", 1e-10)
  expect_ref(class_code(fixed, query), "meta_pls_gpc3_fixed_predict", 0.5)
  expect_ref(fixed$log_marginal_likelihood(log(c(2, 0.5))),
             "meta_pls_gpc3_lml_at", 1e-10)
  expect_equal(fixed$log_marginal_likelihood(rep(0, 6)),
               fixed$log_marginal_likelihood_value_)
  ovo <- GaussianProcessClassifier$new(multi_class = "one_vs_one")$fit(
    flowers, species)
  expect_ref(log(ovo$kernel_), "meta_pls_gpc_ovo_theta", 1e-8)
  expect_ref(ovo$log_marginal_likelihood_value_, "meta_pls_gpc_ovo_lml", 1e-10)
  expect_ref(class_code(ovo, flowers), "meta_pls_gpc_ovo_predict", 0.5)
  expect_error(ovo$predict_proba(flowers), "no probabilities")
  expect_error(gpc$latent_mean_and_variance(flowers), "two")
})

test_that("GaussianProcessClassifier optimum, restarts and per-feature scales", {
  skip_on_cran()
  tight <- GaussianProcessClassifier$new(optimizer = mp_tight)$fit(
    flowers, species)
  expect_ref(log(tight$kernel_), "meta_pls_gpc3_tight_theta", 1e-6)
  expect_ref(tight$log_marginal_likelihood_value_, "meta_pls_gpc3_tight_lml",
             1e-10)
  expect_ref(tight$predict_proba(query), "meta_pls_gpc3_tight_proba", 1e-7)
  restart <- GaussianProcessClassifier$new(n_restarts_optimizer = 2,
                                           random_state = 0)
  restart$fit(flowers_two, species_two)
  expect_ref(log(restart$kernel_), "meta_pls_gpc_restart_theta", 1e-8)
  expect_ref(restart$log_marginal_likelihood_value_,
             "meta_pls_gpc_restart_lml", 1e-10)
  ard <- GaussianProcessClassifier$new(length_scale = rep(1, 4),
                                       optimizer = mp_tight)
  ard$fit(flowers_two, species_two)
  expect_length(ard$kernel_, 5)
  expect_ref(log(ard$kernel_), "meta_pls_gpc_ard_theta", 1e-6)
  expect_ref(ard$log_marginal_likelihood_value_, "meta_pls_gpc_ard_lml", 1e-10)
  expect_ref(ard$predict_proba(query_two), "meta_pls_gpc_ard_proba", 1e-7)
})

test_that("GaussianProcessClassifier checks its input and copies cleanly", {
  x <- flowers_two[, 3:4]
  expect_error(GaussianProcessClassifier$new(multi_class = "ovr")$fit(
    flowers, species), "multi_class")
  expect_error(GaussianProcessClassifier$new(length_scale = c(1, 2, 3))$fit(
    x, species_two), "length_scale")
  expect_error(GaussianProcessClassifier$new(optimizer = "bfgs")$fit(
    x, species_two), "optimizer")
  expect_error(GaussianProcessClassifier$new(max_iter_predict = 0)$fit(
    x, species_two), "max_iter_predict")
  expect_error(GaussianProcessClassifier$new(
    optimizer = function(f, t, b) t)$fit(x, species_two), "list")
  expect_error(GaussianProcessClassifier$new()$predict(x), "fit first")
  gpc <- GaussianProcessClassifier$new(optimizer = NULL)$fit(x, species_two)
  expect_error(gpc$log_marginal_likelihood(1:3), "theta")
  expect_error(gpc$predict(x[, 1, drop = FALSE]), "changed")
  copy <- gpc$clone()$set_params(length_scale = 0.5)
  expect_equal(copy$params$length_scale, 0.5)
  expect_null(copy$kernel_)
  copy$fit(x, species_two)
  expect_equal(unname(copy$kernel_), c(1, 0.5))
  expect_equal(unname(gpc$kernel_), c(1, 1))
  expect_gt(copy$score(x, species_two), 0.9)
  a <- GaussianProcessClassifier$new(n_restarts_optimizer = 1)
  set.seed(5)
  t1 <- a$fit(x, species_two)$kernel_
  set.seed(5)
  t2 <- a$fit(x, species_two)$kernel_
  expect_identical(t1, t2)
})

pls_x <- cars[, c("disp", "hp", "drat", "wt")]
pls_y <- cbind(mpg = mpg, qsec = cars[, "qsec"], carb = cars[, "carb"])

expect_pls_ref <- function(model, key, tol = 1e-10) {
  for (a in c("x_weights", "y_weights", "x_loadings", "y_loadings",
              "x_rotations", "y_rotations", "coef", "intercept")) {
    expect_ref(model[[paste0(a, "_")]], paste0(key, a), tol)
  }
  s <- model$transform(pls_x, pls_y)
  expect_ref(s$x_scores, paste0(key, "xscores"), tol)
  expect_ref(s$y_scores, paste0(key, "yscores"), tol)
  expect_equal(model$transform(pls_x), s$x_scores)
  back <- model$inverse_transform(s$x_scores, s$y_scores)
  expect_ref(back$X, paste0(key, "xinverse"), 1e-9)
  expect_ref(back$Y, paste0(key, "yinverse"), tol)
  expect_equal(model$inverse_transform(s$x_scores), back$X)
  expect_ref(model$predict(pls_x), paste0(key, "predict"), tol)
  expect_ref(model$score(pls_x, pls_y), paste0(key, "score"), tol)
}

test_that("PLSCanonical and CCA match scikit-learn", {
  pls <- PLSCanonical$new()$fit(pls_x, pls_y)
  expect_pls_ref(pls, "meta_pls_plsca_")
  expect_ref(pls$n_iter_, "meta_pls_plsca_n_iter", 0.5)
  svd_fit <- PLSCanonical$new(3, algorithm = "svd")$fit(pls_x, pls_y)
  expect_pls_ref(svd_fit, "meta_pls_plsca_svd_")
  expect_null(svd_fit$n_iter_)
  raw <- PLSCanonical$new(2, scale = FALSE, tol = 1e-12)$fit(pls_x, pls_y)
  expect_pls_ref(raw, "meta_pls_plsca_raw_")
  cca <- CCA$new(2, tol = 1e-12, max_iter = 5000)$fit(pls_x, pls_y)
  expect_pls_ref(cca, "meta_pls_cca_")
  expect_ref(cca$n_iter_, "meta_pls_cca_n_iter", 0.5)
  one <- CCA$new(1)$fit(pls_x, mpg)
  expect_ref(one$x_weights_, "meta_pls_cca1_xweights", 1e-10)
  expect_ref(one$predict(pls_x), "meta_pls_cca1_predict", 1e-10)
  expect_null(dim(one$predict(pls_x)))
  expect_equal(rownames(pls$coef_), colnames(pls_y))
  expect_equal(colnames(pls$predict(pls_x)), colnames(pls_y))
})

test_that("PLSSVD matches scikit-learn", {
  m <- PLSSVD$new(3)$fit(pls_x, pls_y)
  expect_ref(m$x_weights_, "meta_pls_plssvd_x_weights", 1e-10)
  expect_ref(m$y_weights_, "meta_pls_plssvd_y_weights", 1e-10)
  s <- m$transform(pls_x, pls_y)
  expect_ref(s$x_scores, "meta_pls_plssvd_xscores", 1e-10)
  expect_ref(s$y_scores, "meta_pls_plssvd_yscores", 1e-10)
  expect_ref(PLSSVD$new(scale = FALSE)$fit_transform(pls_x, pls_y)$x_scores,
             "meta_pls_plssvd_raw_xscores", 1e-10)
  expect_null(m$predict)
})

test_that("Cross decomposition checks its input and copies cleanly", {
  expect_error(PLSCanonical$new(4)$fit(pls_x, pls_y), "at most 3")
  expect_error(CCA$new(2)$fit(pls_x, mpg), "at most 1")
  expect_error(PLSSVD$new(0)$fit(pls_x, pls_y), "whole number")
  expect_error(PLSCanonical$new(algorithm = "eig")$fit(pls_x, pls_y),
               "algorithm")
  expect_error(PLSCanonical$new()$fit(pls_x, pls_y[-1, ]), "one row per row")
  expect_error(PLSCanonical$new()$transform(pls_x), "fit first")
  m <- PLSCanonical$new()$fit(pls_x, pls_y)
  expect_error(m$transform(pls_x, pls_y[, 1:2]), "3 columns")
  expect_error(m$inverse_transform(matrix(0, 2, 3)), "2 columns")
  copy <- m$clone()$set_params(n_components = 1)
  expect_null(copy$x_weights_)
  expect_identical(dim(copy$fit(pls_x, pls_y)$x_weights_), c(4L, 1L))
  expect_identical(dim(m$x_weights_), c(4L, 2L))
  expect_warning(PLSCanonical$new(1, max_iter = 1)$fit(pls_x, pls_y),
                 "Maximum number of iterations")
})

test_that("OutputCodeClassifier matches scikit-learn's code books", {
  for (seed in c(0, 42)) {
    m <- OutputCodeClassifier$new(LinearDiscriminantAnalysis$new(),
                                  code_size = 2, random_state = seed)
    m$fit(flowers, species)
    expect_ref(m$code_book_, paste0("meta_pls_ecoc_book_", seed), 1e-12)
    expect_ref(class_code(m, flowers), paste0("meta_pls_ecoc_predict_", seed),
               0.5)
  }
  nb <- OutputCodeClassifier$new(GaussianNB$new(), code_size = 3,
                                 random_state = 1)$fit(flowers, species)
  expect_true(all(nb$code_book_ %in% c(0, 1)))
  expect_ref(nb$code_book_, "meta_pls_ecoc_nb_book", 1e-12)
  expect_ref(class_code(nb, flowers), "meta_pls_ecoc_nb_predict", 0.5)
  scores <- vapply(0:49, function(s) {
    OutputCodeClassifier$new(LinearDiscriminantAnalysis$new(),
                             random_state = s)$fit(flowers, species)$score(
                               flowers, species)
  }, 0)
  expect_ref(mean(scores), "meta_pls_ecoc_mean_score", 1e-12)
})

test_that("OutputCodeClassifier without a seed is reproducible and accurate", {
  m <- OutputCodeClassifier$new(LinearDiscriminantAnalysis$new(),
                                code_size = 3)
  set.seed(11)
  a <- m$fit(flowers, species)$code_book_
  set.seed(11)
  b <- m$clone()$fit(flowers, species)$code_book_
  expect_identical(a, b)
  expect_identical(dim(a), c(3L, 9L))
  expect_gt(m$score(flowers, species), ref("meta_pls_ecoc_mean_score") - 0.15)
  reg <- OutputCodeClassifier$new(Ridge$new(), code_size = 2,
                                  random_state = 0)$fit(flowers, species)
  expect_true(all(reg$code_book_ %in% c(0, 1)))
  expect_gt(reg$score(flowers, species), 0.5)
  expect_error(OutputCodeClassifier$new(LinearDiscriminantAnalysis$new(),
                                        code_size = 0.2)$fit(flowers, species),
               "too small")
  expect_error(OutputCodeClassifier$new(LinearDiscriminantAnalysis$new(),
                                        code_size = -1)$fit(flowers, species),
               "positive")
  expect_error(OutputCodeClassifier$new("lda")$fit(flowers, species),
               "estimator")
  expect_error(OutputCodeClassifier$new(LinearDiscriminantAnalysis$new(),
                                        random_state = -1)$fit(flowers, species),
               "random_state")
})

chain_x <- cbind(mpg = mpg, cars[, c("disp", "hp", "wt")])
chain_x <- sweep(sweep(chain_x, 2, colMeans(chain_x)), 2,
                 apply(chain_x, 2, function(v) sqrt(mean((v - mean(v))^2))), "/")
chain_y <- cbind(vs = cars[, "vs"], am = cars[, "am"],
                 gear4 = as.numeric(cars[, "gear"] > 3))

test_that("ClassifierChain matches scikit-learn", {
  logit <- LogisticRegression$new(tol = 1e-12)
  cases <- list(default = list(), order = list(order = c(3, 1, 2)),
                proba = list(order = c(2, 3, 1), chain_method = "predict_proba"),
                cv = list(cv = 3),
                cv_proba = list(cv = 3, chain_method = "predict_proba"),
                random = list(order = "random", random_state = 3))
  for (name in names(cases)) {
    m <- do.call(ClassifierChain$new, c(list(logit), cases[[name]]))
    m$fit(chain_x, chain_y)
    key <- paste0("meta_pls_cchain_", name, "_")
    expect_ref(m$predict_proba(chain_x), paste0(key, "proba"), 1e-10)
    expect_ref(m$predict(chain_x), paste0(key, "predict"), 1e-12)
    expect_ref(m$order_ - 1, paste0(key, "order"), 1e-12)
  }
  expect_equal(colnames(m$predict(chain_x)), colnames(chain_y))
  expect_length(m$classes_, 3)
  expect_identical(m$chain_method_, "predict")
  expect_equal(m$score(chain_x, chain_y),
               mean(apply(m$predict(chain_x) == chain_y, 1, all)))
  methods <- c("decision_function", "predict_log_proba")
  chosen <- function(model) {
    ClassifierChain$new(model, chain_method = methods)$fit(
      chain_x, chain_y)$chain_method_
  }
  expect_identical(chosen(logit), "decision_function")
  expect_identical(chosen(GaussianNB$new()), "predict_log_proba")
  lda <- ClassifierChain$new(LinearDiscriminantAnalysis$new(),
                             chain_method = "decision_function")$fit(
                               chain_x, chain_y)
  expect_identical(dim(lda$decision_function(chain_x)), c(32L, 3L))
  expect_error(ClassifierChain$new(GaussianNB$new())$fit(chain_x, chain_y)$
                 decision_function(chain_x), "no decision_function")
})

test_that("RegressorChain matches scikit-learn", {
  targets <- cbind(mpg = mpg, qsec = cars[, "qsec"], drat = cars[, "drat"])
  cases <- list(default = list(), order = list(order = c(3, 1, 2)),
                cv = list(order = c(2, 3, 1), cv = 3))
  for (name in names(cases)) {
    m <- do.call(RegressorChain$new, c(list(LinearRegression$new()),
                                       cases[[name]]))
    m$fit(wt_hp, targets)
    key <- paste0("meta_pls_rchain_", name, "_")
    expect_ref(m$predict(wt_hp), paste0(key, "predict"), 1e-10)
    expect_ref(m$estimators_[[3]]$coef_, paste0(key, "coef_last"), 1e-10)
  }
  p <- m$predict(wt_hp)
  expect_equal(m$score(wt_hp, targets), mean(vapply(1:3, function(j)
    r2_score(targets[, j], p[, j]), 0)))
  expect_null(m$chain_method_)
  df <- RegressorChain$new(Ridge$new())$fit(mtcars[c("wt", "hp")],
                                           mtcars[c("mpg", "qsec")])
  expect_identical(dim(df$predict(mtcars[c("wt", "hp")])), c(32L, 2L))
})

test_that("Chains check their input, copy cleanly and repeat random orders", {
  logit <- LogisticRegression$new()
  expect_error(ClassifierChain$new(logit, order = c(1, 1, 2))$fit(
    chain_x, chain_y), "permutation")
  expect_error(ClassifierChain$new(logit)$fit(chain_x, chain_y[, 1]), "matrix")
  expect_error(ClassifierChain$new(logit)$fit(chain_x, chain_y[-1, ]),
               "one row per row")
  expect_error(ClassifierChain$new(logit, chain_method = "score")$fit(
    chain_x, chain_y), "chain_method")
  expect_error(ClassifierChain$new(GaussianNB$new(),
                                   chain_method = "decision_function")$
                 fit(chain_x, chain_y), "none of")
  expect_error(RegressorChain$new(Ridge$new())$predict(chain_x), "fit first")
  m <- ClassifierChain$new(logit, order = "random")
  set.seed(2)
  a <- m$fit(chain_x, chain_y)$order_
  set.seed(2)
  b <- m$clone()$fit(chain_x, chain_y)$order_
  expect_identical(a, b)
  expect_setequal(a, 1:3)
  copy <- m$clone()$set_params(order = c(3, 2, 1))
  expect_null(copy$estimators_)
  expect_identical(copy$fit(chain_x, chain_y)$order_, c(3L, 2L, 1L))
  expect_identical(m$order_, a)
  unnamed <- unname(chain_x)
  fit <- RegressorChain$new(LinearRegression$new())$fit(unnamed, chain_y)
  expect_identical(dim(fit$predict(unnamed)), c(32L, 3L))
})
