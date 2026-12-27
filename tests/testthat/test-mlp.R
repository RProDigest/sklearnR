# MLPClassifier and MLPRegressor against data-raw/sklearn_reference_mlp.py

mlp_pop_scale <- function(m) {
  sweep(sweep(m, 2, colMeans(m)), 2,
        apply(m, 2, function(v) sqrt(mean((v - mean(v))^2))), "/")
}
scaled_flowers <- mlp_pop_scale(flowers)
two <- versicolor_virginica
mpg10 <- mpg / 10

# Weights written for case `name`: what is "" (fitted) or "start_"
mlp_ref_weights <- function(name, units, what = "") {
  L <- length(units) - 1
  list(W = lapply(seq_len(L), function(l) {
         matrix(ref(paste0(name, "_", what, "coef", l)), units[l], units[l + 1])
       }),
       b = lapply(seq_len(L), function(l) {
         ref(paste0(name, "_", what, "int", l))
       }))
}

mlp_set_start <- function(model, name, units) {
  w <- mlp_ref_weights(name, units, "start_")
  model$coefs_ <- w$W
  model$intercepts_ <- w$b
  model
}

mlp_expect_fit <- function(model, name, tol = 1e-10) {
  for (l in seq_along(model$coefs_)) {
    expect_ref(model$coefs_[[l]], paste0(name, "_coef", l), tol)
    expect_ref(model$intercepts_[[l]], paste0(name, "_int", l), tol)
  }
  expect_equal(model$n_iter_, ref(paste0(name, "_n_iter")))
  expect_equal(model$t_, ref(paste0(name, "_t")))
  expect_lt(abs(model$loss_ - ref(paste0(name, "_loss"))), tol)
  if (!is.null(model$loss_curve_)) {
    expect_ref(model$loss_curve_, paste0(name, "_curve"), tol)
  }
  if (!is.null(model$validation_scores_)) {
    expect_ref(model$validation_scores_, paste0(name, "_val"), tol)
    expect_equal(model$best_validation_score_, ref(paste0(name, "_best_val")),
                 tolerance = tol)
  }
}

test_that("initial weights are those NumPy draws for scikit-learn", {
  w <- mlp_init(c(10, 5, 3, 1), "relu", mlp_rng(7))
  expected <- mlp_ref_weights("mlp_init_reg", c(10, 5, 3, 1))
  expect_equal(w$W, expected$W, tolerance = 1e-15)
  expect_equal(w$b, expected$b, tolerance = 1e-15)
  w <- mlp_init(c(4, 4, 3), "logistic", mlp_rng(11))
  expected <- mlp_ref_weights("mlp_init_logistic", c(4, 4, 3))
  expect_equal(w$W, expected$W, tolerance = 1e-15)
  expect_equal(w$b, expected$b, tolerance = 1e-15)
})

test_that("adam and sgd follow scikit-learn from the same starting weights", {
  m <- MLPClassifier$new(hidden_layer_sizes = 6, max_iter = 25,
                         batch_size = 32, shuffle = FALSE, random_state = 0,
                         warm_start = TRUE)
  mlp_set_start(m, "mlp_given_adam", c(4, 6, 3))
  expect_warning(m$fit(scaled_flowers, species), "Maximum iterations \\(25\\)")
  mlp_expect_fit(m, "mlp_given_adam")
  expect_identical(m$out_activation_, "softmax")
  expect_identical(m$n_outputs_, 3L)

  settings <- list(
    constant = list(),
    momentum = list(nesterovs_momentum = FALSE, momentum = 0.5),
    invscaling = list(learning_rate = "invscaling", learning_rate_init = 0.05,
                      power_t = 0.3),
    adaptive = list(learning_rate = "adaptive"))
  for (case in names(settings)) {
    args <- utils::modifyList(
      list(hidden_layer_sizes = c(5, 3), solver = "sgd",
           learning_rate_init = 0.01, batch_size = 8, shuffle = FALSE,
           max_iter = 150, tol = 1e-3, n_iter_no_change = 3, random_state = 0,
           warm_start = TRUE),
      settings[[case]])
    m <- do.call(MLPRegressor$new, args)
    name <- paste0("mlp_given_", case)
    mlp_set_start(m, name, c(10, 5, 3, 1))
    m$fit(scaled_cars, mpg10)
    mlp_expect_fit(m, name)
    expect_equal(m$best_loss_, min(m$loss_curve_))
  }
})

test_that("lbfgs follows scikit-learn closely from the same starting weights", {
  m <- MLPClassifier$new(hidden_layer_sizes = 4, solver = "lbfgs",
                         max_iter = 60, random_state = 0, warm_start = TRUE)
  mlp_set_start(m, "mlp_given_lbfgs", c(4, 4, 1))
  m$fit(scaled_flowers[two, ], species[two])
  mlp_expect_fit(m, "mlp_given_lbfgs", 1e-6)
  expect_null(m$loss_curve_)
  expect_identical(m$out_activation_, "logistic")
})

test_that("partial_fit epochs match scikit-learn's", {
  m <- MLPClassifier$new(hidden_layer_sizes = 5, batch_size = 40,
                         random_state = 5)
  mlp_set_start(m, "mlp_partial_adam", c(4, 5, 3))
  for (i in 1:3) m$partial_fit(scaled_flowers, species,
                               classes = levels(species))
  mlp_expect_fit(m, "mlp_partial_adam")
  expect_length(m$loss_curve_, 3)
  expect_identical(m$classes_, levels(species))

  r <- MLPRegressor$new(hidden_layer_sizes = 4, solver = "sgd",
                        learning_rate = "invscaling",
                        learning_rate_init = 0.02, batch_size = 10,
                        random_state = 6)
  mlp_set_start(r, "mlp_partial_sgd", c(10, 4, 1))
  for (i in 1:4) r$partial_fit(scaled_cars, mpg10)
  mlp_expect_fit(r, "mlp_partial_sgd")

  # without starting weights the first call draws them; later calls go on
  fresh <- MLPClassifier$new(hidden_layer_sizes = 3, random_state = 0)
  fresh$partial_fit(scaled_flowers[1:60, ], species[1:60],
                    classes = levels(species))
  fresh$partial_fit(scaled_flowers[61:150, ], species[61:150])
  expect_identical(fresh$t_, 150)
  expect_length(fresh$loss_curve_, 2)
  expect_identical(fresh$n_iter_, 1)
})

test_that("seeded fits reach scikit-learn's weights", {
  m <- suppressWarnings(MLPClassifier$new(hidden_layer_sizes = 6, max_iter = 30,
                                          random_state = 0)$
                          fit(scaled_flowers, species))
  mlp_expect_fit(m, "mlp_seed_adam")
  r <- MLPRegressor$new(hidden_layer_sizes = c(5, 3), solver = "sgd",
                        learning_rate = "adaptive", learning_rate_init = 0.01,
                        batch_size = 8, max_iter = 150, tol = 1e-3,
                        n_iter_no_change = 3, random_state = 2)$
    fit(scaled_cars, mpg10)
  mlp_expect_fit(r, "mlp_seed_sgd")
  p <- suppressWarnings(MLPRegressor$new(loss = "poisson",
                                         hidden_layer_sizes = 4,
                                         learning_rate_init = 0.01,
                                         max_iter = 80, random_state = 1)$
                          fit(scaled_cars[, -10], cars[, "carb"]))
  mlp_expect_fit(p, "mlp_seed_poisson")
  expect_identical(p$out_activation_, "exp")
  expect_true(all(p$predict(scaled_cars[, -10]) > 0))
})

test_that("lbfgs matches scikit-learn's iterations and honours max_fun", {
  m <- MLPClassifier$new(hidden_layer_sizes = 6, solver = "lbfgs",
                         random_state = 0)$fit(scaled_flowers, species)
  mlp_expect_fit(m, "mlp_seed_lbfgs", 1e-6)
  expect_warning(
    r <- MLPRegressor$new(hidden_layer_sizes = c(8, 4), solver = "lbfgs",
                          random_state = 3, max_fun = 30)$
      fit(scaled_cars, mpg),
    "lbfgs failed to converge after 25 iteration")
  mlp_expect_fit(r, "mlp_seed_maxfun", 1e-8)
})

test_that("early stopping keeps the best weights as scikit-learn does", {
  m <- MLPClassifier$new(hidden_layer_sizes = 5, learning_rate_init = 0.05,
                         early_stopping = TRUE, random_state = 4)$
    fit(scaled_flowers[two, ], species[two])
  mlp_expect_fit(m, "mlp_es_binary")
  expect_null(m$best_loss_)
  expect_identical(m$best_validation_score_, max(m$validation_scores_))
  m <- MLPClassifier$new(hidden_layer_sizes = 5, learning_rate_init = 0.05,
                         early_stopping = TRUE, validation_fraction = 0.2,
                         n_iter_no_change = 5, random_state = 8)$
    fit(scaled_flowers, species)
  mlp_expect_fit(m, "mlp_es_multi")
  r <- MLPRegressor$new(hidden_layer_sizes = 4, solver = "sgd",
                        learning_rate_init = 0.01, early_stopping = TRUE,
                        validation_fraction = 0.25, batch_size = 4,
                        random_state = 9)$fit(scaled_cars, mpg10)
  mlp_expect_fit(r, "mlp_es_reg")
  # the kept weights are not the last ones
  expect_gt(which.max(r$validation_scores_), 1)
  expect_lt(which.max(r$validation_scores_), r$n_iter_)
})

test_that("warm_start continues as in scikit-learn", {
  m <- MLPRegressor$new(hidden_layer_sizes = 4, learning_rate_init = 0.05,
                        max_iter = 10, random_state = 3, warm_start = TRUE)
  suppressWarnings(m$fit(scaled_cars, mpg10))
  suppressWarnings(m$fit(scaled_cars, mpg10))
  mlp_expect_fit(m, "mlp_warm")
  expect_length(m$loss_curve_, 20)

  m <- MLPClassifier$new(hidden_layer_sizes = 5, learning_rate_init = 0.05,
                         early_stopping = TRUE, random_state = 4,
                         warm_start = TRUE, n_iter_no_change = 2)
  m$fit(scaled_flowers[two, ], species[two])
  m$set_params(max_iter = 4)$fit(scaled_flowers[two, ], species[two])
  mlp_expect_fit(m, "mlp_warm_es")

  # without warm_start a second fit starts again
  cold <- MLPRegressor$new(hidden_layer_sizes = 4, learning_rate_init = 0.05,
                           max_iter = 10, random_state = 3)
  first <- suppressWarnings(cold$fit(scaled_cars, mpg10))$coefs_
  expect_identical(suppressWarnings(cold$fit(scaled_cars, mpg10))$coefs_,
                   first)
})

test_that("seeds make fits reproducible and leave R's stream alone", {
  set.seed(1)
  a <- suppressWarnings(MLPClassifier$new(hidden_layer_sizes = 3,
                                          max_iter = 5)$
                          fit(scaled_flowers, species))$coefs_
  set.seed(1)
  b <- suppressWarnings(MLPClassifier$new(hidden_layer_sizes = 3,
                                          max_iter = 5)$
                          fit(scaled_flowers, species))$coefs_
  expect_identical(a, b)
  set.seed(2)
  before <- stats::runif(1)
  set.seed(2)
  suppressWarnings(MLPClassifier$new(hidden_layer_sizes = 3, max_iter = 5,
                                     random_state = 9)$
                     fit(scaled_flowers, species))
  expect_identical(stats::runif(1), before)
})

test_that("clone, set_params and other options work", {
  m <- MLPClassifier$new(hidden_layer_sizes = 3, max_iter = 5,
                         random_state = 1, warm_start = TRUE)
  suppressWarnings(m$fit(scaled_flowers, species))
  copy <- m$clone()
  expect_null(copy$coefs_)
  expect_identical(copy$params, m$params)
  expect_identical(suppressWarnings(copy$fit(scaled_flowers, species))$t_, 750)
  expect_identical(m$set_params(early_stopping = TRUE)$params$early_stopping,
                   TRUE)
  expect_error(m$set_params(learning_rate_schedule = 1), "no parameter")
  expect_identical(names(MLPRegressor$new()$params)[1:2],
                   c("loss", "hidden_layer_sizes"))

  linear <- MLPRegressor$new(hidden_layer_sizes = integer(0), solver = "lbfgs",
                             random_state = 0)$fit(scaled_cars, mpg)
  expect_length(linear$coefs_, 1)
  expect_gt(linear$score(scaled_cars, mpg), 0.8)
  expect_output(suppressWarnings(
    MLPRegressor$new(hidden_layer_sizes = 2, max_iter = 2, verbose = TRUE,
                     random_state = 0)$fit(scaled_cars, mpg10)),
    "Iteration 2, loss = ")
  multi <- MLPRegressor$new(hidden_layer_sizes = 4, solver = "lbfgs",
                            max_iter = 1000, random_state = 0)$
    fit(scaled_cars[, -c(1, 3)], scaled_cars[, c(1, 3)])
  expect_identical(dim(multi$predict(scaled_cars[, -c(1, 3)])), c(32L, 2L))
  expect_identical(multi$n_outputs_, 2L)
  expect_warning(MLPRegressor$new(hidden_layer_sizes = 2, batch_size = 50,
                                  max_iter = 3, tol = 1e9, n_iter_no_change = 1,
                                  random_state = 0)$
                   fit(scaled_cars, mpg10), "clipped")
})

test_that("invalid settings and calls are rejected", {
  x <- scaled_flowers
  expect_error(MLPClassifier$new(solver = "lbfgs")$partial_fit(x, species),
               "only available for the stochastic")
  expect_error(MLPClassifier$new(early_stopping = TRUE)$
                 partial_fit(x, species, classes = levels(species)),
               "does not support early_stopping")
  expect_error(MLPClassifier$new()$partial_fit(x, species),
               "classes must be passed")
  m <- MLPClassifier$new(hidden_layer_sizes = 2, random_state = 0)
  m$partial_fit(x[1:100, ], species[1:100], classes = levels(species))
  expect_error(m$partial_fit(x, species, classes = c("a", "b")),
               "not the same")
  expect_error(m$partial_fit(x, rep("other", 150)), "not in `classes_`")
  expect_error(m$partial_fit(x[, 1:3], species), "Feature")
  w <- MLPClassifier$new(hidden_layer_sizes = 2, max_iter = 2,
                         warm_start = TRUE, random_state = 0)
  suppressWarnings(w$fit(x, species))
  expect_error(w$fit(x[two, ], species[two]), "same classes")
  expect_error(w$fit(x[, 1:3], species), "Feature")
  bad <- MLPRegressor$new(warm_start = TRUE, hidden_layer_sizes = 3)
  bad$coefs_ <- list(matrix(0, 2, 3), matrix(0, 3, 1))
  bad$intercepts_ <- list(numeric(3), 0)
  expect_error(bad$fit(scaled_cars, mpg), "do not fit")
  expect_error(MLPRegressor$new(loss = "poisson")$fit(scaled_cars, mpg - 20),
               "non-negative")
  expect_error(MLPRegressor$new(loss = "huber")$fit(scaled_cars, mpg), "loss")
  expect_error(MLPClassifier$new(learning_rate = "fast")$fit(x, species),
               "learning_rate")
  expect_error(MLPClassifier$new(momentum = 2)$fit(x, species), "momentum")
  expect_error(MLPClassifier$new(validation_fraction = 1)$fit(x, species),
               "validation_fraction")
  expect_error(MLPClassifier$new(early_stopping = TRUE,
                                 validation_fraction = 0)$fit(x, species),
               "validation_fraction")
  expect_error(MLPClassifier$new(n_iter_no_change = 0)$fit(x, species),
               "n_iter_no_change")
  expect_error(MLPClassifier$new(max_fun = 0)$fit(x, species), "max_fun")
  expect_error(MLPClassifier$new(hidden_layer_sizes = 0)$fit(x, species),
               "hidden_layer_sizes")
  expect_error(MLPClassifier$new(random_state = -1)$fit(x, species),
               "random_state")
  expect_error(MLPRegressor$new(early_stopping = TRUE)$
                 fit(scaled_cars[1:10, ], mpg[1:10]), "too small")
})
