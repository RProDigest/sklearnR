draws <- function(space, n, seed, keys) {
  picks <- sample_candidates(space, n, seed)
  t(vapply(picks, function(p) as.numeric(unlist(p[keys])), numeric(length(keys))))
}

test_that("random candidates are the ones scikit-learn draws", {
  for (seed in c(0, 7)) {
    name <- function(x) paste0("draw_", x, "_", seed)
    keys <- c("a", "b", "c", "d")
    expect_ref(draws(list(b = loguniform(1e-3, 1e2), a = randint(2, 40),
                          c = uniform(1, 4), d = c(1, 2, 5, 9)), 25, seed, keys),
               name("dist"), 1e-12)
    grid <- list(a = 0:4, b = 0:5)
    expect_ref(draws(list(a = 0:39, b = 0:29), 9, seed, c("a", "b")), name("few"))
    expect_ref(draws(grid, 12, seed, c("a", "b")), name("some"))
    expect_ref(draws(grid, 30, seed, c("a", "b")), name("all"))
  }
  spaces <- list(list(a = uniform(0, 1)), list(a = randint(5, 9)),
                 list(a = c(20, 30)))
  expect_ref(vapply(sample_candidates(spaces, 20, 3), `[[`, 0, "a"),
             "draw_spaces", 1e-12)
})

test_that("RandomizedSearchCV scores and ranks as scikit-learn does", {
  search <- RandomizedSearchCV$new(
    Ridge$new(), list(alpha = loguniform(1e-3, 1e3)), n_iter = 12,
    cv = KFold$new(4, shuffle = TRUE, random_state = 1), random_state = 5,
    return_train_score = TRUE
  )$fit(cars, mpg)
  r <- search$cv_results_
  expect_ref(as.matrix(r[c("param_alpha", "mean_test_score", "std_test_score",
                           "rank_test_score", "mean_train_score")]),
             "random_ridge", 1e-7)
  expect_ref(c(search$best_index_, search$best_score_), "random_ridge_best",
             1e-7)
  expect_equal(search$predict(cars),
               Ridge$new(alpha = search$best_params_$alpha)$
                 fit(cars, mpg)$predict(cars))
  expect_output(print(search), "RandomizedSearchCV over 12 candidates")
  expect_identical(search$clone()$fit(cars, mpg)$best_params_,
                   search$best_params_)
})

test_that("RandomizedSearchCV follows set.seed() without a random_state", {
  pick <- function() {
    set.seed(4)
    sample_candidates(list(a = uniform(), b = 1:3), 5, NULL)
  }
  expect_identical(pick(), pick())
  before <- get_seed()
  sample_candidates(list(a = uniform()), 5, 1)
  expect_identical(get_seed(), before)
})

test_that("wrong random searches are refused with a reason", {
  new <- function(...) RandomizedSearchCV$new(Ridge$new(), ...)
  expect_error(new(list(1:3)), "param_distributions")
  expect_error(new(list(alpha = 1:3), n_iter = 0), "n_iter")
  expect_error(new(list(alpha = 1:3), random_state = -1), "random_state")
  expect_warning(new(list(alpha = 1:3), cv = 3)$fit(cars, mpg),
                 "has 3 candidates")
  expect_error(loguniform(0, 1), "above zero")
  expect_error(randint(3, 3), "below")
  expect_error(uniform(0, 0), "above zero")
  expect_output(print(randint(1, 5)), "randint(1, 5)", fixed = TRUE)
})

expect_halving <- function(search, X, y, name, keys) {
  search$fit(X, y)
  r <- search$all_cv_results_
  expect_ref(as.matrix(r[c("iter", "n_resources", paste0("param_", keys),
                           "mean_test_score", "mean_train_score")]), name, 1e-7)
  expect_ref(c(search$best_index_, search$best_score_, search$n_iterations_,
               search$n_required_iterations_, search$n_possible_iterations_,
               search$n_remaining_candidates_, search$min_resources_,
               search$max_resources_), paste0(name, "_info"), 1e-7)
  expect_ref(search$cv_results_$rank_test_score, paste0(name, "_last_rank"))
}

test_that("HalvingGridSearchCV agrees with scikit-learn in every round", {
  # no nearest neighbours here: iris has ties in distance
  grid <- list(var_smoothing = 10^(-9:6))
  keys <- "var_smoothing"
  bayes <- GaussianNB$new()
  expect_halving(HalvingGridSearchCV$new(bayes, grid, random_state = 0),
                 flowers, species, "halving_rows", keys)
  expect_halving(HalvingGridSearchCV$new(
    bayes, list(var_smoothing = 10^(-3:2)), factor = 2,
    min_resources = "smallest", random_state = 4,
    cv = StratifiedKFold$new(3, shuffle = TRUE, random_state = 2)
  ), flowers, species, "halving_small", keys)
  expect_halving(HalvingGridSearchCV$new(
    bayes, grid, factor = 2, max_resources = 60, aggressive_elimination = TRUE,
    random_state = 1
  ), flowers, species, "halving_aggressive", keys)
  expect_halving(HalvingGridSearchCV$new(
    Ridge$new(), list(alpha = c(0.01, 0.1, 1, 10, 100, 1000)),
    cv = KFold$new(4), factor = 2, random_state = 3
  ), rbind(cars, cars * 1.01, cars * 0.98), c(mpg, mpg + 1, mpg - 1),
  "halving_ridge", "alpha")
})

test_that("a parameter can be the resource", {
  expect_halving(HalvingGridSearchCV$new(
    KNeighborsRegressor$new(), list(weights = c("uniform", "distance"),
                                    p = 1:3),
    resource = "n_neighbors", max_resources = 9, factor = 2, cv = KFold$new(4)
  ), cars, mpg, "halving_parameter", c("p", "n_neighbors"))

  search <- HalvingGridSearchCV$new(
    DecisionTreeRegressor$new(random_state = 0),
    list(min_samples_leaf = c(1, 2, 4, 6)), resource = "max_depth",
    max_resources = 4, factor = 2, cv = KFold$new(4)
  )$fit(cars, mpg)
  expect_identical(search$n_resources_, c(1, 2, 4))
  expect_identical(search$n_candidates_, c(4, 2, 1))
  expect_identical(search$best_params_$max_depth, 4)
  expect_identical(search$all_cv_results_$param_max_depth,
                   search$all_cv_results_$n_resources)
})

test_that("halving searches refit, clone and answer R's generics", {
  search <- HalvingGridSearchCV$new(
    KNeighborsClassifier$new(), list(n_neighbors = 1:6), random_state = 0
  )
  expect_error(search$predict(flowers), "Call fit first")
  search$fit(flowers, species)
  expect_identical(search$predict(flowers),
                   KNeighborsClassifier$new(
                     n_neighbors = search$best_params_$n_neighbors
                   )$fit(flowers, species)$predict(flowers))
  expect_identical(search$clone()$fit(flowers, species)$all_cv_results_,
                   search$all_cv_results_)
  expect_output(print(search), "HalvingGridSearchCV over 6 candidates")
  skip_if_not_installed("generics")
  expect_s3_class(generics::tidy(search), "data.frame")
  expect_identical(nrow(generics::glance(search)), 1L)
})

test_that("wrong halving searches are refused with a reason", {
  new <- function(...) {
    HalvingGridSearchCV$new(KNeighborsClassifier$new(),
                            list(n_neighbors = 1:4), ...)
  }
  expect_error(new(factor = 1), "factor")
  expect_error(new(resource = "leaf_size"), "max_resources")
  expect_error(new(resource = "n_neighbors", max_resources = 9), "searched")
  expect_error(new(resource = "nothing", max_resources = 9)$
                 fit(flowers, species), "nothing")
  expect_error(new(min_resources = 500)$fit(flowers, species), "more than")
})
