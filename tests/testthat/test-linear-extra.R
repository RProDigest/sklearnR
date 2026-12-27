test_that("Ridge, RidgeClassifier and RidgeCV match scikit-learn", {
  m <- Ridge$new(alpha = 1)$fit(cars, mpg)
  expect_ref(m$coef_, "ridge_coef")
  expect_ref(m$intercept_, "ridge_intercept")
  multi <- Ridge$new(alpha = 2)$fit(wt_hp, cars[, c("qsec", "cyl")])
  expect_ref(multi$coef_, "ridge_multi_coef")
  expect_ref(multi$intercept_, "ridge_multi_intercept")
  clf <- RidgeClassifier$new()$fit(flowers, species)
  expect_ref(clf$coef_, "ridgeclf_coef")
  expect_ref(clf$intercept_, "ridgeclf_intercept")
  expect_ref(clf$decision_function(flowers), "ridgeclf_decision")
  cv <- RidgeCV$new(alphas = c(0.01, 0.1, 1, 10, 100))$fit(cars, mpg)
  expect_equal(cv$alpha_, ref("ridgecv_alpha"))
  expect_ref(cv$coef_, "ridgecv_coef", 1e-9)
})

test_that("Lasso and ElasticNet reach scikit-learn's optimum", {
  lasso <- Lasso$new(alpha = 0.5, tol = 1e-12, max_iter = 1e5)$fit(cars, mpg)
  expect_ref(lasso$coef_, "lasso_coef", 1e-8)
  expect_ref(lasso$intercept_, "lasso_intercept", 1e-7)
  enet <- ElasticNet$new(alpha = 0.5, l1_ratio = 0.3, tol = 1e-12,
                         max_iter = 1e5)$fit(cars, mpg)
  expect_ref(enet$coef_, "enet_coef", 1e-8)
  expect_ref(enet$intercept_, "enet_intercept", 1e-7)
  expect_equal(sum(lasso$coef_ == 0), sum(ref("lasso_coef") == 0))
})

test_that("BayesianRidge follows scikit-learn's updates", {
  m <- BayesianRidge$new()$fit(cars, mpg)
  expect_ref(m$coef_, "bayes_coef")
  expect_ref(m$intercept_, "bayes_intercept", 1e-7)
  expect_ref(c(m$alpha_, m$lambda_), "bayes_precisions", 1e-7)
  expect_ref(m$predict_std(cars[1:5, ]), "bayes_std")
})

test_that("HuberRegressor and OrthogonalMatchingPursuit match", {
  h <- HuberRegressor$new()$fit(wt_hp, mpg)
  expect_ref(h$coef_, "huber_coef", 1e-4)
  expect_ref(h$intercept_, "huber_intercept", 1e-3)
  expect_ref(h$scale_, "huber_scale", 1e-3)
  omp <- OrthogonalMatchingPursuit$new(n_nonzero_coefs = 3)$fit(cars, mpg)
  expect_ref(omp$coef_, "omp_coef")
  expect_ref(omp$intercept_, "omp_intercept", 1e-10)
})

test_that("generalised linear models match scikit-learn", {
  models <- list(poisson = PoissonRegressor$new(alpha = 0.1),
                 gamma = GammaRegressor$new(alpha = 0.1),
                 tweedie = TweedieRegressor$new(power = 1.5, alpha = 0.1),
                 normal = TweedieRegressor$new(power = 0, alpha = 0.1))
  for (name in names(models)) {
    m <- models[[name]]$fit(wt_hp, mpg)
    expect_ref(m$coef_, paste0(name, "_coef"), 1e-7)
    expect_ref(m$intercept_, paste0(name, "_intercept"), 1e-7)
    expect_ref(m$score(wt_hp, mpg), paste0(name, "_score"), 1e-8)
  }
  expect_error(PoissonRegressor$new()$fit(wt_hp, -mpg), "outside the range")
})

test_that("Perceptron without shuffling repeats scikit-learn's updates", {
  m <- Perceptron$new(shuffle = FALSE)$fit(flowers, species)
  expect_ref(m$coef_, "perceptron_coef")
  expect_ref(m$intercept_, "perceptron_intercept")
  expect_equal(m$n_iter_, ref("perceptron_iter"))
  shuffled <- Perceptron$new(random_state = 1)$fit(flowers, species)
  expect_identical(shuffled$coef_,
                   Perceptron$new(random_state = 1)$fit(flowers, species)$coef_)
})

test_that("LinearSVC reaches liblinear's optimum", {
  m <- LinearSVC$new()$fit(flowers, species)
  expect_ref(m$coef_, "linearsvc_coef", 1e-6)
  expect_ref(m$intercept_, "linearsvc_intercept", 1e-6)
})
