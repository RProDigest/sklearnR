test_that("LinearRegression matches scikit-learn", {
  twin <- cbind(1:5, 2 * (1:5))
  y <- c(1, 3, 2, 5, 4)
  models <- list(
    cars = LinearRegression$new()$fit(cars, mpg),
    collinear = LinearRegression$new()$fit(twin, y),
    wide = LinearRegression$new()$fit(cars[1:6, ], mpg[1:6]),
    origin = LinearRegression$new(fit_intercept = FALSE)$fit(flowers[, 1:3],
                                                             flowers[, 4])
  )
  for (name in names(models)) {
    expect_ref(models[[name]]$coef_, paste0("linear_", name, "_coef"))
    expect_ref(models[[name]]$intercept_, paste0("linear_", name, "_intercept"))
    expect_equal(models[[name]]$rank_, ref(paste0("linear_", name, "_rank")))
  }
  expect_ref(models$collinear$predict(cbind(1:3, 0)), "linear_collinear_new")
})

test_that("LogisticRegression reaches scikit-learn's optimum", {
  two <- 51:150
  X <- flowers[two, ]
  y <- species[two]
  models <- list(
    binary = LogisticRegression$new()$fit(X, y),
    strong = LogisticRegression$new(C = 0.01)$fit(X, y),
    weak = LogisticRegression$new(C = 100)$fit(X, y),
    none = LogisticRegression$new(C = Inf)$fit(X, y),
    origin = LogisticRegression$new(fit_intercept = FALSE)$fit(X, y),
    multi = LogisticRegression$new()$fit(flowers, species),
    multi_strong = LogisticRegression$new(C = 0.05)$fit(flowers, species)
  )
  for (name in names(models)) {
    m <- models[[name]]
    X_new <- if (startsWith(name, "multi")) flowers else X
    key <- paste0("logit_", name)
    expect_ref(m$coef_, paste0(key, "_coef"), 1e-5)
    expect_ref(m$intercept_, paste0(key, "_intercept"), 1e-5)
    expect_ref(m$predict_proba(X_new), paste0(key, "_proba"), 1e-6)
    expect_ref(m$decision_function(X_new), paste0(key, "_decision"), 1e-4)
  }
})

test_that("LogisticRegression passes its scores on through a pipeline", {
  pipe <- Pipeline$new(list(StandardScaler$new(), LogisticRegression$new()))
  pipe$fit(flowers, species)
  expect_identical(colnames(pipe$decision_function(flowers)), levels(species))
  expect_identical(predict(pipe, flowers, type = "decision"),
                   pipe$decision_function(flowers))
  search <- GridSearchCV$new(pipe, list(logisticregression__C = c(0.1, 1)))
  expect_equal(dim(search$fit(flowers, species)$decision_function(flowers)),
               c(150, 3))
})

test_that("LogisticRegression is close to a default scikit-learn fit", {
  p <- LogisticRegression$new()$fit(flowers, species)$predict_proba(flowers)
  expect_ref(p, "logit_default_proba", 1e-3)
  expect_equal(unname(rowSums(p)), rep(1, 150))
})

test_that("LogisticRegression copes with collinear and separable data", {
  X <- cbind(flowers[51:150, 1], 2 * flowers[51:150, 1])
  m <- LogisticRegression$new(C = Inf)$fit(X, species[51:150])
  expect_equal(m$coef_[2], 2 * m$coef_[1])
  perfect <- LogisticRegression$new()$fit(matrix(1:10), rep(0:1, each = 5))
  expect_identical(perfect$predict(matrix(1:10)), rep(0:1, each = 5))
  expect_warning(LogisticRegression$new(max_iter = 1)$fit(flowers, species),
                 "did not converge")
})

test_that("invalid settings are rejected", {
  expect_error(LogisticRegression$new(C = 0)$fit(flowers, species), "C must be")
  expect_error(LogisticRegression$new()$fit(flowers, rep(1, 150)), "two classes")
  expect_error(LinearRegression$new()$fit(flowers, species), "numeric response")
})
