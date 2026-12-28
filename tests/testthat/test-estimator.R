test_that("estimators check their input", {
  m <- LinearRegression$new()
  expect_error(m$predict(cars), "Call fit first")
  m$fit(cars, mpg)
  expect_error(m$predict(cars[, 10:1]), "order changed")
  expect_error(m$fit(cars, mpg[-1]), "one complete target")
  expect_error(m$fit(cbind(a = c(1, NA)), 1:2), "complete numeric")
  expect_error(m$fit(iris, 1:150), "complete numeric")
})

test_that("a failed refit keeps the previous model", {
  pca <- PCA$new(3)$fit(flowers)
  before <- pca$components_
  expect_error(pca$fit(flowers[, 1:2]), "n_components")
  expect_identical(pca$components_, before)
})

test_that("clone gives an unfitted copy with the same settings", {
  m <- LogisticRegression$new(C = 0.5)$fit(flowers, species)
  copy <- m$clone()
  expect_null(copy$coef_)
  expect_identical(copy$params$C, 0.5)
  expect_false(is.null(m$coef_))
})

test_that("one-row prediction works for every model", {
  row <- flowers[1, , drop = FALSE]
  for (new in list(LogisticRegression$new, RandomForestClassifier$new)) {
    m <- new()$fit(flowers, species)
    expect_identical(m$predict(row), "setosa")
    expect_identical(dim(m$predict_proba(row)), c(1L, 3L))
  }
})

test_that("pipelines fit clones and name their steps", {
  scaler <- StandardScaler$new()
  p <- Pipeline$new(list(scale = scaler, model = LogisticRegression$new()))
  expect_error(p$predict(flowers), "Call fit first")
  p$fit(flowers, species)
  expect_null(scaler$mean_)
  expect_equal(p$steps_$scale$mean_, colMeans(flowers))
  expect_identical(p$classes_, levels(species))
  expect_identical(p$score(flowers, species),
                   accuracy_score(species, p$predict(flowers)))
  # transformers alone make a transformer pipeline
  tp <- Pipeline$new(list(StandardScaler$new(), PCA$new(n_components = 2)))
  expect_null(tp$predict)
  expect_identical(dim(tp$fit_transform(flowers)), c(150L, 2L))
  expect_equal(tp$transform(flowers), tp$fit_transform(flowers))
  expect_error(Pipeline$new(list(StandardScaler$new(), "x")), "optionally")
})

test_that("printing shows the settings", {
  expect_output(print(PCA$new(2)), "PCA(n_components = 2)", fixed = TRUE)
  p <- Pipeline$new(list(scale = StandardScaler$new(), LinearRegression$new()))
  expect_output(print(p), "scale: StandardScaler()", fixed = TRUE)
})

test_that("set_params changes settings and rejects unknown names", {
  m <- LogisticRegression$new()$set_params(C = 5, max_iter = 20)
  expect_identical(m$clone()$params$C, 5)
  expect_error(m$set_params(c = 1), "no parameter 'c'")
  expect_error(m$set_params(1), "named")
  pca <- PCA$new(2)$set_params(n_components = NULL)
  expect_identical(pca$fit(flowers)$n_components_, 4L)

  p <- Pipeline$new(list(StandardScaler$new(), PCA$new(), LogisticRegression$new()))
  expect_named(p$steps, c("standardscaler", "pca", "logisticregression"))
  p$set_params(pca__n_components = 2, logisticregression__C = 3)
  expect_identical(p$steps$pca$params$n_components, 2)
  expect_error(p$set_params(pca__n_components = 3, pca__k = 1), "'k'")
  expect_identical(p$steps$pca$params$n_components, 2)
  expect_error(p$set_params(svd__k = 1), "no parameter")
  p$set_params(logisticregression = LinearRegression$new())
  expect_false(p$classifier)
  expect_null(p$predict_proba)
})

test_that("step names are generated and checked", {
  p <- Pipeline$new(list(StandardScaler$new(), StandardScaler$new(),
                         LinearRegression$new()))
  expect_named(p$steps,
               c("standardscaler-1", "standardscaler-2", "linearregression"))
  expect_error(Pipeline$new(list(a__b = LinearRegression$new())), "underscores")
  expect_error(Pipeline$new(list(a = StandardScaler$new(),
                                 a = LinearRegression$new())), "unique")
})

test_that("data frames with gaps and text survive splitting", {
  X <- data.frame(a = c("x", NA, "y", "x"), b = c(1, 2, NA, 4))
  d <- train_test_split(X, 1:4, 1, random_state = 0)
  expect_s3_class(d$X_train, "data.frame")
  expect_identical(d$X_test, X[d$y_test, ])
  expect_error(LinearRegression$new()$fit(X, 1:4), "complete numeric")
})
