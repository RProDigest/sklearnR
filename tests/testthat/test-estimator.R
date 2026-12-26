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
  expect_error(Pipeline$new(list(StandardScaler$new())), "ending with a model")
})

test_that("printing shows the settings", {
  expect_output(print(PCA$new(2)), "PCA(n_components = 2)", fixed = TRUE)
  p <- Pipeline$new(list(scale = StandardScaler$new(), LinearRegression$new()))
  expect_output(print(p), "scale: StandardScaler()", fixed = TRUE)
})
