test_that("forests score like scikit-learn on average", {
  skip_on_cran()
  held_out <- function(new, X, y, size) {
    mean(vapply(0:19, function(s) {
      d <- train_test_split(X, y, size, random_state = s)
      new(200, random_state = s)$fit(d$X_train, d$y_train)$score(d$X_test,
                                                                 d$y_test)
    }, 0))
  }
  expect_equal(held_out(RandomForestRegressor$new, cars, mpg, 0.25),
               ref("forest_regressor"), tolerance = 0.02)
  expect_equal(held_out(RandomForestClassifier$new, flowers, species, 0.4),
               ref("forest_classifier"), tolerance = 0.02)
})

test_that("max_features follows scikit-learn's rules", {
  tried <- function(k) {
    RandomForestRegressor$new(5, 1, max_features = k)$fit(cars, mpg)$forest_$mtry
  }
  default <- RandomForestRegressor$new(5, 1)$fit(cars, mpg)$forest_
  expect_equal(default$mtry, 10)
  expect_equal(tried(1.0), 10)
  expect_equal(tried("sqrt"), 3)
  expect_equal(tried("log2"), 3)
  expect_equal(tried(0.5), 5)
  expect_equal(tried(4), 4)
  expect_equal(tried(1L), 1)
  for (k in list(0, 11, 2.5, "all", NULL)) expect_error(tried(k), "max_features")
  expect_equal(RandomForestClassifier$new(5)$fit(cars, mtcars$am)$forest_$mtry, 3)
})

test_that("seeded forests are reproducible", {
  fit <- function() {
    RandomForestClassifier$new(20, random_state = 42)$fit(flowers, species)
  }
  p <- fit()$predict_proba(flowers)
  expect_identical(p, fit()$predict_proba(flowers))
  expect_equal(unname(rowSums(p)), rep(1, 150))
  expect_identical(colnames(p), levels(species))
})
