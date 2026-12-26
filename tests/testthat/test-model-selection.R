test_that("seeded splits pick scikit-learn's rows in the same order", {
  for (seed in c(0, 1, 42, 2^31, 2^32 - 1)) {
    d <- train_test_split(matrix(1:150), 1:150, 0.2, random_state = seed)
    expect_equal(c(d$y_test, d$y_train),
                 ref(paste0("split_", format(seed, scientific = FALSE))))
    expect_identical(d$X_test[, 1], d$y_test)
  }
  d <- train_test_split(matrix(1:5000), 1:5000, 30, random_state = 42)
  expect_equal(c(d$y_test, d$y_train), ref("split_large"))
})

test_that("test_size takes fractions and whole numbers", {
  size <- function(k) nrow(train_test_split(flowers, species, k)$X_test)
  expect_identical(size(0.25), 38L)
  expect_identical(size(30), 30L)
  for (k in list(0, 1.5, -1, NA, "a")) expect_error(size(k), "test_size")
  expect_error(size(150), "no training rows")
})

test_that("random_state leaves the caller's random stream alone", {
  set.seed(7)
  before <- .Random.seed
  train_test_split(flowers, species, random_state = 42)
  RandomForestClassifier$new(5, random_state = 1)$fit(flowers, species)
  expect_identical(.Random.seed, before)
  a <- train_test_split(flowers, species)
  set.seed(7)
  expect_identical(train_test_split(flowers, species), a)
  expect_error(train_test_split(flowers, species, random_state = -1),
               "random_state")
})

test_that("folds are identical to scikit-learn's", {
  y <- strsplit("bbacbbabcbbabcabbbcabba", "")[[1]]
  X <- matrix(seq_along(y))
  fold_of <- function(cv) {
    folds <- cv$split(X, y)
    out <- integer(length(y))
    for (i in seq_along(folds)) {
      out[folds[[i]]$test] <- i
      expect_setequal(unlist(folds[[i]]), seq_along(y))
    }
    out
  }
  expect_equal(fold_of(KFold$new(5)), ref("kfold"))
  expect_equal(fold_of(KFold$new(5, TRUE, 42)), ref("kfold_shuffled"))
  expect_equal(fold_of(StratifiedKFold$new(3)), ref("stratified"))
  expect_equal(fold_of(StratifiedKFold$new(3, TRUE, 42)),
               ref("stratified_shuffled"))
})

test_that("splitters validate their settings", {
  expect_error(KFold$new(1), "n_splits")
  expect_error(KFold$new(5, random_state = 1), "shuffle")
  expect_error(KFold$new(9)$split(matrix(1:5)), "number of rows")
  expect_error(StratifiedKFold$new(5)$split(matrix(1:4), c(1, 1, 2, 2)),
               "every class")
  expect_warning(StratifiedKFold$new(3)$split(matrix(1:5), c(1, 1, 1, 1, 2)),
                 "only 1 rows")
})

test_that("cross_val_score matches scikit-learn", {
  linear <- LinearRegression$new()
  expect_ref(cross_val_score(linear, cars, mpg, cv = 4), "cv_linear")
  cv <- KFold$new(4, shuffle = TRUE, random_state = 42)
  expect_ref(cross_val_score(linear, cars, mpg, cv = cv), "cv_linear_shuffled")
  pipe <- Pipeline$new(list(StandardScaler$new(), PCA$new(2),
                            LogisticRegression$new()))
  expect_ref(cross_val_score(pipe, flowers, species), "cv_pipeline")
  cv <- StratifiedKFold$new(5, shuffle = TRUE, random_state = 42)
  expect_ref(cross_val_score(pipe, flowers, species, cv = cv),
             "cv_pipeline_shuffled")
  expect_null(pipe$steps_)
})
