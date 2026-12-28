test_that("sparse Matrix input gives the same fits as dense input", {
  skip_if_not_installed("Matrix")
  set.seed(3)
  dense <- matrix(stats::rbinom(120 * 6, 1, 0.3) * stats::rnorm(120 * 6), 120)
  colnames(dense) <- paste0("f", 1:6)
  sparse <- Matrix::Matrix(dense, sparse = TRUE)
  expect_s4_class(sparse, "dgCMatrix")
  yc <- factor(dense[, 1] + dense[, 2] > 0)
  yr <- dense[, 1] - 2 * dense[, 3] + stats::rnorm(120, sd = 0.1)
  same <- function(make, y, method = "predict") {
    a <- make()$fit(sparse, y)
    b <- make()$fit(dense, y)
    expect_equal(a[[method]](sparse), b[[method]](dense))
  }
  same(function() LinearRegression$new(), yr)
  same(function() Ridge$new(alpha = 0.5), yr)
  same(function() Lasso$new(alpha = 0.01), yr)
  same(function() LogisticRegression$new(), yc, "predict_proba")
  same(function() KNeighborsClassifier$new(n_neighbors = 3), yc)
  same(function() DecisionTreeRegressor$new(random_state = 0), yr)
  same(function() ExtraTreesClassifier$new(n_estimators = 5, random_state = 0),
       yc, "predict_proba")
  counts <- abs(dense)
  nb <- MultinomialNB$new()$fit(Matrix::Matrix(counts, sparse = TRUE),
                                factor(dense[, 1] > 0))
  expect_equal(nb$predict_proba(Matrix::Matrix(counts, sparse = TRUE)),
               MultinomialNB$new()$fit(counts, factor(dense[, 1] > 0))$
                 predict_proba(counts))
  same(function() StandardScaler$new(), NULL, "transform")
  same(function() TruncatedSVD$new(n_components = 2), NULL, "transform")
  expect_equal(KMeans$new(3, random_state = 0)$fit(sparse)$labels_,
               KMeans$new(3, random_state = 0)$fit(dense)$labels_)
  # a sparse block keeps a ColumnTransformer's output sparse
  ct <- ColumnTransformer$new(list(
    list("emb", RandomTreesEmbedding$new(n_estimators = 5, max_depth = 3,
                                         random_state = 0), 1:3),
    list("raw", "passthrough", 4)))
  out <- ct$fit_transform(dense)
  expect_s4_class(out, "dgCMatrix")
  expect_true(ct$sparse_output_)
  expect_identical(colnames(out), ct$get_feature_names_out())
  ct$set_params(sparse_threshold = 0)
  expect_true(is.matrix(ct$fit_transform(dense)))
})

test_that("n_jobs gives the same results as one process", {
  model <- Pipeline$new(list(StandardScaler$new(),
                             LogisticRegression$new()))
  grid <- list(logisticregression__C = c(0.01, 0.1, 1, 10))
  one <- GridSearchCV$new(model, grid, cv = 4)$fit(flowers, species)
  two <- GridSearchCV$new(model, grid, cv = 4, n_jobs = 2)$fit(flowers, species)
  expect_identical(two$cv_results_, one$cv_results_)
  expect_identical(cross_val_score(Ridge$new(), cars, mpg, n_jobs = 2),
                   cross_val_score(Ridge$new(), cars, mpg))
  expect_error(cross_val_score(Ridge$new(), cars, mpg, n_jobs = 0), "n_jobs")
  expect_identical(GridSearchCV$new(model, grid, n_jobs = 2)$clone()$name,
                   "GridSearchCV")
})
