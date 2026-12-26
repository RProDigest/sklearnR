expect_search <- function(search, name, X) {
  key <- paste0("grid_", name)
  r <- search$cv_results_
  splits <- as.matrix(r[grep("^split.*test_score$", names(r))])
  expect_ref(splits, paste0(key, "_splits"))
  summary <- r[c("mean_test_score", "std_test_score", "rank_test_score")]
  expect_ref(as.matrix(summary), paste0(key, "_summary"))
  expect_ref(c(search$best_index_, search$best_score_), paste0(key, "_best"))
  pred <- if (search$classifier) search$predict_proba(X) else search$predict(X)
  expect_ref(pred, paste0(key, "_predict"), 1e-6)
}
grid <- list(pca__n_components = 1:3,
             logisticregression__C = c(0.01, 0.1, 1, 10, 100))
iris_model <- function() {
  Pipeline$new(list(StandardScaler$new(), PCA$new(), LogisticRegression$new()))
}

test_that("GridSearchCV matches scikit-learn, ties included", {
  model <- iris_model()
  search <- GridSearchCV$new(model, grid)$fit(flowers, species)
  expect_search(search, "iris", flowers)
  expect_null(model$steps_)
  expect_identical(search$score(flowers, species),
                   accuracy_score(species, search$predict(flowers)))

  cv <- StratifiedKFold$new(10, shuffle = TRUE, random_state = 42)
  search <- GridSearchCV$new(model, grid, scoring = "f1_macro", cv = cv)
  expect_search(search$fit(flowers, species), "iris_ten", flowers)
})

test_that("imputation settings can be tuned inside a pipeline", {
  air <- airquality[c("Ozone", "Solar.R", "Wind")]
  model <- Pipeline$new(list(SimpleImputer$new(), StandardScaler$new(),
                             LinearRegression$new()))
  search <- GridSearchCV$new(
    model,
    list(simpleimputer__strategy = c("mean", "median", "most_frequent"),
         linearregression__fit_intercept = c(FALSE, TRUE)),
    scoring = "neg_mean_squared_error", return_train_score = TRUE,
    cv = KFold$new(5, shuffle = TRUE, random_state = 42)
  )$fit(air, airquality$Temp)
  expect_search(search, "air", air)
  expect_ref(search$cv_results_$mean_train_score, "grid_air_train")
})

test_that("one-hot encoding copes with categories missing from a fold", {
  X <- mtcars[c("cyl", "gear", "carb")]
  model <- Pipeline$new(list(OneHotEncoder$new(handle_unknown = "ignore"),
                             LogisticRegression$new()))
  search <- GridSearchCV$new(model, list(logisticregression__C = c(0.1, 1, 10)),
                             cv = 4)$fit(X, mtcars$am)
  expect_search(search, "onehot", X)
})

test_that("candidates follow scikit-learn's order", {
  found <- expand_grid(list(b = 1:2, a = list(3, NULL)))
  expect_identical(found, list(list(a = 3, b = 1L), list(a = 3, b = 2L),
                               list(a = NULL, b = 1L), list(a = NULL, b = 2L)))
  expect_length(expand_grid(list(list(a = 1:2), list(b = 1:3))), 5)
  for (bad in list(list(), list(1:3), c(a = 1), list(a = NULL))) {
    expect_error(expand_grid(bad), "param_grid")
  }
})

test_that("whole steps, separate grids and NULL can be searched", {
  model <- Pipeline$new(list(scale = StandardScaler$new(), pca = PCA$new(),
                             model = LogisticRegression$new()))
  search <- GridSearchCV$new(model, list(
    list(model = list(RandomForestClassifier$new(20, 1)), pca__n_components = 2),
    list(model__C = c(1, 10), pca__n_components = list(NULL, 0.95))
  ), cv = 3)$fit(flowers, species)
  r <- search$cv_results_
  expect_identical(nrow(r), 5L)
  expect_match(r$param_model[1], "RandomForestClassifier")
  expect_identical(is.na(r$param_model), c(FALSE, rep(TRUE, 4)))
  expect_identical(r$param_pca__n_components[2:3], c("NULL", "0.95"))
  expect_output(print(search), "5 candidates")
})

test_that("failed fits are scored rather than fatal", {
  model <- iris_model()
  bad <- list(pca__n_components = c(2, 9))
  expect_warning(s <- GridSearchCV$new(model, bad, cv = 3)$fit(flowers, species),
                 "3 of 6 fits failed")
  expect_identical(s$best_params_, list(pca__n_components = 2))
  expect_identical(s$cv_results_$rank_test_score, 1:2)
  expect_error(GridSearchCV$new(model, bad, error_score = "raise")$fit(
    flowers, species), "n_components")
  expect_error(GridSearchCV$new(model, list(pca__n_components = 9))$fit(
    flowers, species), "Every fit failed")
  expect_error(GridSearchCV$new(model, list(pca__k = 1))$fit(flowers, species),
               "no parameter 'k'")
})

test_that("a grid search can be cross-validated and cloned", {
  search <- GridSearchCV$new(LogisticRegression$new(), list(C = c(0.1, 1)),
                             cv = 3)
  scores <- cross_val_score(search, flowers, species, cv = 3)
  expect_length(scores, 3)
  expect_null(search$cv_results_)
  expect_error(search$predict(flowers), "Call fit first")
  flat <- GridSearchCV$new(LogisticRegression$new(), list(C = 1), refit = FALSE)
  expect_error(flat$fit(flowers, species)$predict(flowers), "refit")
})

test_that("scoring accepts names and functions", {
  linear <- LinearRegression$new()
  mse <- cross_val_score(linear, cars, mpg, scoring = "neg_mean_squared_error")
  rmse <- cross_val_score(linear, cars, mpg,
                          scoring = "neg_root_mean_squared_error")
  expect_equal(mse, -rmse^2)
  own <- function(model, X, y) -mean((y - model$predict(X))^2)
  expect_equal(cross_val_score(linear, cars, mpg, scoring = own), mse)
  expect_equal(cross_val_score(linear, cars, mpg, scoring = "r2"),
               cross_val_score(linear, cars, mpg))
  expect_error(cross_val_score(linear, cars, mpg, scoring = "mse"), "scoring")
})
