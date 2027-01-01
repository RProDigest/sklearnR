# A pipeline or search offers the methods its final model has, and no others
offers <- function(object, method) is.function(object[[method]])

scaled <- function(model) {
  Pipeline$new(list(scale = StandardScaler$new(), model = model))
}

test_that("a pipeline offers the methods of its final step", {
  for (model in list(LinearSVC$new(), Perceptron$new(), RidgeClassifier$new(),
                     RidgeClassifierCV$new(), NearestCentroid$new(),
                     LinearDiscriminantAnalysis$new(), GaussianNB$new(),
                     GaussianMixture$new(), IsolationForest$new(),
                     Ridge$new())) {
    pipe <- scaled(model)
    for (method in c("predict_proba", "decision_function", "score")) {
      expect_identical(offers(pipe, method), offers(model, method),
                       info = paste(model$name, method))
    }
  }
})

test_that("decision_function() scores the transformed rows", {
  X <- StandardScaler$new()$fit(flowers)$transform(flowers)
  two <- species != "setosa"
  for (model in list(LinearDiscriminantAnalysis$new(), RidgeClassifier$new())) {
    pipe <- scaled(model)$fit(flowers, species)
    alone <- model$clone()$fit(X, species)
    expect_equal(pipe$decision_function(flowers), alone$decision_function(X))
    expect_identical(predict(pipe, flowers, type = "decision"),
                     pipe$decision_function(flowers))
  }
  pipe <- scaled(RidgeClassifier$new())
  expect_error(pipe$decision_function(flowers), "Call fit first")
  pipe$fit(flowers[two, ], droplevels(species[two]))
  expect_length(pipe$decision_function(flowers[two, ]), 100)
})

test_that("predict() names the missing method", {
  pipe <- scaled(RidgeClassifier$new())$fit(flowers, species)
  expect_error(predict(pipe, flowers, type = "prob"), "no \\$predict_proba")
  search <- GridSearchCV$new(pipe, list(model__alpha = c(0.1, 1)), cv = 3)
  search$fit(flowers, species)
  expect_error(predict(search, flowers, type = "prob"), "no \\$predict_proba")
})

test_that("a changed final step takes effect at the next fit", {
  pipe <- scaled(LinearDiscriminantAnalysis$new())$fit(flowers, species)
  proba <- pipe$predict_proba(flowers)
  pipe$set_params(model = RidgeClassifier$new())
  expect_identical(pipe$predict_proba(flowers), proba)   # still the old fit
  pipe$fit(flowers, species)
  expect_false(offers(pipe, "predict_proba"))
  expect_false(offers(pipe$clone(), "predict_proba"))
  expect_true(offers(pipe, "decision_function"))
})

test_that("a grid search offers the methods of its best model", {
  search <- GridSearchCV$new(scaled(LinearDiscriminantAnalysis$new()),
                             list(model = list(RidgeClassifier$new())), cv = 3)
  expect_true(offers(search, "predict_proba"))
  expect_error(search$decision_function(flowers), "Call fit first")
  search$fit(flowers, species)
  expect_false(offers(search, "predict_proba"))
  expect_equal(search$decision_function(flowers),
               search$best_estimator_$decision_function(flowers))
  pipe <- scaled(search)$fit(flowers, species)
  expect_false(offers(pipe, "predict_proba"))
  expect_identical(dim(pipe$decision_function(flowers)), c(150L, 3L))
})

test_that("wrappers use the scores of a pipeline without probabilities", {
  svc <- scaled(RidgeClassifier$new())
  calibrated <- CalibratedClassifierCV$new(svc, cv = 3)$fit(flowers, species)
  expect_equal(unname(rowSums(calibrated$predict_proba(flowers))), rep(1, 150))
  stack <- StackingClassifier$new(list(ridge = svc, nb = GaussianNB$new()))
  expect_gt(stack$fit(flowers, species)$score(flowers, species), 0.9)
})
