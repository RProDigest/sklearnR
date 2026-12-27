test_that("new estimators clone, reset and work in pipelines", {
  m <- SVC$new(C = 2)
  expect_identical(m$clone()$params$C, 2)
  expect_error(m$set_params(gamma2 = 1), "no parameter")
  p <- Pipeline$new(list(scale = StandardScaler$new(),
                         model = KNeighborsClassifier$new()))
  p$fit(flowers, species)
  expect_gt(p$score(flowers, species), 0.9)
  g <- GridSearchCV$new(Ridge$new(), list(alpha = c(0.1, 1, 10)), cv = 4)
  g$fit(cars, mpg)
  expect_true(g$best_params_$alpha %in% c(0.1, 1, 10))
  s <- cross_val_score(GaussianNB$new(), flowers, species)
  expect_length(s, 5)
  km <- KMeans$new(2, random_state = 1)
  expect_error(km$predict(flowers), "Call fit first")
  expect_length(km$fit_predict(flowers), 150)
})

test_that("every new classifier predicts a single row", {
  row <- flowers[1, , drop = FALSE]
  models <- list(RidgeClassifier$new(), LinearDiscriminantAnalysis$new(),
                 QuadraticDiscriminantAnalysis$new(), GaussianNB$new(),
                 MultinomialNB$new(), ComplementNB$new(), BernoulliNB$new(),
                 KNeighborsClassifier$new(), NearestCentroid$new(),
                 DecisionTreeClassifier$new(), ExtraTreesClassifier$new(10),
                 GradientBoostingClassifier$new(n_estimators = 5),
                 AdaBoostClassifier$new(n_estimators = 5),
                 OneVsRestClassifier$new(GaussianNB$new()),
                 Perceptron$new(random_state = 0), LinearSVC$new())
  if (requireNamespace("e1071", quietly = TRUE)) {
    models <- c(models, list(SVC$new(), NuSVC$new()))
  }
  for (m in models) {
    m$fit(flowers, species)
    expect_identical(as.character(m$predict(row)), "setosa", info = m$name)
    if (is.function(m$predict_proba) && !m$name %in% c("SVC", "NuSVC")) {
      expect_identical(dim(m$predict_proba(row)), c(1L, 3L), info = m$name)
    }
  }
})
