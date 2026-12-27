test_that("decision trees match scikit-learn", {
  m <- DecisionTreeClassifier$new(max_depth = 3, random_state = 0)$
    fit(flowers, species)
  expect_ref(m$predict_proba(flowers), "tree_proba")
  expect_ref(m$feature_importances_, "tree_importance", 1e-12)
  expect_equal(m$get_depth(), 3L)
  r <- DecisionTreeRegressor$new(max_depth = 3, random_state = 0)$
    fit(wt_hp, mpg)
  expect_ref(r$predict(wt_hp), "tree_regress", 1e-10)
  expect_ref(r$feature_importances_, "tree_regress_importance", 1e-10)
  full <- DecisionTreeClassifier$new()$fit(flowers, species)
  expect_gt(full$score(flowers, species), 0.99)
})

test_that("gradient boosting matches scikit-learn", {
  expect_ref(GradientBoostingRegressor$new(n_estimators = 30, random_state = 0)$
               fit(wt_hp, mpg)$predict(wt_hp), "gbr_predict", 1e-10)
  expect_ref(GradientBoostingClassifier$new(n_estimators = 10,
                                            random_state = 0)$
               fit(flowers, species)$predict_proba(flowers), "gbc_proba", 1e-5)
  two <- versicolor_virginica
  expect_ref(GradientBoostingClassifier$new(n_estimators = 10,
                                            random_state = 0)$
               fit(flowers[two, ], species[two])$predict_proba(flowers[two, ]),
             "gbc_binary_proba", 1e-10)
})

test_that("AdaBoost matches scikit-learn", {
  m <- AdaBoostClassifier$new(n_estimators = 10, random_state = 0)$
    fit(flowers, species)
  expect_ref(m$predict_proba(flowers), "ada_proba", 1e-10)
  expect_ref(m$estimator_weights_, "ada_weights", 1e-10)
})

test_that("randomised ensembles are reproducible and accurate", {
  for (new in list(ExtraTreesClassifier$new, BaggingClassifier$new)) {
    a <- new(random_state = 4)$fit(flowers, species)
    b <- new(random_state = 4)$fit(flowers, species)
    expect_identical(a$predict_proba(flowers), b$predict_proba(flowers))
    expect_gt(a$score(flowers, species), 0.95)
  }
  set.seed(1)
  rows <- sample(32, 24)
  for (new in list(ExtraTreesRegressor$new, BaggingRegressor$new)) {
    m <- new(random_state = 2)$fit(wt_hp[rows, ], mpg[rows])
    expect_gt(m$score(wt_hp[-rows, ], mpg[-rows]), 0.5)
  }
  bag <- BaggingClassifier$new(KNeighborsClassifier$new(), n_estimators = 5,
                               random_state = 1)$fit(flowers, species)
  expect_length(bag$estimators_, 5)
})
