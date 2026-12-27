test_that("discriminant analysis matches scikit-learn", {
  expect_ref(LinearDiscriminantAnalysis$new()$fit(flowers, species)$
               predict_proba(flowers), "lda_proba", 1e-10)
  binary <- LinearDiscriminantAnalysis$new()$fit(flowers[versicolor_virginica, ],
                                                 species[versicolor_virginica])
  expect_ref(binary$coef_, "lda_binary_coef", 1e-10)
  expect_ref(binary$intercept_, "lda_binary_intercept", 1e-10)
  expect_ref(QuadraticDiscriminantAnalysis$new()$fit(flowers, species)$
               predict_proba(flowers), "qda_proba", 1e-10)
  expect_ref(QuadraticDiscriminantAnalysis$new(reg_param = 0.1)$
               fit(flowers, species)$predict_proba(flowers), "qda_reg_proba",
             1e-10)
})

test_that("naive Bayes models match scikit-learn", {
  models <- list(gnb = GaussianNB$new(), mnb = MultinomialNB$new(alpha = 0.5),
                 cnb = ComplementNB$new(), bnb = BernoulliNB$new(binarize = 3))
  for (name in names(models)) {
    p <- models[[name]]$fit(flowers, species)$predict_proba(flowers)
    expect_ref(p, paste0(name, "_proba"), 1e-10)
  }
  codes <- cbind(cars[, "vs"], cars[, "gear"] - 3, cars[, "carb"] - 1)
  cat <- CategoricalNB$new()$fit(codes, cars[, "cyl"])
  expect_ref(cat$predict_proba(codes), "catnb_proba", 1e-10)
  expect_equal(cat$classes_, c(4, 6, 8))
  lp <- GaussianNB$new()$fit(flowers, species)$predict_log_proba(flowers[1:3, ])
  expect_equal(unname(rowSums(exp(lp))), rep(1, 3))
  expect_error(MultinomialNB$new()$fit(-flowers, species), "non-negative")
})
