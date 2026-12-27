members <- function() {
  list(nb = GaussianNB$new(), lda = LinearDiscriminantAnalysis$new())
}

test_that("voting and stacking match scikit-learn", {
  soft <- VotingClassifier$new(members(), voting = "soft", weights = c(1, 2))
  expect_ref(soft$fit(flowers, species)$predict_proba(query), "voting_soft",
             1e-10)
  hard <- VotingClassifier$new(c(members(), list(
    tree = DecisionTreeClassifier$new(max_depth = 1))))$fit(flowers, species)
  expect_ref(match(hard$predict(flowers), levels(species)) - 1, "voting_hard")
  expect_error(hard$predict_proba(flowers), "soft")
  regressors <- list(ridge = Ridge$new(), knn = KNeighborsRegressor$new())
  expect_ref(VotingRegressor$new(regressors)$fit(scaled_cars, mpg)$
               predict(scaled_cars), "voting_regress", 1e-10)
  stack <- StackingClassifier$new(members(), final_estimator = GaussianNB$new())
  expect_ref(stack$fit(flowers, species)$predict_proba(query),
             "stacking_proba", 1e-10)
  expect_ref(StackingRegressor$new(regressors)$fit(scaled_cars, mpg)$
               predict(scaled_cars), "stacking_regress", 1e-10)
})

test_that("multiclass and multi-output wrappers match scikit-learn", {
  expect_ref(OneVsRestClassifier$new(GaussianNB$new())$fit(flowers, species)$
               predict_proba(query), "ovr_proba", 1e-10)
  expect_ref(OneVsOneClassifier$new(LinearDiscriminantAnalysis$new())$
               fit(flowers, species)$decision_function(query), "ovo_decision",
             1e-10)
  multi <- MultiOutputRegressor$new(Ridge$new())$
    fit(wt_hp, cars[, c("qsec", "cyl")])
  expect_ref(multi$predict(wt_hp), "multioutput", 1e-10)
  labels <- data.frame(am = factor(mtcars$am), vs = factor(mtcars$vs))
  clf <- MultiOutputClassifier$new(GaussianNB$new())$fit(wt_hp, labels)
  expect_named(clf$predict(wt_hp), c("am", "vs"))
  expect_length(clf$predict_proba(wt_hp), 2)
})

test_that("semi-supervised models match scikit-learn", {
  partial <- ifelse((0:149) %% 10 == 0, (0:149) %/% 50, -1)
  lp <- LabelPropagation$new()$fit(flowers, partial)
  expect_ref(lp$label_distributions_, "propagation_dist", 1e-10)
  expect_ref(lp$predict_proba(query), "propagation_proba", 1e-10)
  ls <- LabelSpreading$new()$fit(flowers, partial)
  expect_ref(ls$label_distributions_, "spreading_dist", 1e-10)
  expect_ref(ls$predict_proba(query), "spreading_proba", 1e-10)
  y <- as.character(species)
  y[(0:149) %% 10 != 0] <- NA
  st <- SelfTrainingClassifier$new(GaussianNB$new())$fit(flowers, y)
  expect_gt(mean(st$transduction_ == species, na.rm = TRUE), 0.85)
  expect_equal(st$labeled_iter_[1], 0L)
})

test_that("probability calibration matches scikit-learn", {
  two <- versicolor_virginica
  sepals <- flowers[two, 1:2]
  for (method in c("sigmoid", "isotonic")) {
    m <- CalibratedClassifierCV$new(GaussianNB$new(), cv = 3, method = method)
    expect_ref(m$fit(sepals, species[two])$predict_proba(sepals),
               paste0("calibrated_", method), 1e-6)
  }
})

test_that("neural networks learn and are reproducible", {
  x <- StandardScaler$new()$fit_transform(flowers)
  for (solver in c("lbfgs", "adam")) {
    m <- suppressWarnings(MLPClassifier$new(hidden_layer_sizes = 10,
                                            solver = solver, max_iter = 300,
                                            random_state = 1)$fit(x, species))
    expect_gt(m$score(x, species), 0.9)
    again <- suppressWarnings(MLPClassifier$new(hidden_layer_sizes = 10,
                                                solver = solver,
                                                max_iter = 300,
                                                random_state = 1)$
                                fit(x, species))
    expect_identical(m$coefs_, again$coefs_)
  }
  r <- MLPRegressor$new(hidden_layer_sizes = c(8, 4), solver = "lbfgs",
                        max_iter = 500, random_state = 3)
  suppressWarnings(r$fit(scaled_cars, mpg))   # scikit-learn warns here too
  expect_gt(r$score(scaled_cars, mpg), 0.9)
  expect_length(r$coefs_, 3)
})
