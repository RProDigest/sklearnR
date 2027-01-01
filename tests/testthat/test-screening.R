sref <- function(object, name, tolerance = 1e-10) {
  expect_ref(object, paste0("screening_", name), tolerance)
}

# all_estimators ---------------------------------------------------------------

test_that("all_estimators() lists every exported estimator", {
  exported <- getNamespaceExports("sklearnR")
  is_class <- vapply(exported, function(n) {
    g <- getExportedValue("sklearnR", n)
    is.list(g) && is.function(g$new)
  }, NA)
  splitters <- c("KFold", "StratifiedKFold", "GroupKFold", "TimeSeriesSplit")
  every <- all_estimators()
  expect_setequal(names(every), setdiff(exported[is_class], splitters))
  expect_identical(names(every), sort(names(every), method = "radix"))
  expect_identical(every$Ridge, Ridge)
})

test_that("type_filter agrees with the estimators themselves", {
  built <- function(type) {
    Filter(Negate(is.null), lapply(all_estimators(type), function(m) {
      tryCatch(m$new(), error = function(e) NULL)
    }))
  }
  kind <- function(models) vapply(models, function(m) m$classifier, NA)
  classifiers <- built("classifier")
  expect_gt(length(classifiers), 30)
  expect_true(all(kind(classifiers)))
  regressors <- built("regressor")
  expect_gt(length(regressors), 40)
  expect_false(any(kind(regressors)))
  for (m in built("transformer")) {
    expect_true(is.function(m$fit_transform), info = m$name)
  }
  both <- names(all_estimators(c("cluster", "classifier")))
  expect_setequal(both, c(names(all_estimators("cluster")),
                          names(all_estimators("classifier"))))
  transformers <- names(all_estimators("transformer"))
  expect_true(all(c("KMeans", "StackingClassifier", "VotingRegressor",
                    "LinearDiscriminantAnalysis") %in% transformers))
  expect_error(all_estimators("model"), "type_filter")
})

# Dummy models -----------------------------------------------------------------

abc <- strsplit("abbcbbacb", "")[[1]]
weights <- c(1, 2, 1, 5, 1, 1, 3, 4, 1)
blank <- matrix(0, 9, 1)

test_that("DummyClassifier matches scikit-learn", {
  for (s in c("prior", "most_frequent", "uniform", "constant")) {
    m <- DummyClassifier$new(s, constant = "c")$fit(blank, abc)
    sref(m$predict_proba(blank[1:2, , drop = FALSE]), paste0("dummy_proba_", s))
    if (s != "uniform") {
      sref(match(m$predict(blank[1:2, , drop = FALSE]), letters) - 1,
           paste0("dummy_predict_", s))
    }
  }
  m <- DummyClassifier$new()$fit(blank, abc, sample_weight = weights)
  sref(m$class_prior_, "dummy_prior")
  sref(m$score(blank, abc, sample_weight = weights), "dummy_score")
})

test_that("random dummy strategies follow their probabilities and seed", {
  X <- matrix(0, 4000, 1)
  y <- rep(c("a", "b"), c(1000, 3000))
  m <- DummyClassifier$new("stratified", random_state = 1)$fit(X, y)
  expect_equal(mean(m$predict(X) == "b"), 0.75, tolerance = 0.04)
  expect_identical(m$predict(X), m$predict(X))
  expect_identical(m$classes_[max.col(m$predict_proba(X))], m$predict(X))
  m <- DummyClassifier$new("uniform", random_state = 1)$fit(X, y)
  expect_equal(mean(m$predict(X) == "b"), 0.5, tolerance = 0.04)
  set.seed(5)
  a <- DummyClassifier$new("uniform")$fit(X, y)$predict(X)
  set.seed(5)
  expect_identical(DummyClassifier$new("uniform")$fit(X, y)$predict(X), a)
})

test_that("DummyRegressor matches scikit-learn", {
  models <- list(DummyRegressor$new(), DummyRegressor$new("median"),
                 DummyRegressor$new("quantile", quantile = 0.3),
                 DummyRegressor$new("constant", constant = 7))
  sref(vapply(models, function(m) unname(m$fit(cars, mpg)$constant_), 0),
       "dummy_regressor")
  m <- DummyRegressor$new()$fit(blank, weights, sample_weight = weights)
  sref(m$constant_, "dummy_regressor_weighted")
  expect_identical(m$predict(blank), rep(m$constant_, 9))
  expect_equal(models[[1]]$score(cars, mpg), 0)
  expect_identical(m$predict_std(blank), rep(0, 9))
  shuffled <- c(5, 3, 8, 1, 9, 2, 7, 4, 6)
  some <- weights * ((0:8) %% 3 > 0)
  q <- c(0, 0.25, 0.5, 0.9, 1)
  sref(unlist(lapply(list(weights, some), function(w) vapply(q, function(q) {
    DummyRegressor$new("quantile", quantile = q)$fit(blank, shuffled,
                                                     w)$constant_
  }, 0))), "dummy_weighted_quantiles")
  sref(DummyRegressor$new("median")$fit(blank, shuffled, weights)$constant_,
       "dummy_weighted_median")
})

test_that("dummies with several outputs match scikit-learn", {
  two <- cbind(mpg = mpg, disp = cars[, "disp"])
  m <- DummyRegressor$new("quantile", quantile = 0.3)$fit(cars, two)
  sref(matrix(m$constant_, 1), "dummy_multi_regressor")
  sref(m$score(cars, two), "dummy_multi_regressor_score")
  expect_identical(dim(m$predict(cars)), c(32L, 2L))
  expect_identical(dim(m$predict_std(cars)), c(32L, 2L))
  flags <- cars[, c("vs", "am")]
  m <- DummyClassifier$new()$fit(cars, flags, sample_weight = cars[, "carb"])
  sref(do.call(rbind, m$class_prior_), "dummy_multi_prior")
  sref(as.matrix(m$predict(cars[1:2, ])), "dummy_multi_predict")
  sref(c(m$score(cars, flags), m$score(NULL, flags, sample_weight = mpg)),
       "dummy_multi_score")
  expect_named(m$predict_proba(cars), c("vs", "am"))
  expect_identical(m$n_outputs_, 2L)
  mixed <- data.frame(a = species, b = rep(c("x", "y"), 75))
  m <- DummyClassifier$new("constant", constant = c("virginica", "y"))
  p <- m$fit(flowers, mixed)$predict(flowers)
  expect_identical(unique(p), data.frame(a = "virginica", b = "y"))
  expect_error(m$score(flowers, mixed), "0 and 1")
  expect_error(DummyClassifier$new("constant", constant = "y")$fit(
    flowers, mixed), "one constant per output")
  expect_error(DummyRegressor$new("constant", constant = 1)$fit(cars, two),
               "one constant per output")
})

test_that("DummyClassifier takes a single class and any X", {
  m <- DummyClassifier$new()$fit(blank, rep(1, 9))
  expect_identical(m$predict(matrix(0, 2, 5)), c(1, 1))
  expect_equal(m$score(NULL, c(1, 1, 2)), 2 / 3)
  expect_equal(unname(m$predict_proba(blank)), matrix(1, 9, 1))
  expect_equal(unname(m$predict_log_proba(blank)), matrix(0, 9, 1))
  expect_error(DummyClassifier$new()$predict(blank), "Call fit first")
  expect_error(DummyRegressor$new()$predict(blank), "Call fit first")
  expect_equal(DummyRegressor$new()$fit(cars, mpg)$score(NULL, mpg), 0)
})

test_that("dummies take any features and reject bad settings", {
  X <- data.frame(a = c(NA, "x", "y"), b = 1:3)
  m <- DummyClassifier$new()$fit(X, c("n", "y", "y"))
  expect_identical(m$predict(X), rep("y", 3))
  fit <- function(...) DummyClassifier$new(...)$fit(blank, abc)
  expect_error(fit("best"), "strategy must be one of")
  expect_error(fit("constant"), "needs one constant")
  expect_error(fit("constant", constant = "z"), "training classes: a, b, c")
  fit <- function(...) DummyRegressor$new(...)$fit(cars, mpg)
  expect_error(fit("mode"), "strategy must be one of")
  expect_error(fit("constant"), "needs one constant")
  expect_error(fit("quantile", quantile = 2), "from 0 to 1")
  expect_error(DummyClassifier$new()$fit(blank, abc[-1]), "target per row")
  expect_error(DummyClassifier$new()$fit(blank, abc, -weights), "sample_weight")
})

# Splitters --------------------------------------------------------------------

test_that("GroupKFold folds are identical to scikit-learn's", {
  groups <- strsplit("eadbbcaffdebcaaagheecb", "")[[1]]
  fold_of <- function(cv, groups) {
    folds <- cv$split(matrix(0, length(groups), 1), groups = groups)
    out <- integer(length(groups))
    for (i in seq_along(folds)) {
      out[folds[[i]]$test] <- i
      expect_length(intersect(groups[folds[[i]]$train],
                              groups[folds[[i]]$test]), 0)
      expect_setequal(unlist(folds[[i]]), seq_along(groups))
    }
    out
  }
  sref(fold_of(GroupKFold$new(3), groups), "groupkfold_plain")
  sref(fold_of(GroupKFold$new(3), factor(groups)), "groupkfold_plain")
  sref(fold_of(GroupKFold$new(5), groups), "groupkfold_five")
  for (seed in c(0, 42)) {
    sref(fold_of(GroupKFold$new(3, TRUE, seed), groups),
         paste0("groupkfold_shuffled_", seed))
  }
  numbers <- c(10, 9, 2, 10, 2, 2, 9, 100, 100, 3, 3, 3)
  sref(fold_of(GroupKFold$new(3, TRUE, 7), numbers), "groupkfold_numbers")
  X <- matrix(1:4)
  expect_error(GroupKFold$new(2)$split(X), "needs groups")
  expect_error(GroupKFold$new(2)$split(X, groups = 1:3), "one complete group")
  expect_error(GroupKFold$new(3)$split(X, groups = c(1, 1, 2, 2)),
               "number of groups")
})

test_that("TimeSeriesSplit splits are identical to scikit-learn's", {
  ends <- function(n, ...) {
    folds <- TimeSeriesSplit$new(...)$split(matrix(0, n, 1))
    do.call(rbind, lapply(folds, function(f) {
      expect_identical(f$train, seq(f$train[1], length.out = length(f$train)))
      c(range(f$train), length(f$train), range(f$test), length(f$test))
    }))
  }
  sref(ends(23, 4), "timeseries_default")
  sref(ends(30, 3, gap = 2), "timeseries_gap")
  sref(ends(30, 3, max_train_size = 8, test_size = 5, gap = 1),
       "timeseries_window")
  sref(ends(30, 3, max_train_size = 100), "timeseries_long")
  expect_error(TimeSeriesSplit$new(1), "n_splits")
  expect_error(TimeSeriesSplit$new(3, gap = -1), "gap")
  expect_error(TimeSeriesSplit$new(3, test_size = 0), "test_size")
  expect_error(TimeSeriesSplit$new(3, max_train_size = 0), "max_train_size")
  expect_error(ends(5, 5), "at least 6 rows")
  expect_error(ends(12, 3, test_size = 4), "Too many splits")
})

# Metrics ----------------------------------------------------------------------

test_that("balanced_accuracy_score() matches scikit-learn", {
  truth <- c(9, 10, 10, 9, 11, 2, 2, 10)
  guess <- c(9, 10, 9, 9, 10, 2, 11, 10)
  sref(c(balanced_accuracy_score(truth, guess),
         balanced_accuracy_score(truth, guess, adjusted = TRUE)), "balanced")
  expect_warning(a <- balanced_accuracy_score(c(1, 1, 2, 2), c(1, 3, 2, 2)),
                 "not in y_true")
  b <- suppressWarnings(
    balanced_accuracy_score(c(1, 1, 2, 2), c(1, 3, 2, 2), adjusted = TRUE))
  sref(c(a, b), "balanced_unseen")
  w <- c(1, 2, 0.5, 1, 3, 1, 2, 1)
  sref(c(balanced_accuracy_score(truth, guess, sample_weight = w),
         balanced_accuracy_score(truth, guess, w, adjusted = TRUE)),
       "balanced_weighted")
})

test_that("roc_auc_score() matches scikit-learn", {
  sref(roc_auc_score(cars[, "am"], -round(cars[, "hp"], -1)), "auc_binary")
  parts <- list(0.01, 0.1, 0.37, 0.9, 1, NULL)
  carb <- cars[, "carb"]
  sref(unlist(lapply(list(NULL, carb, carb * (mpg > 15)), function(w) {
    vapply(parts, function(f) {
      roc_auc_score(cars[, "am"], -round(cars[, "hp"], -1), sample_weight = w,
                    max_fpr = f)
    }, 0)
  })), "auc_partial")
  nb <- GaussianNB$new()$fit(flowers[, 1:2], species)
  rows <- c(1:80, 101:115)
  p <- nb$predict_proba(flowers[rows, 1:2])
  truth <- species[rows]
  for (how in c("ovr", "ovo")) for (average in c("macro", "weighted")) {
    sref(roc_auc_score(truth, p, average, multi_class = how),
         paste("auc", how, average, sep = "_"))
  }
  sref(roc_auc_score(truth, p, "micro", multi_class = "ovr"), "auc_ovr_micro")
  w <- 1 + (seq_along(rows) - 1) %% 4
  sref(vapply(c("macro", "weighted", "micro"), function(a) {
    roc_auc_score(truth, p, a, sample_weight = w, multi_class = "ovr")
  }, 0), "auc_ovr_sample_weight")
  expect_warning(a <- roc_auc_score(truth[1:80], p[1:80, ], "weighted",
                                    multi_class = "ovr",
                                    labels = levels(species)), "Only one class")
  sref(a, "auc_ovr_missing")
  each <- roc_auc_score(truth, p, average = NULL, multi_class = "ovr")
  sref(each, "auc_each")
  expect_named(each, levels(species))
  sref(roc_auc_score(truth[1:80], p[1:80, ], multi_class = "ovo",
                     labels = levels(species)), "auc_labels")
})

test_that("roc_auc_score() takes several labels per row", {
  flags <- cbind(vs = cars[, "vs"], am = cars[, "am"], high = mpg > 20)
  flags[(0:31) %% 5 == 0, 3] <- 1
  scores <- round(cbind(cars[, "qsec"], -cars[, "hp"], -cars[, "wt"]))
  use <- !rowSums(flags) %in% c(0, 3)
  flags <- flags[use, ]
  scores <- scores[use, ]
  for (name in c("plain", "weighted")) {
    w <- if (name == "weighted") cars[use, "carb"]
    got <- unlist(lapply(c("macro", "weighted", "micro", "samples"),
                         function(a) c(
                           roc_auc_score(flags, scores, a, w),
                           roc_auc_score(flags, scores, a, w, max_fpr = 0.3))))
    sref(got, paste0("auc_labels_", name))
  }
  each <- roc_auc_score(flags, scores, average = NULL)
  sref(each, "auc_labels_each")
  expect_named(each, c("vs", "am", "high"))
  expect_error(roc_auc_score(flags * 2, scores), "0 and 1")
  expect_error(roc_auc_score(flags, scores[, 1:2]), "same shape")
})

test_that("roc_auc_score() explains what it needs", {
  p <- GaussianNB$new()$fit(flowers, species)$predict_proba(flowers)
  expect_error(roc_auc_score(species, p), "\"ovr\" or \"ovo\"")
  expect_error(roc_auc_score(species, 2 * p, multi_class = "ovr"), "sum")
  expect_error(roc_auc_score(species, cbind(p, 0), multi_class = "ovr"),
               "one column per class")
  expect_error(roc_auc_score(species, p, NULL, multi_class = "ovo"),
               "needs multi_class")
  expect_error(roc_auc_score(species, p, "micro", multi_class = "ovo"),
               "not available")
  expect_error(roc_auc_score(species, p, "samples", multi_class = "ovr"),
               "not available")
  expect_error(roc_auc_score(species, p, "mean"), "average must be")
  expect_error(roc_auc_score(species, p, max_fpr = 0.5, multi_class = "ovr"),
               "max_fpr is not available")
  expect_error(roc_auc_score(c(0, 1), c(0, 1), max_fpr = 0), "max_fpr must be")
  expect_error(roc_auc_score(species, p, sample_weight = rep(1, 150),
                             multi_class = "ovo"), "sample_weight")
  expect_error(roc_auc_score(species, p, multi_class = "ovr",
                             labels = rev(levels(species))), "in order")
  expect_error(roc_auc_score(c(0, 1), matrix(0.5, 2, 2)), "second class only")
  expect_error(roc_auc_score(c(0, 1), 1), "one score")
  expect_error(roc_auc_score(species, p, multi_class = "ovr",
                             labels = c("setosa", "virginica", "x")),
               "not in labels")
  expect_warning(a <- roc_auc_score(c(1, 1), c(0.2, 0.3)), "Only one class")
  expect_identical(a, NaN)
})

# cross_validate ---------------------------------------------------------------

metrics <- c("accuracy", "balanced_accuracy", "roc_auc_ovr",
             "roc_auc_ovr_weighted", "roc_auc_ovo", "roc_auc_ovo_weighted")

test_that("cross_validate() matches scikit-learn", {
  cv <- KFold$new(4, shuffle = TRUE, random_state = 1)
  r <- cross_validate(GaussianNB$new(), flowers[, 1:2], species, cv = cv,
                      scoring = metrics, return_train_score = TRUE)
  sref(as.matrix(r[paste0("test_", metrics)]), "cv_test")
  sref(as.matrix(r[paste0("train_", metrics)]), "cv_train")
  expect_true(all(r$fit_time >= 0 & r$score_time >= 0))
  two <- versicolor_virginica
  auc <- function(model, f) {
    f(model, flowers[two, 1:2], species[two], scoring = "roc_auc")
  }
  sref(auc(LinearDiscriminantAnalysis$new(), cross_validate)$test_score,
       "cv_auc_decision")
  sref(auc(GaussianNB$new(), cross_val_score), "cv_auc_proba")
})

test_that("groups reach the splitter", {
  sref(cross_validate(LinearRegression$new(), wt_hp, mpg, cars[, "carb"],
                      cv = GroupKFold$new(3))$test_score, "cv_groups")
  sref(cross_val_score(LinearRegression$new(), wt_hp, mpg,
                       groups = cars[, "carb"], cv = GroupKFold$new(3)),
       "cv_groups")
  search <- GridSearchCV$new(GaussianNB$new(),
                             list(var_smoothing = c(1e-9, 0.1, 1)),
                             cv = GroupKFold$new(3))
  search$fit(flowers, species, groups = rep(1:10, 15))
  sref(search$cv_results_$mean_test_score, "grid_groups")
  by_hand <- list(split = function(X, y) list(list(train = 1:20, test = 21:32)))
  expect_length(cross_val_score(Ridge$new(), cars, mpg, cv = by_hand), 1)
})

test_that("cross_validate() names metrics and returns models", {
  rmse <- function(m, X, y) sqrt(mean_squared_error(y, m$predict(X)))
  run <- function(...) cross_validate(Ridge$new(), cars, mpg, cv = 3, ...)
  expect_named(run(), c("fit_time", "score_time", "test_score"))
  expect_identical(run()$test_score,
                   cross_val_score(Ridge$new(), cars, mpg, cv = 3))
  r <- run(scoring = list("r2", rmse = rmse), return_estimator = TRUE)
  expect_named(r, c("fit_time", "score_time", "test_r2", "test_rmse",
                    "estimator"))
  expect_length(r$estimator[[2]]$predict(cars), 32)
  r <- run(return_indices = TRUE)
  expect_identical(r$test_indices[[1]], 1:11)
  expect_identical(r$train_indices[[1]], 12:32)
  expect_equal(run(scoring = list(r2 = "r2"))$test_r2, run()$test_score)
  expect_error(run(scoring = list(rmse)), "Name every function")
  expect_error(run(scoring = c("r2", "r2")), "unique")
  expect_error(run(scoring = list()), "scoring must be")
  expect_error(run(scoring = c("r2", "speed")), "one of")
  expect_error(run(error_score = "stop"), "error_score")
  skip_on_os("windows")
  expect_identical(run(n_jobs = 2)$test_score, run()$test_score)
})

test_that("cross_validate() reports failures and carries on", {
  y <- rep(c("a", "b"), 20)
  X <- cbind(x = c(rep(-1, 10), rep(1, 30)))       # negative in one test fold
  cv <- KFold$new(4)
  nb <- MultinomialNB$new()
  expect_error(cross_validate(nb, -abs(X), y, cv = cv), "Every fit failed")
  # the one fold that can be fitted has the negative rows in its test set
  expect_warning(expect_warning(r <- cross_validate(nb, X, y, cv = cv),
                                "3 of 4 fits failed"), "1 of 4 scores failed")
  expect_identical(r$test_score, rep(NA_real_, 4))
  expect_error(suppressWarnings(cross_validate(nb, X, y, cv = cv,
                                               error_score = "raise")),
               "non-negative")
  expect_warning(r <- cross_validate(
    RidgeClassifier$new(), flowers, species,
    scoring = c("accuracy", "roc_auc_ovr"), error_score = 0),
    "5 of 10 scores failed")
  expect_identical(r$test_roc_auc_ovr, rep(0, 5))
  expect_gt(mean(r$test_accuracy), 0.7)
})

# Predictors that are transformers too -----------------------------------------

# the sign of a singular vector depends on the linear algebra library
same_signs <- function(Z, name) {
  expected <- as.matrix(ref(paste0("screening_", name)))
  sweep(unname(Z), 2, sign(colSums(Z * expected)), "*")
}

test_that("LinearDiscriminantAnalysis projects as scikit-learn does", {
  lda <- LinearDiscriminantAnalysis$new()$fit(flowers, species)
  Z <- lda$transform(flowers)
  sref(same_signs(Z, "lda_transform"), "lda_transform")
  sref(same_signs(lda$scalings_, "lda_scalings"), "lda_scalings")
  sref(lda$explained_variance_ratio_, "lda_ratio")
  names <- paste0("lineardiscriminantanalysis", 0:1)
  expect_identical(colnames(Z), names)
  expect_identical(lda$get_feature_names_out(), names)
  one <- LinearDiscriminantAnalysis$new(priors = c(0.2, 0.3, 0.5),
                                        n_components = 1)
  sref(same_signs(one$fit_transform(flowers, species), "lda_one"), "lda_one")
  sref(one$explained_variance_ratio_, "lda_one_ratio")
  expect_identical(
    one$set_params(priors = NULL)$fit(flowers, species)$predict(flowers),
    lda$predict(flowers))
  two <- versicolor_virginica
  X <- cbind(flowers[two, ], twice = flowers[two, 1] * 2, flat = 1)
  Z <- LinearDiscriminantAnalysis$new()$fit_transform(X, species[two])
  sref(same_signs(Z, "lda_collinear"), "lda_collinear", 1e-7)
  pipe <- Pipeline$new(list(LinearDiscriminantAnalysis$new(),
                            KNeighborsClassifier$new()))
  sref(cross_val_score(pipe, flowers, species), "lda_pipeline")
  expect_error(LinearDiscriminantAnalysis$new(n_components = 3)$fit(
    flowers, species), "n_components")
  expect_error(LinearDiscriminantAnalysis$new()$transform(flowers),
               "Call fit first")
})

test_that("isotonic and voting transforms match scikit-learn", {
  iso <- IsotonicRegression$new(out_of_bounds = "clip")
  iso$fit(cars[, "wt"], -mpg)
  sref(iso$transform(seq(1, 6, length.out = 15)), "isotonic_transform")
  expect_identical(iso$fit_transform(cars[, "wt"], -mpg),
                   iso$predict(cars[, "wt"]))
  members <- list(nb = GaussianNB$new(),
                  lda = LinearDiscriminantAnalysis$new())
  hard <- VotingClassifier$new(members)
  Z <- hard$fit_transform(flowers, species)
  sref(Z, "voting_hard")
  expect_identical(colnames(Z), paste0("votingclassifier_", c("nb", "lda")))
  soft <- VotingClassifier$new(members, voting = "soft")$fit(flowers, species)
  Z <- soft$transform(flowers)
  sref(Z, "voting_soft")
  expect_identical(colnames(Z)[c(1, 6)],
                   c("votingclassifier_nb0", "votingclassifier_lda2"))
  soft$set_params(flatten_transform = FALSE)
  A <- soft$transform(flowers)
  expect_identical(dim(A), c(2L, 150L, 3L))
  sref(A[2, , ], "voting_array")
  expect_error(soft$get_feature_names_out(), "flatten_transform")
  reg <- VotingRegressor$new(list(lr = LinearRegression$new(),
                                  ridge = Ridge$new()))
  Z <- reg$fit_transform(cars, mpg)
  sref(Z, "voting_regressor", 1e-9)
  expect_identical(colnames(Z), reg$get_feature_names_out())
  no_proba <- VotingClassifier$new(list(r = RidgeClassifier$new()), "soft")
  expect_error(no_proba$fit(flowers, species)$transform(flowers),
               "no predict_proba")
})

test_that("a stacking model can be a step before another model", {
  stack <- StackingClassifier$new(list(nb = GaussianNB$new(),
                                       lda = LinearDiscriminantAnalysis$new()))
  pipe <- Pipeline$new(list(stack, KNeighborsClassifier$new()))
  expect_gt(pipe$fit(flowers, species)$score(flowers, species), 0.95)
})

test_that("PLSRegression transforms responses as scikit-learn does", {
  targets <- list(one = mpg, two = cars[, c("qsec", "disp")])
  for (name in names(targets)) {
    pls <- PLSRegression$new(2, tol = 1e-12)
    out <- pls$fit_transform(cars, targets[[name]])
    sref(out$x_scores, paste0("pls_x_", name), 1e-8)
    sref(out$y_scores, paste0("pls_y_", name), 1e-8)
    expect_identical(pls$transform(cars), out$x_scores)
  }
  expect_error(pls$transform(cars, mpg), "2 columns")
})
