P <- "feature_selection_"
fs_ref <- function(name) ref(paste0(P, name))
expect_fs <- function(object, name, tolerance = 1e-8) {
  expect_ref(object, paste0(P, name), tolerance)
}
# Statistics and p-values span many orders of magnitude: compare them
# relatively, as max(abs(r / expected - 1)).
mask <- function(selector) unname(selector$get_support()) * 1
air <- as.matrix(airquality[1:4])
am <- cars[, "am"]
gear <- cars[, "gear"]
counts <- cars[, c("cyl", "vs", "am", "gear", "carb")]
tied <- cbind(flowers, copy = flowers[, 3], constant = 1)

test_that("score functions match scikit-learn", {
  f <- f_classif(flowers, species)
  expect_named(f, c("f_statistic", "p_values"))
  expect_named(f$f_statistic, colnames(flowers))
  expected <- fs_ref("f_classif")
  expect_lt(max(abs(f$f_statistic / expected[, 1] - 1)), 1e-10)
  expect_lt(max(abs(f$p_values / expected[, 2] - 1)), 1e-8)
  g <- f_oneway(flowers[1:50, 2:3], flowers[51:100, 2:3], flowers[101:150, 2:3])
  expect_lt(max(abs(cbind(g$f_statistic, g$p_values) / fs_ref("f_oneway") - 1)),
            1e-8)

  for (tag in c("", "_origin")) {
    center <- tag == ""
    r <- f_regression(cars, mpg, center = center)
    expected <- fs_ref(paste0("f_regression", tag))
    expect_lt(max(abs(r$f_statistic / expected[, 1] - 1)), 1e-10)
    expect_lt(max(abs(r$p_values / expected[, 2] - 1)), 1e-8)
    expect_fs(r_regression(cars, mpg, center = center),
              paste0("r_regression", tag), 1e-12)
  }

  edge <- cbind(cars[, 1:2], constant = 1)
  r <- f_regression(edge, mpg)
  expected <- fs_ref("f_regression_finite")
  expect_equal(unname(r$f_statistic), expected[, 1], tolerance = 1e-10)
  expect_equal(unname(r$p_values), expected[, 2], tolerance = 1e-8)
  small_X <- cbind(fit = c(0, 0, 2, 2), constant = 1, other = c(1, 0, 1, 3))
  small_y <- c(0, 0, 2, 2)
  r <- f_regression(small_X, small_y)
  expect_identical(r$f_statistic[["fit"]], .Machine$double.xmax)
  # The largest double is checked above: some platforms read it back from the
  # CSV file as Inf, so compare the other entries only.
  expected <- fs_ref("f_regression_small")
  got <- unname(cbind(r$f_statistic, r$p_values))
  expect_lt(max(abs(got[-1, ] - expected[-1, ])), 1e-12)
  expect_lt(abs(got[1, 2] - expected[1, 2]), 1e-12)
  raw <- f_regression(small_X, small_y, force_finite = FALSE)
  expected <- fs_ref("f_regression_raw")
  expect_identical(is.nan(unname(raw$f_statistic)), expected[, 3] == 1)
  expect_identical(is.infinite(unname(raw$f_statistic)), expected[, 4] == 1)
  expect_identical(is.nan(unname(raw$p_values)), expected[, 5] == 1)
  finite <- is.finite(raw$f_statistic)
  expect_equal(unname(raw$f_statistic[finite]), expected[finite, 1],
               tolerance = 1e-12)
  expect_true(is.nan(r_regression(small_X, small_y,
                                  force_finite = FALSE)[["constant"]]))

  for (case in list(list("chi2_iris", flowers, species),
                    list("chi2_binary", counts, am),
                    list("chi2_gear", counts, gear))) {
    r <- chi2(case[[2]], case[[3]])
    expect_named(r, c("chi2", "p_values"))
    expected <- fs_ref(case[[1]])
    expect_lt(max(abs(r$chi2 / expected[, 1] - 1)), 1e-10)
    expect_lt(max(abs(r$p_values / expected[, 2] - 1)), 1e-8)
  }
})

test_that("score functions check their input", {
  expect_error(chi2(scaled_cars, am), "non-negative")
  expect_error(f_classif(flowers, species[-1]), "one complete target")
  expect_error(f_regression(cars, as.character(mpg)), "numeric response")
  expect_error(f_oneway(flowers[1:5, ]), "two groups")
  expect_error(f_oneway(flowers[1:5, ], flowers[6:9, 1:2]), "same columns")
  expect_warning(f_classif(cbind(flowers, constant = 1), species), "constant")
})

test_that("mutual information matches scikit-learn for a given seed", {
  expect_fs(mutual_info_classif(flowers, species, random_state = 0),
            "mi_classif", 1e-12)
  expect_fs(mutual_info_classif(flowers, species, n_neighbors = 5,
                                random_state = 7), "mi_classif_k5", 1e-12)
  expect_fs(mutual_info_regression(cars, mpg, random_state = 0),
            "mi_regression", 1e-12)
  discrete <- mutual_info_regression(cars, mpg, random_state = 0,
                                     discrete_features = c(1, 7, 8, 9, 10))
  expect_fs(discrete, "mi_regression_discrete", 1e-12)
  by_name <- mutual_info_regression(
    cars, mpg, random_state = 0,
    discrete_features = c("cyl", "vs", "am", "gear", "carb"))
  expect_identical(by_name, discrete)
  X <- cars[, c("cyl", "disp", "hp", "vs", "am", "gear", "carb")]
  expect_fs(mutual_info_classif(X, am, random_state = 3,
                                discrete_features = c(TRUE, FALSE, FALSE,
                                                      FALSE, TRUE, TRUE, TRUE)),
            "mi_classif_discrete", 1e-12)
  expect_fs(mutual_info_classif(counts, gear, discrete_features = TRUE),
            "mi_classif_all_discrete", 1e-12)
  expect_named(mutual_info_classif(flowers, species, random_state = 0),
               colnames(flowers))
})

test_that("mutual information is reproducible and checks its input", {
  a <- with_seed(1, mutual_info_regression(cars, mpg))
  b <- with_seed(1, mutual_info_regression(cars, mpg))
  expect_identical(a, b)
  expect_lt(max(abs(a - fs_ref("mi_regression"))), 0.05)
  expect_error(mutual_info_classif(flowers, mpg[1:150 %% 32 + 1] + 0.5),
               "continuous")
  expect_error(mutual_info_regression(cars, mpg, discrete_features = "speed"),
               "discrete_features")
  expect_error(mutual_info_regression(cars, mpg, n_neighbors = 0),
               "n_neighbors")
})

test_that("VarianceThreshold matches scikit-learn, missing values included", {
  v <- VarianceThreshold$new()$fit(air)
  expect_fs(v$variances_, "variance_air", 1e-9)
  expect_identical(mask(v), fs_ref("variance_air_support"))
  v100 <- VarianceThreshold$new(threshold = 100)
  out <- v100$fit_transform(air)
  expect_identical(mask(v100), fs_ref("variance_air_100"))
  kept <- fs_ref("variance_air_100") == 1
  expect_identical(colnames(out), colnames(air)[kept])
  expect_identical(out, air[, v100$get_support(indices = TRUE)])
  t <- VarianceThreshold$new(0.5)$fit(tied)
  expect_fs(t$variances_, "variance_tied", 1e-12)
  expect_identical(mask(t), fs_ref("variance_tied_support"))
  expect_identical(VarianceThreshold$new()$fit(tied)$variances_[["constant"]],
                   0)
  expect_error(VarianceThreshold$new(1e6)$fit(air), "No feature in X meets")
  expect_error(VarianceThreshold$new(-1)$fit(air), "threshold")
  expect_error(VarianceThreshold$new()$fit(cbind(a = c(1, Inf))), "infinite")
})

test_that("univariate selectors match scikit-learn, ties included", {
  for (k in c(1, 2, 3, 5)) {
    s <- SelectKBest$new(f_classif, k = k)$fit(tied[, 1:5], species)
    expect_identical(mask(s), fs_ref(paste0("kbest_tied_", k)))
  }
  s <- SelectKBest$new(f_regression, k = 4)$fit(cars, mpg)
  expect_identical(mask(s), fs_ref("kbest_cars"))
  expect_lt(max(abs(s$scores_ / fs_ref("kbest_cars_scores") - 1)), 1e-10)
  expect_lt(max(abs(s$pvalues_ / fs_ref("kbest_cars_pvalues") - 1)), 1e-8)
  expect_fs(s$inverse_transform(s$transform(cars[1:3, ])),
            "kbest_cars_inverse", 1e-12)
  expect_identical(colnames(s$inverse_transform(s$transform(cars[1:3, ]))),
                   colnames(cars))
  for (q in c(10, 25, 30, 50, 80)) {
    s <- SelectPercentile$new(f_regression, percentile = q)$fit(cars, mpg)
    expect_identical(mask(s), fs_ref(paste0("percentile_cars_", q)))
  }
  for (q in c(20, 40, 60)) {
    s <- SelectPercentile$new(percentile = q)$fit(tied[, 1:5], species)
    expect_identical(mask(s), fs_ref(paste0("percentile_tied_", q)))
  }
  s <- SelectPercentile$new(r_regression, percentile = 50)$fit(cars, mpg)
  expect_null(s$pvalues_)
  expect_identical(mask(s), fs_ref("percentile_r"))
  selectors <- list(fpr = SelectFpr, fdr = SelectFdr, fwe = SelectFwe)
  for (alpha in c(0.05, 1e-4, 1e-8)) {
    tag <- c("005", "00001", "1em08")[match(alpha, c(0.05, 1e-4, 1e-8))]
    for (name in names(selectors)) {
      s <- selectors[[name]]$new(f_regression, alpha = alpha)$fit(cars, mpg)
      expect_identical(mask(s), fs_ref(paste0(name, "_", tag)))
    }
  }
  for (mode in c("percentile", "k_best", "fpr", "fdr", "fwe")) {
    param <- c(percentile = 40, k_best = 3, fpr = 1e-4, fdr = 1e-4,
               fwe = 1e-4)[[mode]]
    s <- GenericUnivariateSelect$new(f_regression, mode = mode, param = param)
    expect_identical(mask(s$fit(cars, mpg)), fs_ref(paste0("generic_", mode)))
  }
  expect_identical(mask(SelectKBest$new(chi2, k = 2)$fit(counts, gear)),
                   fs_ref("kbest_chi2"))
})

test_that("univariate selectors keep names and check their settings", {
  s <- SelectKBest$new(k = 2)
  out <- s$fit_transform(iris[1:4], iris$Species)
  expect_identical(colnames(out), c("Petal.Length", "Petal.Width"))
  expect_identical(s$get_feature_names_out(), colnames(out))
  expect_identical(s$get_support(indices = TRUE), 3:4)
  expect_named(s$get_support(), colnames(flowers))
  expect_identical(unname(SelectKBest$new(k = 1)$fit(unname(flowers), species)$
                            get_feature_names_out()), "x2")
  expect_identical(ncol(SelectKBest$new(k = "all")$fit_transform(flowers,
                                                                 species)), 4L)
  expect_warning(SelectKBest$new(k = 9)$fit(flowers, species), "greater")
  expect_warning(none <- SelectKBest$new(k = 0)$fit_transform(flowers, species),
                 "No features")
  expect_identical(dim(none), c(150L, 0L))
  expect_error(SelectKBest$new(k = -1)$fit(flowers, species), "k must")
  expect_error(SelectPercentile$new(percentile = 101)$fit(flowers, species),
               "percentile")
  expect_error(SelectFpr$new(r_regression)$fit(cars, mpg), "p-values")
  expect_error(SelectFdr$new(alpha = 2)$fit(flowers, species), "alpha")
  expect_error(GenericUnivariateSelect$new(mode = "best")$fit(flowers, species),
               "mode")
  expect_error(SelectKBest$new()$fit(flowers), "needs a target")
  expect_error(SelectKBest$new()$transform(flowers), "Call fit first")
  expect_error(SelectKBest$new(score_func = 1)$fit(flowers, species),
               "score_func")
  expect_error(s$transform(flowers[, 4:1]), "changed")
  expect_error(s$inverse_transform(flowers), "different shape")
  # a new setting applies at the next fit; clones are unfitted
  s$set_params(k = 3)
  expect_identical(sum(s$get_support()), 2L)
  expect_identical(sum(s$fit(flowers, species)$get_support()), 3L)
  expect_null(s$clone()$support_)
  expect_identical(s$clone()$params$k, 3)
  expect_error(s$set_params(n = 2), "no parameter")
})

test_that("SelectFromModel matches scikit-learn", {
  s <- SelectFromModel$new(Lasso$new(alpha = 0.5, tol = 1e-12,
                                     max_iter = 100000))$fit(scaled_cars, mpg)
  expect_identical(mask(s), fs_ref("sfm_lasso"))
  expect_equal(s$threshold_, fs_ref("sfm_lasso_threshold"))
  thresholds <- list(mean = "mean", median = "median", scaled = "1.25*mean",
                     number = 1.5, half_median = "0.5 * median")
  for (tag in names(thresholds)) {
    s <- SelectFromModel$new(LinearRegression$new(),
                             threshold = thresholds[[tag]])
    s$fit(scaled_cars, mpg)
    expect_identical(mask(s), fs_ref(paste0("sfm_ols_", tag)))
    expect_fs(s$threshold_, paste0("sfm_ols_", tag, "_threshold"), 1e-10)
  }
  s <- SelectFromModel$new(LinearRegression$new(), threshold = -Inf,
                           max_features = 3)$fit(scaled_cars, mpg)
  expect_identical(mask(s), fs_ref("sfm_max_features"))
  expect_identical(s$max_features_, 3)
  s <- SelectFromModel$new(LinearRegression$new(),
                           max_features = function(X) ncol(X) %/% 5)
  expect_identical(mask(s$fit(scaled_cars, mpg)), fs_ref("sfm_max_mean"))
  orders <- list(`1` = 1, `2` = 2, inf = Inf, minus_inf = -Inf, `3` = 3)
  for (tag in names(orders)) {
    s <- SelectFromModel$new(LogisticRegression$new(tol = 1e-10),
                             norm_order = orders[[tag]])$fit(flowers, species)
    expect_identical(mask(s), fs_ref(paste0("sfm_logistic_", tag)))
    expect_fs(s$threshold_, paste0("sfm_logistic_", tag, "_threshold"), 1e-10)
  }
  s <- SelectFromModel$new(LinearSVC$new(tol = 1e-12, max_iter = 100000))
  s$fit(flowers, species)
  expect_identical(mask(s), fs_ref("sfm_linearsvc"))
  expect_fs(s$threshold_, "sfm_linearsvc_threshold", 1e-7)
  tree <- DecisionTreeClassifier$new(max_depth = 3, random_state = 0)
  s <- SelectFromModel$new(tree)$fit(flowers, species)
  expect_identical(mask(s), fs_ref("sfm_tree"))
  expect_fs(s$threshold_, "sfm_tree_threshold", 1e-12)
  expect_null(tree$n_features_in_)                 # the original is untouched
})

test_that("SelectFromModel handles prefit models, getters and bad settings", {
  fitted <- LinearRegression$new()$fit(scaled_cars, mpg)
  s <- SelectFromModel$new(fitted, prefit = TRUE, threshold = "median")
  expect_fs(s$transform(scaled_cars[1:4, ]), "sfm_prefit", 1e-12)
  expect_identical(s$estimator_, fitted)
  expect_error(SelectFromModel$new(LinearRegression$new(), prefit = TRUE)$
                 fit(scaled_cars, mpg), "expected to be a fitted")
  by_name <- SelectFromModel$new(LinearRegression$new(),
                                 importance_getter = "coef_")
  by_function <- SelectFromModel$new(LinearRegression$new(),
                                     importance_getter = function(m) m$coef_)
  auto <- SelectFromModel$new(LinearRegression$new())$fit(scaled_cars, mpg)
  expect_identical(by_name$fit(scaled_cars, mpg)$support_, auto$support_)
  expect_identical(by_function$fit(scaled_cars, mpg)$support_, auto$support_)
  pipe <- Pipeline$new(list(scale = StandardScaler$new(),
                            ols = LinearRegression$new()))
  expect_error(SelectFromModel$new(pipe)$fit(cars, mpg), "steps_")
  in_pipe <- SelectFromModel$new(pipe, importance_getter = "steps_.ols.coef_")
  expect_identical(in_pipe$fit(cars, mpg)$support_, auto$support_)
  expect_error(SelectFromModel$new(LinearRegression$new(),
                                   importance_getter = "weights_")$
                 fit(cars, mpg), "no attribute")
  expect_error(SelectFromModel$new(LinearRegression$new(), threshold = "max")$
                 fit(cars, mpg), "Expected threshold")
  expect_error(SelectFromModel$new(LinearRegression$new(),
                                   threshold = "2*max")$fit(cars, mpg),
               "Unknown reference")
  expect_error(SelectFromModel$new(LinearRegression$new(), norm_order = 0)$
                 fit(cars, mpg), "norm_order")
  expect_error(SelectFromModel$new(LinearRegression$new(), max_features = -1)$
                 fit(cars, mpg), "max_features")
  expect_error(SelectFromModel$new(KMeans), "estimator")
  # random forests: the forest's impurity decrease, scaled to sum to 1
  forest <- RandomForestClassifier$new(n_estimators = 30, random_state = 1)
  s <- SelectFromModel$new(forest)$fit(flowers, species)
  expect_identical(s$get_feature_names_out(), c("Petal.Length", "Petal.Width"))
  expect_equal(s$threshold_, 0.25)
  # data frames stay data frames
  df <- SelectFromModel$new(DecisionTreeClassifier$new(random_state = 0))$
    fit_transform(iris[1:4], iris$Species)
  expect_s3_class(df, "data.frame")
})

test_that("RFE matches scikit-learn", {
  settings <- list(n3 = list(n_features_to_select = 3),
                   step2 = list(n_features_to_select = 2, step = 2),
                   step_fraction = list(n_features_to_select = 1, step = 0.3),
                   half = list(),
                   fraction = list(n_features_to_select = 0.4))
  for (tag in names(settings)) {
    r <- do.call(RFE$new, c(list(LinearRegression$new()), settings[[tag]]))
    r$fit(scaled_cars, mpg)
    expect_fs(r$ranking_, paste0("rfe_", tag, "_ranking"), 0.5)
    expect_identical(mask(r), fs_ref(paste0("rfe_", tag, "_support")))
    expect_identical(r$n_features_, sum(r$support_))
  }
  r <- RFE$new(LinearRegression$new(), n_features_to_select = 3)$
    fit(scaled_cars, mpg)
  expect_fs(r$predict(scaled_cars), "rfe_n3_predict", 1e-10)
  expect_fs(r$score(scaled_cars, mpg), "rfe_n3_score", 1e-12)
  expect_named(r$ranking_, colnames(cars))
  expect_identical(colnames(r$transform(scaled_cars)),
                   r$get_feature_names_out())
  r <- RFE$new(LogisticRegression$new(tol = 1e-10), n_features_to_select = 1)
  r$fit(flowers, species)
  expect_fs(r$ranking_, "rfe_logistic_ranking", 0.5)
  expect_fs(r$predict_proba(flowers[seq(1, 150, 10), ]), "rfe_logistic_proba",
            1e-9)
  expect_identical(r$classes_, levels(species))
  expect_true(r$classifier)
  r <- RFE$new(LinearSVC$new(tol = 1e-12, max_iter = 100000),
               n_features_to_select = 2)$fit(flowers, species)
  expect_fs(r$ranking_, "rfe_linearsvc_ranking", 0.5)
  expect_true(is.matrix(r$decision_function(flowers[1:3, ])))
  tree <- DecisionTreeClassifier$new(max_depth = 3, random_state = 0)
  r <- RFE$new(tree, n_features_to_select = 1)$fit(flowers, species)
  expect_fs(r$ranking_, "rfe_tree_ranking", 0.5)
})

test_that("RFE checks its settings and works in a pipeline", {
  ols <- LinearRegression$new()
  expect_error(RFE$new(ols, step = 0)$fit(cars, mpg), "step")
  expect_error(RFE$new(ols, n_features_to_select = -2)$fit(cars, mpg),
               "n_features_to_select")
  expect_error(RFE$new(ols)$fit(cars[, 1, drop = FALSE], mpg), "2 features")
  expect_error(RFE$new(ols)$fit(cars), "needs a target")
  expect_warning(r <- RFE$new(ols, n_features_to_select = 20)$fit(cars, mpg),
                 "no feature selection")
  expect_identical(r$n_features_, 10L)
  expect_error(RFE$new(KNeighborsRegressor$new())$fit(cars, mpg), "coef_")
  expect_message(RFE$new(ols, n_features_to_select = 9, verbose = 1)$
                   fit(cars, mpg), "Fitting estimator with 10 features")
  model <- Pipeline$new(list(rfe = RFE$new(ols, n_features_to_select = 4),
                             ols = LinearRegression$new()))
  expect_fs(model$fit(scaled_cars, mpg)$predict(scaled_cars),
            "pipeline_rfe_predict", 1e-10)
  # RFE can end a pipeline, and be cross-validated
  last <- Pipeline$new(list(scale = StandardScaler$new(),
                            rfe = RFE$new(LogisticRegression$new(), 2)))
  expect_true(last$classifier)
  expect_length(cross_val_score(last, flowers, species, cv = 3), 3)
  r <- RFE$new(ols, n_features_to_select = 2)
  expect_null(r$clone()$support_)
  r$set_params(n_features_to_select = 3)
  expect_identical(r$fit(cars, mpg)$n_features_, 3L)
})

test_that("RFECV matches scikit-learn", {
  settings <- list(
    ols = list(cv = KFold$new(5)),
    ols_mse = list(cv = KFold$new(4, shuffle = TRUE, random_state = 3),
                   scoring = "neg_mean_squared_error"),
    ols_step = list(cv = KFold$new(5), step = 3, min_features_to_select = 2))
  for (tag in names(settings)) {
    r <- do.call(RFECV$new, c(list(LinearRegression$new()), settings[[tag]]))
    r$fit(scaled_cars, mpg)
    name <- paste0("rfecv_", tag)
    expect_identical(r$n_features_, as.integer(ref(paste0(P, name, "_n"))))
    expect_fs(r$ranking_, paste0(name, "_ranking"), 0.5)
    expect_fs(r$cv_results_$mean_test_score, paste0(name, "_mean"), 1e-9)
    expect_fs(r$cv_results_$std_test_score, paste0(name, "_std"), 1e-9)
    expect_fs(r$cv_results_$n_features, paste0(name, "_sizes"), 0.5)
    expect_fs(r$cv_results_$split1_test_score, paste0(name, "_split1"), 1e-9)
    expect_fs(r$cv_results_$split1_ranking, paste0(name, "_split1_ranking"),
              0.5)
    expect_fs(r$cv_results_$split1_support * 1,
              paste0(name, "_split1_support"), 0.5)
  }
  cv <- StratifiedKFold$new(5, shuffle = TRUE, random_state = 0)
  r <- RFECV$new(LogisticRegression$new(), cv = cv)$fit(flowers, species)
  expect_identical(r$n_features_, as.integer(fs_ref("rfecv_logistic_n")))
  expect_fs(r$ranking_, "rfecv_logistic_ranking", 0.5)
  expect_fs(r$cv_results_$mean_test_score, "rfecv_logistic_mean", 1e-12)
  expect_identical(r$score(flowers, species),
                   accuracy_score(species, r$predict(flowers)))
  expect_named(r$cv_results_, c("mean_test_score", "std_test_score",
                                paste0("split", 0:4, "_test_score"),
                                paste0("split", 0:4, "_ranking"),
                                paste0("split", 0:4, "_support"),
                                "n_features"))
  expect_error(RFECV$new(LinearRegression$new(), min_features_to_select = 0)$
                 fit(cars, mpg), "min_features_to_select")
  expect_warning(RFECV$new(LinearRegression$new(), min_features_to_select = 11,
                           cv = 3)$fit(cars, mpg), "no feature selection")
})

test_that("SequentialFeatureSelector matches scikit-learn", {
  settings <- list(
    forward = list(n_features_to_select = 3),
    backward = list(n_features_to_select = 3, direction = "backward"),
    auto = list(),
    tol = list(tol = 0.01),
    backward_tol = list(tol = -0.01, direction = "backward"),
    fraction = list(n_features_to_select = 0.2),
    mse = list(n_features_to_select = 2, scoring = "neg_mean_squared_error",
               cv = KFold$new(4, shuffle = TRUE, random_state = 1)))
  for (tag in names(settings)) {
    s <- do.call(SequentialFeatureSelector$new,
                 c(list(LinearRegression$new()), settings[[tag]]))
    expect_identical(mask(s$fit(cars, mpg)), fs_ref(paste0("sfs_", tag)))
    expect_identical(s$n_features_to_select_, sum(s$support_))
  }
  for (direction in c("forward", "backward")) {
    s <- SequentialFeatureSelector$new(LogisticRegression$new(),
                                       n_features_to_select = 2,
                                       direction = direction)
    expect_identical(mask(s$fit(flowers, species)),
                     fs_ref(paste0("sfs_logistic_", direction)))
  }
})

test_that("SequentialFeatureSelector checks its settings", {
  ols <- LinearRegression$new()
  expect_error(SequentialFeatureSelector$new(ols, n_features_to_select = 10)$
                 fit(cars, mpg), "< n_features")
  expect_error(SequentialFeatureSelector$new(ols, tol = -1)$fit(cars, mpg),
               "strictly positive")
  expect_error(SequentialFeatureSelector$new(ols, direction = "up")$
                 fit(cars, mpg), "direction")
  expect_error(SequentialFeatureSelector$new(ols)$fit(cars[, 1, drop = FALSE],
                                                     mpg), "2 features")
  s <- SequentialFeatureSelector$new(ols, n_features_to_select = 1, cv = 3)
  expect_identical(s$fit_transform(mtcars[-1], mtcars$mpg),
                   mtcars[-1][s$get_support()])
  expect_null(s$clone()$support_)
})

test_that("selectors work inside pipelines and grid searches", {
  model <- Pipeline$new(list(scale = StandardScaler$new(),
                             select = SelectKBest$new(f_classif, k = 2),
                             classify = LogisticRegression$new()))
  model$fit(flowers, species)
  expect_fs(model$predict_proba(flowers[seq(1, 150, 15), ]), "pipeline_proba",
            1e-9)
  expect_identical(model$steps_$select$get_feature_names_out(),
                   c("Petal.Length", "Petal.Width"))
  search <- GridSearchCV$new(model, list(select__k = 1:4), cv = 3)
  search$fit(flowers, species)
  expect_true(search$best_params_$select__k %in% 1:4)
  model <- Pipeline$new(list(
    variance = VarianceThreshold$new(),
    select = SequentialFeatureSelector$new(LinearRegression$new(),
                                           n_features_to_select = 2, cv = 3),
    regress = LinearRegression$new()))
  expect_gt(model$fit(cars, mpg)$score(cars, mpg), 0.8)
})
