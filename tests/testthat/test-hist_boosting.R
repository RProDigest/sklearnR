hgb_data <- utils::read.csv(test_path("fixtures", "hist_boosting_data.csv"))
hgb_X <- as.matrix(hgb_data[c("x1", "x2", "x3", "x4", "x5")])
hgb_Xn <- hgb_X[, -3]
hgb_train <- 1:450
hgb_test <- 451:600
hgb_ref <- function(object, name, tolerance = 1e-12) {
  expect_ref(object, paste0("hist_boosting_", name), tolerance)
}
HGBR <- HistGradientBoostingRegressor$new
HGBC <- HistGradientBoostingClassifier$new

test_that("the regressor matches scikit-learn", {
  hgb_ref(HGBR(min_samples_leaf = 3, max_iter = 60)$fit(cars, mpg)$
            predict(cars), "hgb_mtcars")
  hgb_ref(HGBR(min_samples_leaf = 5, max_depth = 2, l2_regularization = 1,
               learning_rate = 0.3, max_iter = 30)$
            fit(flowers[, -1], flowers[, 1])$predict(flowers[, -1]),
          "hgb_iris_depth")
  hgb_ref(HGBR(max_leaf_nodes = 6, max_bins = 16, max_iter = 30)$
            fit(hgb_Xn[hgb_train, ], hgb_data$y_reg[hgb_train])$
            predict(hgb_Xn[hgb_test, ]), "hgb_small_bins")
  targets <- list(squared_error = "y_reg", absolute_error = "y_reg",
                  poisson = "y_count", gamma = "y_pos")
  for (loss in names(targets)) {
    y <- hgb_data[[targets[[loss]]]]
    m <- HGBR(loss = loss, max_iter = 40)$fit(hgb_Xn[hgb_train, ],
                                              y[hgb_train])
    hgb_ref(m$predict(hgb_Xn[hgb_test, ]), paste0("hgb_", loss))
    expect_identical(m$n_iter_, 40L)
    expect_false(m$do_early_stopping_)
    expect_length(m$train_score_, 0)
  }
  m <- HGBR(max_iter = 40)$fit(hgb_Xn[hgb_train, ], hgb_data$y_reg[hgb_train])
  hgb_ref(m$baseline_prediction_, "hgb_baseline", 1e-15)
  hgb_ref(m$bin_thresholds_[[4]], "hgb_thresholds_x5", 1e-13)   # quantiles
  hgb_ref(m$bin_thresholds_[[2]], "hgb_thresholds_x2", 1e-13)   # midpoints
  staged <- m$staged_predict(hgb_Xn[hgb_test, ])
  expect_length(staged, 40)
  hgb_ref(staged[[10]], "hgb_staged_10")
  expect_identical(staged[[40]], m$predict(hgb_Xn[hgb_test, ]))
  hgb_ref(HGBR(loss = "quantile", quantile = 0.8, max_iter = 40)$
            fit(hgb_Xn[hgb_train, ], hgb_data$y_reg[hgb_train])$
            predict(hgb_Xn[hgb_test, ]), "hgb_quantile")
})

test_that("categorical features, missing values and constraints match", {
  y <- hgb_data$y_reg
  hgb_ref(HGBR(categorical_features = 3, max_iter = 40)$
            fit(hgb_X[hgb_train, ], y[hgb_train])$predict(hgb_X[hgb_test, ]),
          "hgb_categorical")
  hgb_ref(HGBR(categorical_features = 3, min_samples_leaf = 40, max_iter = 20)$
            fit(hgb_X[hgb_train, ], y[hgb_train])$predict(hgb_X[hgb_test, ]),
          "hgb_categorical_big_leaf")
  m <- HGBR(monotonic_cst = c(1, -1, 0, 0), max_iter = 40)$
    fit(hgb_Xn[hgb_train, ], y[hgb_train])
  hgb_ref(m$predict(hgb_Xn[hgb_test, ]), "hgb_monotonic")
  grid <- matrix(0, 50, 4, dimnames = list(NULL, colnames(hgb_Xn)))
  grid[, 1] <- seq(-3, 3, length.out = 50)
  expect_true(all(diff(m$predict(grid)) >= 0))
  hgb_ref(HGBR(interaction_cst = list(1:2, 3:4), max_iter = 40)$
            fit(hgb_Xn[hgb_train, ], y[hgb_train])$
            predict(hgb_Xn[hgb_test, ]), "hgb_interaction")
})

test_that("the classifier matches scikit-learn", {
  m <- HGBC()$fit(flowers, species)
  expect_identical(m$n_trees_per_iteration_, 3L)
  hgb_ref(m$predict_proba(flowers), "hgbc_iris_proba")
  hgb_ref(m$decision_function(flowers), "hgbc_iris_decision")
  two <- versicolor_virginica
  m <- HGBC(max_iter = 50)$fit(flowers[two, ], species[two])
  expect_identical(m$n_trees_per_iteration_, 1L)
  hgb_ref(m$predict_proba(flowers[two, ])[, 2], "hgbc_binary_proba")
  hgb_ref(m$decision_function(flowers[two, ]), "hgbc_binary_decision")
  expect_identical(m$predict(flowers[two, ]),
                   ifelse(m$decision_function(flowers[two, ]) > 0,
                          "virginica", "versicolor"))
  hgb_ref(HGBC(categorical_features = 3, max_iter = 40)$
            fit(hgb_X[hgb_train, ], hgb_data$y_bin[hgb_train])$
            predict_proba(hgb_X[hgb_test, ])[, 2], "hgbc_synthetic_binary")
  m <- HGBC(categorical_features = 3, max_iter = 40)$
    fit(hgb_X[hgb_train, ], hgb_data$y_multi[hgb_train])
  hgb_ref(m$predict_proba(hgb_X[hgb_test, ]), "hgbc_synthetic_multi")
  staged <- m$staged_predict_proba(hgb_X[hgb_test, ])
  hgb_ref(staged[[5]], "hgbc_staged_5")
  expect_identical(colnames(staged[[5]]), c("0", "1", "2"))
  expect_identical(m$staged_predict(hgb_X[hgb_test, ])[[40]],
                   m$predict(hgb_X[hgb_test, ]))
  expect_length(m$staged_decision_function(hgb_X[hgb_test, ]), 40)
  hgb_ref(HGBC(monotonic_cst = c(1, 0, 1, 0), max_iter = 40)$
            fit(hgb_Xn[hgb_train, ], hgb_data$y_bin[hgb_train])$
            predict_proba(hgb_Xn[hgb_test, ])[, 2], "hgbc_monotonic")
})

test_that("early stopping holds out scikit-learn's rows and stops with it", {
  cases <- list(
    es_reg = list(HGBR(early_stopping = TRUE, random_state = 0,
                       validation_fraction = 0.2, max_iter = 200),
                  hgb_Xn, hgb_data$y_reg),
    es_reg_r2 = list(HGBR(early_stopping = TRUE, random_state = 3,
                          scoring = NULL, max_iter = 200,
                          n_iter_no_change = 5), hgb_Xn, hgb_data$y_reg),
    es_bin = list(HGBC(early_stopping = TRUE, random_state = 1, max_iter = 200,
                       categorical_features = 3), hgb_X, hgb_data$y_bin),
    es_multi = list(HGBC(early_stopping = TRUE, random_state = 2,
                         max_iter = 200, categorical_features = 3,
                         scoring = NULL), hgb_X, hgb_data$y_multi),
    es_train = list(HGBR(early_stopping = TRUE, validation_fraction = NULL,
                         n_iter_no_change = 3, tol = 0.01, max_iter = 200),
                    hgb_Xn, hgb_data$y_reg))
  for (name in names(cases)) {
    case <- cases[[name]]
    m <- case[[1]]$fit(case[[2]], case[[3]])
    expect_true(m$do_early_stopping_)
    expect_identical(m$n_iter_,
                     as.integer(ref(paste0("hist_boosting_hgb_", name,
                                           "_n_iter"))))
    expect_length(m$train_score_, m$n_iter_ + 1)
    hgb_ref(m$train_score_, paste0("hgb_", name, "_train"))
    if (name == "es_train") {
      expect_length(m$validation_score_, 0)
    } else {
      hgb_ref(m$validation_score_, paste0("hgb_", name, "_val"))
    }
    new <- case[[2]][hgb_test, ]
    hgb_ref(if (m$classifier) m$predict_proba(new) else m$predict(new),
            paste0("hgb_", name, "_pred"))
  }
})

test_that("the early stopping rule and its switch work on their own", {
  set.seed(5)
  n <- 10001
  X <- matrix(stats::rnorm(2 * n), n)
  y <- X[, 1] + stats::rnorm(n)
  auto <- HGBR(max_iter = 2)$fit(X, y)
  expect_true(auto$do_early_stopping_)
  expect_length(auto$validation_score_, 3)
  expect_false(HGBR(max_iter = 2)$fit(X[1:10000, ], y[1:10000])$
                 do_early_stopping_)
  y <- hgb_data$y_reg
  # no iteration can beat the reference score by tol = 1e6, so fitting stops
  # once n_iter_no_change iterations have been scored
  m <- HGBR(early_stopping = TRUE, tol = 1e6, n_iter_no_change = 4,
            random_state = 0)$fit(hgb_Xn, y)
  expect_identical(m$n_iter_, 4L)
  m <- HGBR(early_stopping = TRUE, n_iter_no_change = 4,
            random_state = 0)$fit(hgb_Xn, y)
  s <- m$validation_score_
  k <- length(s)
  expect_false(any(s[k - 3:0] > s[k - 4] + 1e-7))     # stopped for a reason
  expect_lt(m$n_iter_, 100)
  off <- HGBR(early_stopping = FALSE, max_iter = 7)$fit(hgb_Xn, y)
  expect_identical(off$n_iter_, 7L)
  expect_length(off$validation_score_, 0)
})

test_that("early stopping without a seed generalises as scikit-learn's does", {
  skip_on_cran()
  y <- hgb_data$y_reg
  set.seed(1)
  a <- HGBR(early_stopping = TRUE)$fit(hgb_Xn[hgb_train, ], y[hgb_train])
  set.seed(1)
  b <- HGBR(early_stopping = TRUE)$fit(hgb_Xn[hgb_train, ], y[hgb_train])
  expect_identical(a$predict(hgb_Xn), b$predict(hgb_Xn))
  scores <- vapply(1:5, function(seed) {
    HGBR(early_stopping = TRUE, random_state = seed)$
      fit(hgb_Xn[hgb_train, ], y[hgb_train])$
      score(hgb_Xn[hgb_test, ], y[hgb_test])
  }, 0)
  full <- HGBR(max_iter = 40)$fit(hgb_Xn[hgb_train, ], y[hgb_train])$
    score(hgb_Xn[hgb_test, ], y[hgb_test])
  expect_gt(min(scores), full - 0.1)
})

test_that("data frames, factors, missing and unseen values are handled", {
  y <- hgb_data$y_reg
  df <- as.data.frame(hgb_X)
  df$x3 <- factor(paste0("c", df$x3), levels = paste0("c", c(5:0, NA)))
  df$x3[is.na(hgb_X[, 3])] <- NA
  a <- HGBR(max_iter = 15)$fit(df[hgb_train, ], y[hgb_train])
  b <- HGBR(max_iter = 15, categorical_features = "x3")$
    fit(hgb_X[hgb_train, ], y[hgb_train])
  expect_identical(a$is_categorical_, c(FALSE, FALSE, TRUE, FALSE, FALSE))
  expect_equal(a$predict(df[hgb_test, ]), b$predict(hgb_X[hgb_test, ]),
               tolerance = 1e-14)
  # an unseen category is treated as missing
  new <- df[hgb_test[1:5], ]
  new$x3 <- factor("zz")
  gone <- new
  gone$x3 <- factor(NA, levels = "c1")
  expect_identical(a$predict(new), a$predict(gone))
  expect_true(all(is.finite(b$predict(hgb_X[hgb_test, ] * NA))))
  expect_error(HGBR(categorical_features = NULL)$fit(df, y), "marked")
  text <- df
  text$x3 <- as.character(text$x3)
  expect_error(HGBR()$fit(text, y), "factors")
  wide <- data.frame(x = factor(seq_len(300)), z = stats::rnorm(300))
  expect_error(HGBR()$fit(wide, stats::rnorm(300)), "cardinality")
  expect_error(HGBR(monotonic_cst = c(0, 0, 1, 0, 0))$fit(df, y),
               "Categorical")
  expect_error(a$predict(df[, -1]), "changed")
})

test_that("bad settings are refused", {
  y <- hgb_data$y_reg
  expect_error(HGBR(loss = "huber")$fit(hgb_Xn, y), "loss")
  expect_error(HGBR(loss = "quantile")$fit(hgb_Xn, y), "quantile")
  expect_error(HGBR(loss = "gamma")$fit(hgb_Xn, y - 10), "positive")
  expect_error(HGBR(loss = "poisson")$fit(hgb_Xn, -abs(y)), "non-negative")
  expect_error(HGBR(max_bins = 256)$fit(hgb_Xn, y), "max_bins")
  expect_error(HGBR(max_features = 0)$fit(hgb_Xn, y), "max_features")
  expect_error(HGBR(learning_rate = 0)$fit(hgb_Xn, y), "learning_rate")
  expect_error(HGBR(warm_start = TRUE)$fit(hgb_Xn, y), "warm_start")
  expect_error(HGBR(scoring = "r2")$fit(hgb_Xn, y), "scoring")
  expect_error(HGBR(early_stopping = "yes")$fit(hgb_Xn, y), "early_stopping")
  expect_error(HGBR(validation_fraction = 1.5)$fit(hgb_Xn, y),
               "validation_fraction")
  expect_error(HGBR(monotonic_cst = c(2, 0, 0, 0))$fit(hgb_Xn, y), "-1, 0")
  expect_error(HGBR(interaction_cst = list(c(1, 9)))$fit(hgb_Xn, y),
               "interaction_cst")
  expect_error(HGBC(class_weight = "balanced")$fit(flowers, species),
               "class_weight")
  expect_error(HGBC(monotonic_cst = c(1, 0, 0, 0))$fit(flowers, species),
               "multiclass")
  expect_error(HGBR()$fit(matrix(letters[1:4], 2), 1:2), "numeric")
  expect_error(HGBR(random_state = -1)$fit(hgb_Xn, y), "random_state")
})

test_that("clone, set_params and seeds work", {
  y <- hgb_data$y_reg
  m <- HGBR(max_iter = 10)
  m$set_params(max_iter = 5, learning_rate = 0.2)
  expect_identical(m$fit(hgb_Xn, y)$n_iter_, 5L)
  copy <- m$clone()
  expect_null(copy$n_iter_)
  expect_identical(copy$fit(hgb_Xn, y)$predict(hgb_Xn), m$predict(hgb_Xn))
  expect_error(m$set_params(n_estimators = 3), "no parameter")
  draw <- function(seed) {
    HGBR(max_features = 0.5, max_iter = 10, random_state = seed)$
      fit(hgb_Xn, y)$predict(hgb_Xn)
  }
  expect_identical(draw(3), draw(3))
  expect_false(identical(draw(3), draw(4)))
  clf <- HGBC(max_iter = 10)$fit(flowers, species)
  expect_gt(clf$score(flowers, species), 0.95)
  expect_true(all(clf$predict(flowers) %in% levels(species)))
})

test_that("AdaBoostRegressor is reproducible and scores as scikit-learn's", {
  Xa <- as.matrix(hgb_data[c("x1", "x4", "x5")])
  y <- hgb_data$y_reg
  fit <- function(seed, loss = "linear", n = 50) {
    AdaBoostRegressor$new(loss = loss, n_estimators = n,
                          random_state = seed)$fit(Xa[hgb_train, ],
                                                   y[hgb_train])
  }
  a <- fit(1, n = 10)
  expect_identical(a$predict(Xa), fit(1, n = 10)$predict(Xa))
  expect_false(identical(a$predict(Xa), fit(2, n = 10)$predict(Xa)))
  expect_length(a$estimators_, 10)
  expect_length(a$estimator_weights_, 10)
  expect_true(all(a$estimator_errors_ > 0 & a$estimator_errors_ < 0.5))
  expect_equal(sum(a$feature_importances_), 1)
  staged <- a$staged_predict(Xa[hgb_test, ])
  expect_length(staged, 10)
  expect_identical(staged[[10]], a$predict(Xa[hgb_test, ]))
  knn <- AdaBoostRegressor$new(KNeighborsRegressor$new(), n_estimators = 3,
                               random_state = 1)$fit(Xa, y)
  expect_null(knn$feature_importances_)
  expect_error(AdaBoostRegressor$new(loss = "huber")$fit(Xa, y), "loss")
  expect_error(AdaBoostRegressor$new(DecisionTreeClassifier$new())$fit(Xa, y),
               "regressor")
  expect_error(AdaBoostRegressor$new(n_estimators = 0)$fit(Xa, y),
               "n_estimators")
  skip_on_cran()
  for (loss in c("linear", "square", "exponential")) {
    r2 <- vapply(1:5, function(seed) {
      fit(seed, loss)$score(Xa[hgb_test, ], y[hgb_test])
    }, 0)
    expect_lt(abs(mean(r2) - ref(paste0("hist_boosting_ada_r2_", loss))),
              0.03)
  }
})
