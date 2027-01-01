# Feature selectors that wrap a model: SelectFromModel, RFE, RFECV and
# SequentialFeatureSelector, following sklearn.feature_selection.

# Importances ------------------------------------------------------------------

# The importances of a fitted estimator, as scikit-learn's
# _get_feature_importances(): `getter` is "auto" (coef_, then
# feature_importances_), a path of attribute names joined by dots, or a
# function of the estimator.
fs_raw_importances <- function(estimator, getter) {
  if (is.function(getter)) return(getter(estimator))
  if (!is.character(getter) || length(getter) != 1 || is.na(getter)) {
    stop("importance_getter must be \"auto\", an attribute name or a function",
         call. = FALSE)
  }
  if (getter == "auto") {
    value <- estimator$coef_
    if (is.null(value)) value <- estimator$feature_importances_
    forest <- estimator$forest_
    if (is.null(value) && inherits(forest, "randomForest")) {
      # this package's random forests: mean decrease in impurity, normalised
      value <- forest$importance[, 1]
      value <- value / sum(value)
    }
    if (is.null(value)) {
      stop("With importance_getter = \"auto\", the estimator must have a ",
           "coef_ or feature_importances_ attribute after fitting. For a ",
           "pipeline, name the attribute, as in \"steps_.<step>.coef_\", or ",
           "pass a function", call. = FALSE)
    }
    return(value)
  }
  value <- estimator
  for (part in strsplit(getter, ".", fixed = TRUE)[[1]]) {
    value <- if (is.environment(value) || is.list(value)) value[[part]]
    if (is.null(value)) {
      stop("The fitted estimator has no attribute '", getter, "'",
           call. = FALSE)
    }
  }
  value
}

# One importance per feature: absolute values, or for one row per class or
# output the norm of each column ("norm"), or squares summed over the rows
# ("square")
fs_importances <- function(estimator, getter, p, how, norm_order = 1) {
  value <- fs_raw_importances(estimator, getter)
  if (is.data.frame(value)) value <- as.matrix(value)
  if (!is.numeric(value) || anyNA(value)) {
    stop("Feature importances must be numbers", call. = FALSE)
  }
  if (is.matrix(value) && ncol(value) != p && nrow(value) == p) {
    value <- t(value)
  }
  if (if (is.matrix(value)) ncol(value) != p else length(value) != p) {
    stop("Expected one importance per feature", call. = FALSE)
  }
  if (!is.matrix(value)) {
    value <- as.numeric(value)
    return(if (how == "square") value^2 else abs(value))
  }
  if (how == "square") return(unname(colSums(value^2)))
  a <- abs(value)
  unname(apply(a, 2, function(v) {
    if (norm_order == Inf) return(max(v))
    if (norm_order == -Inf) return(min(v))
    if (norm_order == 1) return(sum(v))
    if (norm_order == 2) return(sqrt(sum(v^2)))
    sum(v^norm_order)^(1 / norm_order)
  }))
}

fs_is_fitted <- function(estimator) {
  !is.null(estimator$n_features_in_) || !is.null(estimator$steps_)
}

fs_check_estimator <- function(estimator) {
  if (!is.environment(estimator) || !is.function(estimator$fit) ||
      !is.function(estimator$clone)) {
    stop("estimator must be an estimator of this package", call. = FALSE)
  }
}

# Fractions in (0, 1) count as shares of the features, whole numbers as counts
fs_is_fraction <- function(x) {
  is.numeric(x) && length(x) == 1 && is.finite(x) && x > 0 && x < 1
}

# SelectFromModel --------------------------------------------------------------

#' Select features by a model's importances
#'
#' Fits a model and keeps the features whose importance reaches a threshold,
#' following `sklearn.feature_selection.SelectFromModel`. Importances are the
#' absolute coefficients of a linear model (for one row of coefficients per
#' class, the norm of each column with order `norm_order`) or a tree model's
#' `feature_importances_`.
#'
#' This package's [RandomForestClassifier] and [RandomForestRegressor] have no
#' `feature_importances_`; for them `importance_getter = "auto"` uses the
#' forest's total decrease in node impurity, scaled to sum to 1. It ranks
#' features like scikit-learn's mean decrease in impurity, but its values come
#' from the 'randomForest' package and are not scikit-learn's.
#'
#' @section Construction:
#' `SelectFromModel$new(estimator, threshold = NULL, prefit = FALSE,
#' norm_order = 1, max_features = NULL, importance_getter = "auto")`
#'
#' * `estimator`: the model whose importances are used. It is cloned and fitted
#'   by `$fit()` unless `prefit = TRUE`.
#' * `threshold`: features with an importance below this are removed. A number,
#'   `"mean"`, `"median"` or a multiple such as `"1.25*mean"` or `"0.5*median"`
#'   of the importances. `NULL` means `1e-5` for L1-penalised models (the
#'   `Lasso` family, and `ElasticNet` with `l1_ratio = 1`) and `"mean"`
#'   otherwise.
#' * `prefit`: whether `estimator` is already fitted. `$fit(X)` then only
#'   records the selection, and `$transform()` works without it. The fitted
#'   model is used as it is, not copied: refitting it afterwards does not
#'   change a selection already made.
#' * `norm_order`: order of the norm across classes or outputs, a whole number
#'   other than 0, `Inf` or `-Inf`.
#' * `max_features`: keep at most this many of the most important features
#'   that reach the threshold. A whole number from 0, a function of `X`
#'   returning one, or `NULL` for no limit. Use `threshold = -Inf` to select by
#'   `max_features` alone.
#' * `importance_getter`: `"auto"`, the name of a fitted attribute (a path
#'   joined by dots, such as `"steps_.classify.coef_"` for a [Pipeline]), or a
#'   function of the fitted estimator.
#'
#' @section Methods:
#' `$fit(X, y)`, `$transform(X)`, `$fit_transform(X, y)`, `$get_support(indices
#' = FALSE)`, `$get_feature_names_out()`, `$inverse_transform(X)`,
#' `$set_params(...)` and `$clone()`, as for [VarianceThreshold]. A new
#' setting takes effect at the next fit. `$transform()` returns the kept
#' columns of `X`; a data frame stays a data frame.
#'
#' @section Fitted attributes:
#' `estimator_`, `threshold_`, `max_features_` (when `max_features` is set),
#' `support_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' X <- scale(mtcars[-1])
#' selector <- SelectFromModel$new(Lasso$new(alpha = 0.5))
#' selector$fit(X, mtcars$mpg)$get_feature_names_out()
#'
#' tree <- DecisionTreeClassifier$new(random_state = 0)
#' SelectFromModel$new(tree, threshold = "median")$fit(iris[1:4], iris$Species)$
#'   get_support()
SelectFromModel <- list(new = function(estimator, threshold = NULL,
                                       prefit = FALSE, norm_order = 1,
                                       max_features = NULL,
                                       importance_getter = "auto") {
  fs_check_estimator(estimator)
  new_estimator(
    "SelectFromModel", "transformer",
    list(estimator = estimator, threshold = threshold, prefit = prefit,
         norm_order = norm_order, max_features = max_features,
         importance_getter = importance_getter),
    input = raw_features,
    fit = function(X, y, params) {
      stopifnot(is_flag(params$prefit))
      order <- params$norm_order
      if (!is.numeric(order) || length(order) != 1 || is.na(order) ||
          order == 0 || (is.finite(order) && order != floor(order))) {
        stop("norm_order must be a whole number other than 0, Inf or -Inf",
             call. = FALSE)
      }
      max_features <- params$max_features
      if (is.function(max_features)) max_features <- max_features(X)
      if (!is.null(max_features) &&
          !(is.numeric(max_features) && length(max_features) == 1 &&
            is.finite(max_features) && max_features >= 0 &&
            max_features == floor(max_features))) {
        stop("max_features must be a whole number from 0, a function of X ",
             "returning one, or NULL", call. = FALSE)
      }
      if (params$prefit) {
        estimator <- params$estimator
        if (!fs_is_fitted(estimator)) {
          stop("When prefit = TRUE, estimator is expected to be a fitted ",
               "estimator.", call. = FALSE)
        }
      } else {
        estimator <- params$estimator$clone()
        estimator$fit(X, y)
      }
      scores <- fs_importances(estimator, params$importance_getter, ncol(X),
                               "norm", order)
      threshold <- fs_threshold(params$estimator, scores, params$threshold)
      mask <- rep(TRUE, ncol(X))
      if (!is.null(max_features)) {
        mask <- rep(FALSE, ncol(X))
        mask[utils::head(order(-scores, method = "radix"), max_features)] <-
          TRUE
      }
      mask[scores < threshold] <- FALSE
      out <- list(estimator_ = estimator, threshold_ = threshold,
                  support_ = stats::setNames(mask, colnames(X)))
      if (!is.null(max_features)) out$max_features_ <- max_features
      out
    },
    transform = function(self, X) fs_select_columns(X, self$support_),
    extra = function(obj, check) {
      fs_selector_methods(obj)
      transform <- obj$transform
      obj$transform <- function(X) {
        if (is.null(obj$support_) && isTRUE(obj$params$prefit)) obj$fit(X)
        transform(X)
      }
    }
  )
})

fs_threshold <- function(estimator, scores, threshold) {
  if (is.null(threshold)) {
    name <- estimator$name
    if (is.null(name)) name <- ""
    params <- estimator$params
    near_one <- function(v) is.numeric(v) && length(v) == 1 && !is.na(v) &&
      abs(v - 1) <= 1e-8 + 1e-5
    l1 <- identical(params$penalty, "l1") ||
      grepl("Lasso", name, fixed = TRUE) ||
      (name %in% c("ElasticNet", "LogisticRegression") &&
         near_one(params$l1_ratio))
    threshold <- if (l1) 1e-5 else "mean"
  }
  if (is.numeric(threshold) && length(threshold) == 1 && !is.na(threshold)) {
    return(threshold)
  }
  if (!is.character(threshold) || length(threshold) != 1 || is.na(threshold)) {
    stop("threshold must be a number, \"mean\", \"median\", a multiple such ",
         "as \"1.25*mean\", or NULL", call. = FALSE)
  }
  scale <- 1
  reference <- trimws(threshold)
  if (grepl("*", threshold, fixed = TRUE)) {
    parts <- trimws(strsplit(threshold, "*", fixed = TRUE)[[1]])
    scale <- suppressWarnings(as.numeric(parts[1]))
    reference <- parts[2]
    if (length(parts) != 2 || is.na(scale)) {
      stop("Could not read threshold '", threshold, "'", call. = FALSE)
    }
    if (!reference %in% c("mean", "median")) {
      stop("Unknown reference: ", reference, call. = FALSE)
    }
  }
  if (!reference %in% c("mean", "median")) {
    stop("Expected threshold='mean' or threshold='median' got ", threshold,
         call. = FALSE)
  }
  scale * if (reference == "mean") mean(scores) else stats::median(scores)
}

# RFE and RFECV ----------------------------------------------------------------

#' Recursive feature elimination
#'
#' `RFE` fits a model on all features, drops the least important ones, and
#' repeats on the rest until `n_features_to_select` remain, following
#' `sklearn.feature_selection.RFE`. Importances are the squared coefficients
#' of a linear model (summed over classes or outputs) or a tree model's
#' `feature_importances_`; see [SelectFromModel] for random forests. Ties are
#' broken as in scikit-learn: of equally important features, the first goes
#' first.
#'
#' `RFECV` runs the elimination on each cross-validation training fold, scores
#' every subset size on the held-out fold, and then eliminates on all the data
#' down to the size with the best mean score, as
#' `sklearn.feature_selection.RFECV` does. The smaller size wins a tie.
#'
#' Both also act as the model fitted on the kept features: when `estimator`
#' predicts, so do they, and either can end a [Pipeline].
#'
#' @section Construction:
#' `RFE$new(estimator, n_features_to_select = NULL, step = 1, verbose = 0,
#' importance_getter = "auto")`
#'
#' `RFECV$new(estimator, step = 1, min_features_to_select = 1, cv = NULL,
#' scoring = NULL, verbose = 0, importance_getter = "auto")`
#'
#' * `estimator`: a model with coefficients or feature importances. It is not
#'   modified.
#' * `n_features_to_select`: how many to keep: a whole number, a fraction of the
#'   features strictly between 0 and 1, or `NULL` for half (rounded down). A
#'   whole number 1 means one feature; there is no fraction 1.0 as in
#'   scikit-learn.
#' * `step`: features removed at each round: a whole number, or a fraction
#'   strictly between 0 and 1 of the original number of features (rounded down,
#'   at least 1).
#' * `min_features_to_select`: the smallest subset `RFECV` considers.
#' * `cv`: number of folds (5 when `NULL`; stratified for classifiers), or a
#'   splitter such as [KFold].
#' * `scoring`: as in [cross_val_score()]: `NULL` for accuracy or R squared.
#' * `verbose`: print a line at each fit when above 0.
#' * `importance_getter`: as in [SelectFromModel].
#'
#' @section Methods:
#' `$fit(X, y)`, `$transform(X)`, `$fit_transform(X, y)`, `$get_support(indices
#' = FALSE)`, `$get_feature_names_out()`, `$inverse_transform(X)`,
#' `$set_params(...)` and `$clone()`, as for [VarianceThreshold]; and
#' `$predict(X)`, `$score(X, y)`, `$predict_proba(X)` and
#' `$decision_function(X)` with `estimator_`, where `estimator` has them.
#' `RFECV`'s `$score()` uses `scoring`.
#'
#' @section Fitted attributes:
#' * `estimator_`: the model refitted on the kept features;
#' * `n_features_`, `support_` and `ranking_` (1 for kept features, 2 for the
#'   last removed, and so on);
#' * for `RFECV`, `cv_results_`: a list with scikit-learn's keys:
#'   `mean_test_score`, `std_test_score` (population standard deviation),
#'   `split0_test_score`, ... with one value per subset size, `n_features`
#'   (the sizes, smallest first), and `split0_ranking`, ...,
#'   `split0_support`, ... as matrices with one row per size and one column
#'   per feature;
#' * `n_features_in_`, `feature_names_in_` and, for classifiers, `classes_`.
#'
#' @format NULL
#' @usage NULL
#' @name rfe
#' @examples
#' X <- scale(mtcars[-1])
#' rfe <- RFE$new(LinearRegression$new(), n_features_to_select = 3)
#' rfe$fit(X, mtcars$mpg)
#' rfe$ranking_
#' rfe$score(X, mtcars$mpg)
#'
#' rfecv <- RFECV$new(LogisticRegression$new(), cv = 3)
#' rfecv$fit(iris[1:4], iris$Species)
#' rfecv$n_features_
#' rfecv$cv_results_$mean_test_score
NULL

fs_rfe_step <- function(step, p) {
  if (fs_is_fraction(step)) return(max(1, floor(step * p)))
  if (!is_count(step)) {
    stop("step must be a whole number from 1 or a fraction between 0 and 1",
         call. = FALSE)
  }
  step
}

# Eliminate down to n_select features. `step_score(estimator, features)`, when
# given, scores the model fitted at each step.
fs_rfe_path <- function(X, y, estimator, n_select, step, getter, verbose,
                        step_score = NULL) {
  p <- ncol(X)
  support <- rep(TRUE, p)
  ranking <- rep(1L, p)
  scores <- numeric()
  sizes <- integer()
  supports <- rankings <- list()
  record <- function(model, features) {
    scores[length(scores) + 1] <<- step_score(model, features)
    sizes[length(sizes) + 1] <<- length(features)
    supports[[length(supports) + 1]] <<- support
    rankings[[length(rankings) + 1]] <<- ranking
  }
  fit_on <- function(features) {
    model <- estimator$clone()
    if (verbose > 0) {
      message("Fitting estimator with ", length(features), " features.")
    }
    model$fit(X[, features, drop = FALSE], y)
    model
  }
  while (sum(support) > n_select) {
    features <- which(support)
    model <- fit_on(features)
    if (!is.null(step_score)) record(model, features)
    importances <- fs_importances(model, getter, length(features), "square")
    ranks <- order(importances, method = "radix")
    drop <- min(step, sum(support) - n_select)
    support[features[ranks][seq_len(drop)]] <- FALSE
    ranking[!support] <- ranking[!support] + 1L
  }
  features <- which(support)
  model <- fit_on(features)
  if (!is.null(step_score)) record(model, features)
  list(estimator = model, support = support, ranking = ranking,
       scores = scores, sizes = sizes, supports = supports,
       rankings = rankings)
}

fs_rfe_check <- function(X, params) {
  if (ncol(X) < 2) {
    stop("Feature elimination needs at least 2 features", call. = FALSE)
  }
  if (!is.numeric(params$verbose) || length(params$verbose) != 1) {
    stop("verbose must be a number", call. = FALSE)
  }
}

fs_rfe_result <- function(path, X) {
  names <- colnames(X)
  list(estimator_ = path$estimator, n_features_ = sum(path$support),
       support_ = stats::setNames(path$support, names),
       ranking_ = stats::setNames(path$ranking, names),
       classes_ = path$estimator$classes_)[c(rep(TRUE, 4),
                                             !is.null(path$estimator$classes_))]
}

# The model methods of RFE and RFECV, through the fitted estimator_
fs_rfe_methods <- function(obj, check, scorer = NULL) {
  fs_selector_methods(obj)
  rm("classifier", envir = obj)
  makeActiveBinding("classifier", function() {
    isTRUE(obj$params$estimator$classifier)
  }, obj)
  reduce <- function(X) {
    X <- check(X)
    X[, which(obj$support_), drop = FALSE]
  }
  delegate <- function(method) {
    force(method)
    function(X) {
      f <- obj$estimator_[[method]]
      if (!is.function(f)) {
        stop("The estimator has no ", method, "()", call. = FALSE)
      }
      f(reduce(X))
    }
  }
  for (method in c("predict", "predict_proba", "predict_log_proba",
                   "decision_function")) {
    if (is.function(obj$params$estimator[[method]])) {
      obj[[method]] <- delegate(method)
    }
  }
  obj$score <- function(X, y) {
    if (is.null(scorer)) return(obj$estimator_$score(reduce(X), y))
    make_scorer(scorer())(obj$estimator_, reduce(X), y)
  }
}

#' @rdname rfe
#' @format NULL
#' @usage NULL
#' @export
RFE <- list(new = function(estimator, n_features_to_select = NULL, step = 1,
                           verbose = 0, importance_getter = "auto") {
  fs_check_estimator(estimator)
  new_estimator(
    "RFE", "transformer",
    list(estimator = estimator, n_features_to_select = n_features_to_select,
         step = step, verbose = verbose, importance_getter = importance_getter),
    input = raw_features,
    fit = function(X, y, params) {
      fs_check_y(X, y, "RFE")
      fs_rfe_check(X, params)
      p <- ncol(X)
      n <- params$n_features_to_select
      if (is.null(n)) {
        n <- p %/% 2
      } else if (fs_is_fraction(n)) {
        n <- floor(p * n)
      } else if (is_count(n)) {
        if (n > p) {
          warning("Found n_features_to_select=", n, " > n_features=", p,
                  ". There will be no feature selection and all features ",
                  "will be kept.", call. = FALSE)
        }
      } else {
        stop("n_features_to_select must be NULL, a whole number from 1 or a ",
             "fraction between 0 and 1", call. = FALSE)
      }
      path <- fs_rfe_path(X, y, params$estimator, n,
                          fs_rfe_step(params$step, p),
                          params$importance_getter, params$verbose)
      fs_rfe_result(path, X)
    },
    transform = function(self, X) fs_select_columns(X, self$support_),
    extra = function(obj, check) fs_rfe_methods(obj, check)
  )
})

# Sum (or mean) over the rows of a matrix, adding row by row as NumPy does
fs_row_sum <- function(m) {
  Reduce(`+`, lapply(seq_len(nrow(m)), function(i) m[i, ]))
}

#' @rdname rfe
#' @format NULL
#' @usage NULL
#' @export
RFECV <- list(new = function(estimator, step = 1, min_features_to_select = 1,
                             cv = NULL, scoring = NULL, verbose = 0,
                             importance_getter = "auto") {
  fs_check_estimator(estimator)
  new_estimator(
    "RFECV", "transformer",
    list(estimator = estimator, step = step,
         min_features_to_select = min_features_to_select, cv = cv,
         scoring = scoring, verbose = verbose,
         importance_getter = importance_getter),
    input = raw_features,
    fit = function(X, y, params) {
      fs_check_y(X, y, "RFECV")
      fs_rfe_check(X, params)
      p <- ncol(X)
      smallest <- params$min_features_to_select
      if (!is_count(smallest)) {
        stop("min_features_to_select must be a whole number from 1",
             call. = FALSE)
      }
      if (smallest > p) {
        warning("Found min_features_to_select=", smallest, " > n_features=",
                p, ". There will be no feature selection and all features ",
                "will be kept.", call. = FALSE)
      }
      step <- fs_rfe_step(params$step, p)
      estimator <- params$estimator
      score <- make_scorer(params$scoring)
      cv <- if (is.null(params$cv)) 5 else params$cv
      folds <- make_folds(cv, isTRUE(estimator$classifier), X, y)
      paths <- lapply(folds, function(fold) {
        X_test <- X[fold$test, , drop = FALSE]
        y_test <- y[fold$test]
        fs_rfe_path(X[fold$train, , drop = FALSE], y[fold$train], estimator,
                    min(smallest, p), step, params$importance_getter,
                    params$verbose, function(model, features) {
                      score(model, X_test[, features, drop = FALSE], y_test)
                    })
      })
      sizes <- rev(paths[[1]]$sizes)
      scores <- do.call(rbind, lapply(paths, function(path) rev(path$scores)))
      best <- sizes[which.max(fs_row_sum(scores))]
      path <- fs_rfe_path(X, y, estimator, best, step,
                          params$importance_getter, params$verbose)
      k <- length(folds)
      mean_score <- fs_row_sum(scores) / k
      results <- list(
        mean_test_score = mean_score,
        std_test_score = sqrt(fs_row_sum(sweep(scores, 2, mean_score)^2) / k))
      folds_named <- function(suffix, values) {
        stats::setNames(values, paste0("split", seq_len(k) - 1, suffix))
      }
      results <- c(
        results,
        folds_named("_test_score", lapply(seq_len(k), function(i) scores[i, ])),
        folds_named("_ranking", lapply(paths, function(path) {
          m <- do.call(rbind, rev(path$rankings))
          colnames(m) <- colnames(X)
          m
        })),
        folds_named("_support", lapply(paths, function(path) {
          m <- do.call(rbind, rev(path$supports))
          colnames(m) <- colnames(X)
          m
        })),
        list(n_features = sizes))
      c(fs_rfe_result(path, X), list(cv_results_ = results))
    },
    transform = function(self, X) fs_select_columns(X, self$support_),
    extra = function(obj, check) {
      fs_rfe_methods(obj, check, function() obj$params$scoring)
    }
  )
})

# SequentialFeatureSelector ----------------------------------------------------

#' Sequential feature selection
#'
#' Greedy forward or backward selection by cross-validated score, following
#' `sklearn.feature_selection.SequentialFeatureSelector`. Forward selection
#' starts with no features and at each round adds the one whose addition
#' scores best; backward selection starts with all features and removes the
#' one whose removal scores best. Unlike [RFE], it needs no coefficients or
#' importances, only a model that can be scored, so it is slower: each round
#' fits one model per remaining feature and fold.
#'
#' The same folds are used for every candidate. Of candidates with equal mean
#' scores, the first feature wins, as in scikit-learn.
#'
#' @section Construction:
#' `SequentialFeatureSelector$new(estimator, n_features_to_select = "auto",
#' tol = NULL, direction = "forward", scoring = NULL, cv = 5)`
#'
#' * `estimator`: a classifier, regressor or [Pipeline]. It is not modified.
#' * `n_features_to_select`: `"auto"`, a whole number smaller than the number
#'   of features, or a fraction strictly between 0 and 1 of them (rounded
#'   down). `"auto"` selects half the features (rounded down) when `tol` is
#'   `NULL`; with `tol`, it goes on while the score improves by at least `tol`.
#'   A whole number 1 means one feature.
#' * `tol`: with `n_features_to_select = "auto"`, the smallest improvement of
#'   the mean score that is worth another feature. It must be positive for
#'   forward selection; in backward selection it may be negative, to remove
#'   features at a small cost in score.
#' * `direction`: `"forward"` or `"backward"`.
#' * `scoring`: as in [cross_val_score()].
#' * `cv`: number of folds (stratified for classifiers), or a splitter such as
#'   [KFold].
#'
#' @section Methods:
#' `$fit(X, y)`, `$transform(X)`, `$fit_transform(X, y)`, `$get_support(indices
#' = FALSE)`, `$get_feature_names_out()`, `$inverse_transform(X)`,
#' `$set_params(...)` and `$clone()`, as for [VarianceThreshold].
#'
#' @section Fitted attributes:
#' `n_features_to_select_`, `support_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' sfs <- SequentialFeatureSelector$new(LinearRegression$new(),
#'                                      n_features_to_select = 2, cv = 4)
#' sfs$fit(mtcars[-1], mtcars$mpg)$get_feature_names_out()
SequentialFeatureSelector <- list(new = function(estimator,
                                                 n_features_to_select = "auto",
                                                 tol = NULL,
                                                 direction = "forward",
                                                 scoring = NULL, cv = 5) {
  fs_check_estimator(estimator)
  new_estimator(
    "SequentialFeatureSelector", "transformer",
    list(estimator = estimator, n_features_to_select = n_features_to_select,
         tol = tol, direction = direction, scoring = scoring, cv = cv),
    input = raw_features,
    fit = function(X, y, params) {
      fs_check_y(X, y, "SequentialFeatureSelector")
      p <- ncol(X)
      if (p < 2) {
        stop("Sequential selection needs at least 2 features", call. = FALSE)
      }
      direction <- params$direction
      if (!is.character(direction) || length(direction) != 1 ||
          !direction %in% c("forward", "backward")) {
        stop("direction must be \"forward\" or \"backward\"", call. = FALSE)
      }
      tol <- params$tol
      if (!is.null(tol) && !(is.numeric(tol) && length(tol) == 1 &&
                             is.finite(tol))) {
        stop("tol must be a number or NULL", call. = FALSE)
      }
      wanted <- params$n_features_to_select
      auto <- identical(wanted, "auto")
      if (auto) {
        n <- if (is.null(tol)) p %/% 2 else p - 1
      } else if (fs_is_fraction(wanted)) {
        n <- floor(p * wanted)
      } else if (is_count(wanted)) {
        if (wanted >= p) {
          stop("n_features_to_select must be < n_features.", call. = FALSE)
        }
        n <- wanted
      } else {
        stop("n_features_to_select must be \"auto\", a whole number from 1 or ",
             "a fraction between 0 and 1", call. = FALSE)
      }
      if (!is.null(tol) && tol < 0 && direction == "forward") {
        stop("tol must be strictly positive when doing forward selection",
             call. = FALSE)
      }
      estimator <- params$estimator
      folds <- make_folds(params$cv, isTRUE(estimator$classifier), X, y)
      score <- make_scorer(params$scoring)
      cv_score <- function(mask) {
        Xm <- X[, mask, drop = FALSE]
        scores <- vapply(folds, function(fold) {
          fit_and_score(estimator$clone(), Xm, y, fold, score)
        }, 0)
        Reduce(`+`, scores) / length(scores)    # NumPy's order of addition
      }
      current <- rep(FALSE, p)
      rounds <- if (auto || direction == "forward") n else p - n
      old <- -Inf
      for (round in seq_len(rounds)) {
        candidates <- which(!current)
        scores <- vapply(candidates, function(j) {
          mask <- current
          mask[j] <- TRUE
          cv_score(if (direction == "backward") !mask else mask)
        }, 0)
        best <- which.max(scores)
        if (auto && !is.null(tol) && scores[best] - old < tol) break
        old <- scores[best]
        current[candidates[best]] <- TRUE
      }
      if (direction == "backward") current <- !current
      list(support_ = stats::setNames(current, colnames(X)),
           n_features_to_select_ = sum(current))
    },
    transform = function(self, X) fs_select_columns(X, self$support_),
    extra = function(obj, check) fs_selector_methods(obj)
  )
})
