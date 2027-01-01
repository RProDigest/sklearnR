#' Split data into training and test sets
#'
#' Shuffles the rows and holds some out. With the same `random_state` and
#' `test_size`, the rows and their order are identical to
#' `sklearn.model_selection.train_test_split()` in Python.
#'
#' @param X Matrix or data frame of features. Missing values and text columns are
#'   allowed as long as the estimator, or the first steps of a pipeline, handle
#'   them.
#' @param y Target vector with one value per row.
#' @param test_size A fraction between 0 and 1, rounded up to whole rows, or a
#'   whole number of rows from 1 up.
#' @param random_state Optional seed from 0 to 2^32 - 1. When `NULL`, R's own
#'   random stream is used, so [set.seed()] applies.
#' @return A list with `X_train`, `X_test`, `y_train` and `y_test`. Data frames
#'   stay data frames.
#' @export
#' @examples
#' d <- train_test_split(iris[, 1:4], iris$Species, test_size = 0.2,
#'                       random_state = 42)
#' dim(d$X_test)
train_test_split <- function(X, y, test_size = 0.25, random_state = NULL) {
  X <- as_rows(X)
  check_target(X, y)
  n <- nrow(X)
  fraction <- is.numeric(test_size) && length(test_size) == 1 &&
    !is.na(test_size) && test_size > 0 && test_size < 1
  if (!fraction && !is_count(test_size)) {
    stop("test_size must be a fraction between 0 and 1 or a whole number",
         call. = FALSE)
  }
  k <- if (fraction) ceiling(test_size * n) else test_size
  if (k >= n) stop("test_size leaves no training rows", call. = FALSE)
  rows <- make_shuffler(random_state)(seq_len(n))
  test <- rows[seq_len(k)]
  train <- rows[-seq_len(k)]
  list(X_train = X[train, , drop = FALSE], X_test = X[test, , drop = FALSE],
       y_train = y[train], y_test = y[test])
}

#' Cross-validation splitters
#'
#' `KFold` cuts the rows into consecutive folds. `StratifiedKFold` also keeps
#' the class proportions of `y` in every fold. `GroupKFold` keeps rows of the
#' same group, such as a site or a patient, in the same fold, with folds of
#' similar size. `TimeSeriesSplit` always trains on earlier rows than it tests
#' on. Folds are identical to those of the same classes in
#' `sklearn.model_selection`, including shuffled folds for a given
#' `random_state`.
#'
#' @section Construction:
#' `KFold$new(n_splits = 5, shuffle = FALSE, random_state = NULL)`
#'
#' `StratifiedKFold$new(n_splits = 5, shuffle = FALSE, random_state = NULL)`
#'
#' `GroupKFold$new(n_splits = 5, shuffle = FALSE, random_state = NULL)`
#'
#' `TimeSeriesSplit$new(n_splits = 5, max_train_size = NULL, test_size = NULL,
#' gap = 0)`
#'
#' * `n_splits`: number of folds, at least 2.
#' * `shuffle`: whether to shuffle before splitting. Shuffle when rows are
#'   sorted; do not when they are ordered in time.
#' * `random_state`: optional seed, only allowed with `shuffle = TRUE`.
#' * `max_train_size`: most rows in a training set; the latest are kept.
#' * `test_size`: rows in each test set. The default is
#'   `n %/% (n_splits + 1)`.
#' * `gap`: rows left out between a training set and its test set.
#'
#' @section Methods:
#' `$split(X, y = NULL, groups = NULL)` returns a list with one element per
#' fold, each a list of `train` and `test` row numbers. `groups` gives the group
#' of each row; only `GroupKFold` uses it. Rows must be in time order for
#' `TimeSeriesSplit`.
#'
#' @format NULL
#' @usage NULL
#' @name splitters
#' @examples
#' folds <- KFold$new(n_splits = 3)$split(mtcars)
#' folds[[1]]$test
#'
#' cv <- StratifiedKFold$new(5, shuffle = TRUE, random_state = 42)
#' cross_val_score(LogisticRegression$new(), iris[, 1:4], iris$Species, cv = cv)
#'
#' # whole plants are held out, not single measurements of a plant
#' cross_val_score(LinearRegression$new(), CO2["conc"], CO2$uptake,
#'                 cv = GroupKFold$new(4), groups = CO2$Plant)
#'
#' TimeSeriesSplit$new(3)$split(matrix(1:8))[[1]]
NULL

#' @rdname splitters
#' @format NULL
#' @usage NULL
#' @export
KFold <- list(new = function(n_splits = 5, shuffle = FALSE,
                             random_state = NULL) {
  new_splitter(n_splits, shuffle, random_state, function(X, y, groups) {
    n <- nrow(X)
    if (n_splits > n) stop("n_splits exceeds the number of rows", call. = FALSE)
    rows <- seq_len(n)
    if (shuffle) rows <- make_shuffler(random_state)(rows)
    sizes <- n %/% n_splits + (seq_len(n_splits) <= n %% n_splits)
    fold <- integer(n)
    fold[rows] <- rep(seq_len(n_splits), sizes)
    fold
  })
})

#' @rdname splitters
#' @format NULL
#' @usage NULL
#' @export
StratifiedKFold <- list(new = function(n_splits = 5, shuffle = FALSE,
                                       random_state = NULL) {
  new_splitter(n_splits, shuffle, random_state, function(X, y, groups) {
    check_target(X, y)
    code <- match(y, unique(y))      # classes in order of first appearance
    counts <- tabulate(code)
    if (all(counts < n_splits)) {
      stop("n_splits exceeds the size of every class", call. = FALSE)
    }
    if (any(counts < n_splits)) {
      warning("The smallest class has only ", min(counts),
              " rows, fewer than n_splits = ", n_splits, call. = FALSE)
    }
    # deal the sorted classes out round robin to get each fold's class counts
    dealt <- table(rep_len(seq_len(n_splits), length(code)),
                   factor(sort(code), seq_along(counts)))
    shuffle_with <- if (shuffle) make_shuffler(random_state) else identity
    fold <- integer(length(code))
    for (k in seq_along(counts)) {
      fold[code == k] <- shuffle_with(rep(seq_len(n_splits), dealt[, k]))
    }
    fold
  })
})

#' @rdname splitters
#' @format NULL
#' @usage NULL
#' @export
GroupKFold <- list(new = function(n_splits = 5, shuffle = FALSE,
                                  random_state = NULL) {
  new_splitter(n_splits, shuffle, random_state, function(X, y, groups) {
    if (is.null(groups)) stop("GroupKFold needs groups", call. = FALSE)
    if (!is.atomic(groups) || length(groups) != nrow(X) || anyNA(groups)) {
      stop("Expected one complete group per row", call. = FALSE)
    }
    labels <- class_labels(groups)
    code <- match(as.character(groups), as.character(labels))
    k <- length(labels)
    if (n_splits > k) {
      stop("n_splits exceeds the number of groups", call. = FALSE)
    }
    fold <- integer(k)
    if (shuffle) {
      sizes <- k %/% n_splits + (seq_len(n_splits) <= k %% n_splits)
      fold[make_shuffler(random_state)(seq_len(k))] <-
        rep(seq_len(n_splits), sizes)
    } else {
      # the largest remaining group goes to the lightest fold
      size <- tabulate(code, k)
      weight <- numeric(n_splits)
      for (g in rev(order(size))) {
        lightest <- which.min(weight)
        weight[lightest] <- weight[lightest] + size[g]
        fold[g] <- lightest
      }
    }
    fold[code]
  })
})

#' @rdname splitters
#' @format NULL
#' @usage NULL
#' @export
TimeSeriesSplit <- list(new = function(n_splits = 5, max_train_size = NULL,
                                       test_size = NULL, gap = 0) {
  if (!is_count(n_splits) || n_splits < 2) {
    stop("n_splits must be a whole number of at least 2", call. = FALSE)
  }
  if (!is.null(max_train_size) && !is_count(max_train_size)) {
    stop("max_train_size must be NULL or a whole number of rows", call. = FALSE)
  }
  if (!is.null(test_size) && !is_count(test_size)) {
    stop("test_size must be NULL or a whole number of rows", call. = FALSE)
  }
  if (!identical(as.numeric(gap), 0) && !is_count(gap)) {
    stop("gap must be a whole number of rows", call. = FALSE)
  }
  list(split = function(X, y = NULL, groups = NULL) {
    n <- nrow(as_rows(X))
    if (n_splits + 1 > n) {
      stop("n_splits needs at least ", n_splits + 1, " rows", call. = FALSE)
    }
    size <- test_size %||% (n %/% (n_splits + 1))
    if (n - gap - size * n_splits <= 0) {
      stop("Too many splits for ", n, " rows with test_size = ", size,
           " and gap = ", gap, call. = FALSE)
    }
    lapply(seq_len(n_splits), function(i) {
      before <- n - (n_splits - i + 1) * size      # rows ahead of the test set
      last <- before - gap
      first <- max(1, last - (max_train_size %||% last) + 1)
      list(train = as.integer(first:last),
           test = as.integer(before + seq_len(size)))
    })
  })
})

new_splitter <- function(n_splits, shuffle, random_state, assign_folds) {
  if (!is_count(n_splits) || n_splits < 2) {
    stop("n_splits must be a whole number of at least 2", call. = FALSE)
  }
  stopifnot(is_flag(shuffle))
  if (!shuffle && !is.null(random_state)) {
    stop("random_state has no effect without shuffle = TRUE", call. = FALSE)
  }
  list(split = function(X, y = NULL, groups = NULL) {
    fold <- assign_folds(as_rows(X), y, groups)
    lapply(seq_len(n_splits), function(i) {
      list(train = which(fold != i), test = which(fold == i))
    })
  })
}

#' Score a model by cross-validation
#'
#' Fits a fresh clone of the estimator on each training fold and scores it on
#' the matching held-out fold, as
#' `sklearn.model_selection.cross_val_score()` does.
#'
#' A whole-number `cv` uses unshuffled [StratifiedKFold] for classifiers and
#' unshuffled [KFold] for regressors. If your rows are sorted, pass a splitter
#' with `shuffle = TRUE` instead.
#'
#' @param estimator A classifier, regressor or [Pipeline]. It is not modified.
#' @inheritParams train_test_split
#' @param cv Number of folds, or a splitter such as
#'   `KFold$new(5, shuffle = TRUE, random_state = 42)`.
#' @param scoring How to score. `NULL` uses the estimator's own `$score()`:
#'   accuracy for classifiers, R squared for regressors. Otherwise one of
#'   `"accuracy"`, `"balanced_accuracy"`, `"f1_macro"`, `"roc_auc"`,
#'   `"roc_auc_ovr"`, `"roc_auc_ovr_weighted"`, `"roc_auc_ovo"`,
#'   `"roc_auc_ovo_weighted"`, `"r2"`, `"neg_mean_squared_error"` and
#'   `"neg_root_mean_squared_error"`, or a function of `(estimator, X, y)` that
#'   returns one number, where larger is better. `"roc_auc"` is for two
#'   classes; the others are averages over more (see [roc_auc_score()]).
#' @param n_jobs Number of processes for the fold fits, as in
#'   [GridSearchCV]: `NULL` or 1 fits here, `-1` uses every core.
#' @param groups Optional group of each row, for `cv = GroupKFold$new()`.
#' @return A numeric vector with one score per fold.
#' @export
#' @examples
#' cross_val_score(LogisticRegression$new(), iris[, 1:4], iris$Species)
#'
#' cv <- KFold$new(4, shuffle = TRUE, random_state = 7)
#' cross_val_score(LinearRegression$new(), mtcars[c("wt", "hp")], mtcars$mpg,
#'                 cv = cv)
cross_val_score <- function(estimator, X, y, cv = 5, scoring = NULL,
                            n_jobs = NULL, groups = NULL) {
  X <- as_rows(X)
  check_target(X, y)
  score <- make_scorer(scoring)
  folds <- make_folds(cv, estimator$classifier, X, y, groups)
  scores <- run_jobs(folds, function(fold) {
    fit_and_score(estimator$clone(), X, y, fold, score)
  }, n_jobs)
  vapply(scores, function(s) as.numeric(s), numeric(1))
}

#' Cross-validate with several metrics and timings
#'
#' Like [cross_val_score()], but can score several metrics on the same fits,
#' reports times, and can carry on when a fit fails. Follows
#' `sklearn.model_selection.cross_validate()`.
#'
#' @inheritParams cross_val_score
#' @param scoring As in [cross_val_score()], which gives one column
#'   `test_score`; or several of those names, or a named list of names and
#'   functions, which gives one column `test_<name>` each.
#' @param return_train_score Whether to add the scores on the training folds,
#'   in `train_` columns.
#' @param return_estimator Whether to add the fitted models, in a list column
#'   `estimator`.
#' @param return_indices Whether to add the row numbers of each fold, in list
#'   columns `train_indices` and `test_indices`.
#' @param error_score Score given, with a warning, when fitting or scoring
#'   fails. Use `"raise"` to stop instead. If every fit fails, that is always
#'   an error.
#' @return A data frame with one row per fold: `fit_time` and `score_time` in
#'   seconds, and the scores.
#' @export
#' @examples
#' cross_validate(LogisticRegression$new(), iris[1:4], iris$Species,
#'                scoring = c("accuracy", "roc_auc_ovr"))
#'
#' rmse <- function(model, X, y) sqrt(mean_squared_error(y, model$predict(X)))
#' cross_validate(LinearRegression$new(), mtcars[c("wt", "hp")], mtcars$mpg,
#'                scoring = list(r2 = "r2", rmse = rmse),
#'                return_train_score = TRUE)
cross_validate <- function(estimator, X, y, groups = NULL, scoring = NULL,
                           cv = 5, n_jobs = NULL,
                           return_train_score = FALSE,
                           return_estimator = FALSE, return_indices = FALSE,
                           error_score = NA) {
  X <- as_rows(X)
  check_target(X, y)
  stopifnot(is_flag(return_train_score), is_flag(return_estimator),
            is_flag(return_indices))
  raise <- check_error_score(error_score)
  scorers <- make_scorers(scoring)
  folds <- make_folds(cv, estimator$classifier, X, y, groups)
  now <- function() proc.time()[["elapsed"]]
  failed <- as.numeric(if (raise) NA else error_score)
  attempt <- function(run) {
    if (raise) return(list(value = run(), error = NULL))
    tryCatch(list(value = run(), error = NULL), error = function(e) {
      list(value = NULL, error = conditionMessage(e))
    })
  }
  one_fold <- function(fold) {
    model <- estimator$clone()
    start <- now()
    fit <- attempt(function() {
      model$fit(X[fold$train, , drop = FALSE], y[fold$train])
      TRUE
    })
    fit_time <- now() - start
    score_on <- function(rows) {
      lapply(scorers, function(score) {
        if (!is.null(fit$error)) return(list(value = failed, error = NULL))
        out <- attempt(function() {
          s <- score(model, X[rows, , drop = FALSE], y[rows])
          if (!is.numeric(s) || length(s) != 1) {
            stop("scoring must return one number", call. = FALSE)
          }
          as.numeric(s)
        })
        if (is.null(out$value)) out$value <- failed
        out
      })
    }
    start <- now()
    test <- score_on(fold$test)
    score_time <- now() - start
    list(fit_error = fit$error, fit_time = fit_time, score_time = score_time,
         test = test, train = if (return_train_score) score_on(fold$train),
         model = if (return_estimator && is.null(fit$error)) model)
  }
  results <- run_jobs(folds, one_fold, n_jobs)
  report <- function(errors, what) {
    if (length(errors)) {
      warning(length(errors), " of ", length(results) * what$times, " ",
              what$name, " failed and were scored ", error_score,
              ". The first error was: ", errors[[1]], call. = FALSE)
    }
  }
  bad_fits <- unlist(lapply(results, `[[`, "fit_error"))
  if (length(bad_fits) == length(results)) {
    stop("Every fit failed. The first error was: ", bad_fits[[1]],
         call. = FALSE)
  }
  report(bad_fits, list(name = "fits", times = 1))
  report(unlist(lapply(results, function(r) lapply(r$test, `[[`, "error"))),
         list(name = "scores", times = length(scorers)))
  column <- function(name) vapply(results, `[[`, numeric(1), name)
  out <- data.frame(fit_time = column("fit_time"),
                    score_time = column("score_time"))
  for (set in c("test", if (return_train_score) "train")) {
    for (name in names(scorers)) {
      out[[paste0(set, "_", name)]] <- vapply(results, function(r) {
        r[[set]][[name]]$value
      }, numeric(1))
    }
  }
  if (return_estimator) out$estimator <- lapply(results, `[[`, "model")
  if (return_indices) {
    out$train_indices <- lapply(folds, `[[`, "train")
    out$test_indices <- lapply(folds, `[[`, "test")
  }
  out
}

# TRUE for "raise"; otherwise error_score must be a number or NA
check_error_score <- function(error_score) {
  raise <- identical(error_score, "raise")
  if (!raise && !(length(error_score) == 1 &&
                  (is.na(error_score) || is.numeric(error_score)))) {
    stop("error_score must be a number, NA or \"raise\"", call. = FALSE)
  }
  raise
}

# A named list of scorers: one called "score", or one per requested metric
make_scorers <- function(scoring) {
  if (is.null(scoring) || is.function(scoring) ||
      (is.character(scoring) && length(scoring) == 1 &&
       is.null(names(scoring)))) {
    return(list(score = make_scorer(scoring)))
  }
  if (!(is.character(scoring) || is.list(scoring)) || !length(scoring)) {
    stop("scoring must be NULL, a function, metric names or a named list",
         call. = FALSE)
  }
  given <- names(scoring) %||% character(length(scoring))
  scoring <- as.list(scoring)
  for (i in which(!nzchar(given))) {
    if (!is.character(scoring[[i]])) {
      stop("Name every function in scoring", call. = FALSE)
    }
    given[i] <- scoring[[i]]
  }
  if (anyDuplicated(given)) {
    stop("Names in scoring must be unique", call. = FALSE)
  }
  stats::setNames(lapply(scoring, make_scorer), given)
}

make_folds <- function(cv, classifier, X, y, groups = NULL) {
  if (is.numeric(cv)) {
    cv <- if (classifier) StratifiedKFold$new(cv) else KFold$new(cv)
  }
  if (!is.list(cv) || !is.function(cv$split)) {
    stop("cv must be a number of folds or a splitter", call. = FALSE)
  }
  # a splitter written by hand may not know about groups
  if (is.null(groups)) cv$split(X, y) else cv$split(X, y, groups)
}

fit_and_score <- function(model, X, y, fold, score) {
  model$fit(X[fold$train, , drop = FALSE], y[fold$train])
  score(model, X[fold$test, , drop = FALSE], y[fold$test])
}

make_scorer <- function(scoring) {
  if (is.null(scoring)) return(function(model, X, y) model$score(X, y))
  if (is.function(scoring)) return(scoring)
  auc <- list(
    roc_auc = list("raise", "macro"),
    roc_auc_ovr = list("ovr", "macro"),
    roc_auc_ovr_weighted = list("ovr", "weighted"),
    roc_auc_ovo = list("ovo", "macro"),
    roc_auc_ovo_weighted = list("ovo", "weighted")
  )
  metrics <- list(
    accuracy = accuracy_score,
    balanced_accuracy = balanced_accuracy_score,
    f1_macro = function(y, p) mean(classification_report(y, p)$f1),
    r2 = r2_score,
    neg_mean_squared_error = function(y, p) -mean_squared_error(y, p),
    neg_root_mean_squared_error = function(y, p) -sqrt(mean_squared_error(y, p))
  )
  if (!is.character(scoring) || length(scoring) != 1 ||
      !scoring %in% c(names(metrics), names(auc))) {
    stop("scoring must be NULL, a function or one of: ",
         paste(c(names(metrics), names(auc)), collapse = ", "), call. = FALSE)
  }
  if (scoring %in% names(auc)) {
    how <- auc[[scoring]]
    return(function(model, X, y) {
      roc_auc_score(y, auc_scores(model, X, scoring == "roc_auc"),
                    average = how[[2]], multi_class = how[[1]])
    })
  }
  metric <- metrics[[scoring]]
  function(model, X, y) metric(y, model$predict(X))
}

# What roc_auc_score() needs from a model. As in scikit-learn, "roc_auc" uses
# decision scores if there are any; the multiclass averages need probabilities.
auc_scores <- function(model, X, binary) {
  if (binary && is.function(model$decision_function)) {
    return(model$decision_function(X))
  }
  if (!is.function(model$predict_proba)) {
    stop("This scoring needs a model with $predict_proba()",
         if (binary) " or $decision_function()", call. = FALSE)
  }
  p <- model$predict_proba(X)
  if (ncol(p) == 2) p[, 2] else p
}
