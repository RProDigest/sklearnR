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
#' the class proportions of `y` in every fold. Folds are identical to those of
#' the same classes in `sklearn.model_selection`, including shuffled folds for a
#' given `random_state`.
#'
#' @section Construction:
#' `KFold$new(n_splits = 5, shuffle = FALSE, random_state = NULL)`
#'
#' `StratifiedKFold$new(n_splits = 5, shuffle = FALSE, random_state = NULL)`
#'
#' * `n_splits`: number of folds, at least 2.
#' * `shuffle`: whether to shuffle before splitting. Shuffle when rows are
#'   sorted; do not when they are ordered in time.
#' * `random_state`: optional seed, only allowed with `shuffle = TRUE`.
#'
#' @section Methods:
#' `$split(X, y)` returns a list with one element per fold, each a list of
#' `train` and `test` row numbers. `KFold` ignores `y`.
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
NULL

#' @rdname splitters
#' @format NULL
#' @usage NULL
#' @export
KFold <- list(new = function(n_splits = 5, shuffle = FALSE,
                             random_state = NULL) {
  new_splitter(n_splits, shuffle, random_state, function(X, y) {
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
  new_splitter(n_splits, shuffle, random_state, function(X, y) {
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

new_splitter <- function(n_splits, shuffle, random_state, assign_folds) {
  if (!is_count(n_splits) || n_splits < 2) {
    stop("n_splits must be a whole number of at least 2", call. = FALSE)
  }
  stopifnot(is_flag(shuffle))
  if (!shuffle && !is.null(random_state)) {
    stop("random_state has no effect without shuffle = TRUE", call. = FALSE)
  }
  list(split = function(X, y = NULL) {
    fold <- assign_folds(as_rows(X), y)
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
#'   `"accuracy"`, `"f1_macro"`, `"r2"`, `"neg_mean_squared_error"` and
#'   `"neg_root_mean_squared_error"`, or a function of `(estimator, X, y)` that
#'   returns one number, where larger is better.
#' @param n_jobs Number of processes for the fold fits, as in
#'   [GridSearchCV]: `NULL` or 1 fits here, `-1` uses every core.
#' @return A numeric vector with one score per fold.
#' @export
#' @examples
#' cross_val_score(LogisticRegression$new(), iris[, 1:4], iris$Species)
#'
#' cv <- KFold$new(4, shuffle = TRUE, random_state = 7)
#' cross_val_score(LinearRegression$new(), mtcars[c("wt", "hp")], mtcars$mpg,
#'                 cv = cv)
cross_val_score <- function(estimator, X, y, cv = 5, scoring = NULL,
                            n_jobs = NULL) {
  X <- as_rows(X)
  check_target(X, y)
  score <- make_scorer(scoring)
  scores <- run_jobs(make_folds(cv, estimator$classifier, X, y), function(fold) {
    fit_and_score(estimator$clone(), X, y, fold, score)
  }, n_jobs)
  vapply(scores, function(s) as.numeric(s), numeric(1))
}

make_folds <- function(cv, classifier, X, y) {
  if (is.numeric(cv)) {
    cv <- if (classifier) StratifiedKFold$new(cv) else KFold$new(cv)
  }
  if (!is.list(cv) || !is.function(cv$split)) {
    stop("cv must be a number of folds or a splitter", call. = FALSE)
  }
  cv$split(X, y)
}

fit_and_score <- function(model, X, y, fold, score) {
  model$fit(X[fold$train, , drop = FALSE], y[fold$train])
  score(model, X[fold$test, , drop = FALSE], y[fold$test])
}

make_scorer <- function(scoring) {
  if (is.null(scoring)) return(function(model, X, y) model$score(X, y))
  if (is.function(scoring)) return(scoring)
  metrics <- list(
    accuracy = accuracy_score,
    f1_macro = function(y, p) mean(classification_report(y, p)$f1),
    r2 = r2_score,
    neg_mean_squared_error = function(y, p) -mean_squared_error(y, p),
    neg_root_mean_squared_error = function(y, p) -sqrt(mean_squared_error(y, p))
  )
  if (!is.character(scoring) || length(scoring) != 1 ||
      !scoring %in% names(metrics)) {
    stop("scoring must be NULL, a function or one of: ",
         paste(names(metrics), collapse = ", "), call. = FALSE)
  }
  metric <- metrics[[scoring]]
  function(model, X, y) metric(y, model$predict(X))
}
