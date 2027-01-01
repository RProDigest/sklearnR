#' Baselines that ignore the features
#'
#' `DummyClassifier` and `DummyRegressor` learn only from the target, following
#' `sklearn.dummy`. Score one next to your models: a model that does not beat
#' it has learnt nothing useful from the features.
#'
#' @section Construction:
#' `DummyClassifier$new(strategy = "prior", random_state = NULL,
#' constant = NULL)`
#'
#' `DummyRegressor$new(strategy = "mean", constant = NULL, quantile = NULL)`
#'
#' * `strategy` for the classifier: `"prior"` and `"most_frequent"` predict the
#'   commonest class, with the class shares or 0 and 1 as probabilities;
#'   `"stratified"` draws classes at random by their shares; `"uniform"` draws
#'   them with equal chances; `"constant"` always predicts `constant`.
#' * `strategy` for the regressor: the `"mean"`, the `"median"` or a
#'   `"quantile"` of the training target, or a `"constant"`.
#' * `constant`: the class or value for `strategy = "constant"`, one per output.
#'   A class must occur in the training target.
#' * `quantile`: a number from 0 to 1 for `strategy = "quantile"`.
#' * `random_state`: optional seed for the random strategies. R's random
#'   numbers differ from Python's, so those agree only on average.
#'
#' @section Methods:
#' `$fit(X, y, sample_weight = NULL)`, `$predict(X)`,
#' `$score(X, y, sample_weight = NULL)`, `$set_params(...)`, `$clone()`;
#' `$predict_proba(X)` and `$predict_log_proba(X)` for the classifier; and
#' `$predict_std(X)` for the regressor (zeros, scikit-learn's
#' `return_std = True`). Only the number of rows of `X` matters, so missing
#' values and text are allowed, and `$score()` takes `X = NULL`.
#'
#' `y` can have several outputs: a matrix or data frame with one column each.
#' The classifier then predicts a data frame and returns a list of
#' probabilities, and its `$score()` needs outputs of 0 and 1 and counts the
#' rows with every output right. The regressor predicts a matrix.
#'
#' @section Fitted attributes:
#' `n_outputs_`, `n_features_in_` and `feature_names_in_`; `classes_`,
#' `n_classes_` and `class_prior_` for the classifier (lists with one element
#' per output if there are several); `constant_` for the regressor.
#'
#' @format NULL
#' @usage NULL
#' @name dummy
#' @examples
#' baseline <- DummyClassifier$new()$fit(iris[1:4], iris$Species)
#' baseline$score(iris[1:4], iris$Species)
#' DummyRegressor$new("median")$fit(mtcars[-1], mtcars$mpg)$constant_
NULL

check_strategy <- function(strategy, allowed) {
  if (!is.character(strategy) || length(strategy) != 1 ||
      !strategy %in% allowed) {
    stop("strategy must be one of: ", paste(allowed, collapse = ", "),
         call. = FALSE)
  }
}

# A list with one target vector per output
target_columns <- function(y, n) {
  columns <- if (is.data.frame(y)) as.list(y) else
    if (is.matrix(y)) as.list(as.data.frame(y)) else list(y)
  ok <- length(columns) > 0 && all(vapply(columns, function(col) {
    is.atomic(col) && length(col) == n && !anyNA(col)
  }, NA))
  if (!ok) stop("Expected one complete target per row", call. = FALSE)
  columns
}

#' @rdname dummy
#' @format NULL
#' @usage NULL
#' @export
DummyClassifier <- list(new = function(strategy = "prior", random_state = NULL,
                                       constant = NULL) {
  new_estimator(
    "DummyClassifier", "classifier",
    list(strategy = strategy, random_state = random_state, constant = constant),
    fit = NULL, extra = function(obj, check) dummy_classifier_methods(obj)
  )
})

# DummyClassifier takes what other classifiers reject (one class, several
# outputs, any features), so it has its own methods
dummy_classifier_methods <- function(obj) {
  # apply f(classes, shares, constant) to each output
  each_output <- function(f) {
    if (is.null(obj$n_outputs_)) stop("Call fit first", call. = FALSE)
    one <- obj$n_outputs_ == 1
    out <- with_seed(obj$params$random_state, Map(
      f, if (one) list(obj$classes_) else obj$classes_,
      if (one) list(obj$class_prior_) else obj$class_prior_,
      as.list(obj$constant_index_)))
    if (one) out[[1]] else out
  }
  draw <- function(n, p) sample.int(length(p), n, replace = TRUE, prob = p)
  obj$fit <- function(X, y, sample_weight = NULL) {
    X <- raw_features(X)
    n <- nrow(X)
    params <- obj$params
    check_strategy(params$strategy, c("prior", "most_frequent", "stratified",
                                      "uniform", "constant"))
    y <- target_columns(y, n)
    w <- if (is.null(sample_weight)) rep(1, n) else
      check_sample_weight(sample_weight, n)
    classes <- lapply(y, class_labels)
    share <- Map(function(col, known) {
      code <- match(as.character(col), as.character(known))
      p <- vapply(seq_along(known), function(k) sum(w[code == k]), 0) / sum(w)
      stats::setNames(p, known)
    }, y, classes)
    hit <- rep(NA_integer_, length(y))
    if (params$strategy == "constant") {
      if (length(params$constant) != length(y)) {
        stop("strategy = \"constant\" needs one constant",
             if (length(y) > 1) " per output", call. = FALSE)
      }
      hit <- mapply(function(value, known) {
        match(as.character(value), as.character(known))
      }, params$constant, classes, USE.NAMES = FALSE)
      if (anyNA(hit)) {
        bad <- which(is.na(hit))[1]
        stop("constant must be one of the training classes: ",
             paste(classes[[bad]], collapse = ", "), call. = FALSE)
      }
    }
    one <- length(y) == 1
    obj$n_outputs_ <- length(y)
    obj$strategy_ <- params$strategy
    obj$constant_index_ <- hit
    obj$classes_ <- if (one) classes[[1]] else classes
    obj$class_prior_ <- if (one) share[[1]] else share
    obj$n_classes_ <- lengths(classes, use.names = FALSE)
    obj$n_features_in_ <- ncol(X)
    obj$feature_names_in_ <- colnames(X)
    invisible(obj)
  }
  obj$predict <- function(X) {
    n <- nrow(raw_features(X))
    out <- each_output(function(classes, p, constant) {
      classes[switch(obj$strategy_,
        prior = , most_frequent = rep(which.max(p), n),
        stratified = draw(n, p),
        uniform = draw(n, rep(1, length(p))),
        constant = rep(constant, n))]
    })
    if (obj$n_outputs_ == 1) out else
      as.data.frame(out, optional = TRUE, stringsAsFactors = FALSE)
  }
  obj$predict_proba <- function(X) {
    n <- nrow(raw_features(X))
    each_output(function(classes, p, constant) {
      k <- length(p)
      one_hot <- function(code) {
        outer(code, seq_len(k), "==") + 0
      }
      out <- switch(obj$strategy_,
        prior = matrix(p, n, k, byrow = TRUE),
        most_frequent = one_hot(rep(which.max(p), n)),
        stratified = one_hot(draw(n, p)),
        uniform = matrix(1 / k, n, k),
        constant = one_hot(rep(constant, n)))
      dimnames(out) <- list(NULL, classes)
      out
    })
  }
  obj$predict_log_proba <- function(X) {
    p <- obj$predict_proba(X)
    if (is.list(p)) lapply(p, log) else log(p)
  }
  obj$score <- function(X, y, sample_weight = NULL) {
    y <- target_columns(y, NROW(y))
    n <- length(y[[1]])
    p <- obj$predict(if (is.null(X)) matrix(0, n, 1) else X)
    w <- if (is.null(sample_weight)) rep(1, n) else
      check_sample_weight(sample_weight, n)
    p <- if (obj$n_outputs_ == 1) list(p) else as.list(p)
    if (length(p) != length(y) || length(p[[1]]) != n) {
      stop("y must have one row per row and one column per output",
           call. = FALSE)
    }
    if (length(y) > 1 && !all(unlist(y) %in% c(0, 1))) {
      stop("With several outputs, score() needs outputs of 0 and 1",
           call. = FALSE)
    }
    right <- Reduce(`&`, Map(function(a, b) as.character(a) == as.character(b),
                             y, p))
    sum(w * right) / sum(w)
  }
}

#' @rdname dummy
#' @format NULL
#' @usage NULL
#' @export
DummyRegressor <- list(new = function(strategy = "mean", constant = NULL,
                                      quantile = NULL) {
  new_estimator(
    "DummyRegressor", "regressor",
    list(strategy = strategy, constant = constant, quantile = quantile),
    fit = function(X, y, params, sample_weight) {
      check_strategy(params$strategy, c("mean", "median", "quantile",
                                        "constant"))
      q <- if (params$strategy == "median") 0.5 else params$quantile
      if (params$strategy == "quantile" &&
          !(is.numeric(q) && length(q) == 1 && !is.na(q) && q >= 0 &&
            q <= 1)) {
        stop("strategy = \"quantile\" needs a quantile from 0 to 1",
             call. = FALSE)
      }
      Y <- as.matrix(y)
      if (params$strategy == "constant" &&
          !(is.numeric(params$constant) &&
            length(params$constant) == ncol(Y) &&
            all(is.finite(params$constant)))) {
        stop("strategy = \"constant\" needs one constant",
             if (ncol(Y) > 1) " per output", call. = FALSE)
      }
      w <- sample_weight
      value <- switch(params$strategy,
        mean = if (is.null(w)) colMeans(Y) else colSums(Y * w) / sum(w),
        constant = params$constant,
        apply(Y, 2, function(col) {
          if (is.null(w)) stats::quantile(col, q, names = FALSE) else
            weighted_quantile(col, w, q)
        }))
      list(constant_ = stats::setNames(as.numeric(value), colnames(Y)),
           n_outputs_ = ncol(Y))
    },
    predict = function(self, X) {
      n <- nrow(X)
      if (self$n_outputs_ == 1) return(rep(unname(self$constant_), n))
      matrix(self$constant_, n, self$n_outputs_, byrow = TRUE,
             dimnames = list(NULL, names(self$constant_)))
    },
    extra = function(obj, check) {
      from_target <- obj$score
      predict <- obj$predict
      # only the number of rows matters, whatever the columns
      obj$predict <- function(X) {
        if (is.null(obj$n_outputs_)) stop("Call fit first", call. = FALSE)
        n <- nrow(raw_features(X))
        blank <- matrix(0, n, obj$n_features_in_,
                        dimnames = list(NULL, obj$feature_names_in_))
        predict(blank)
      }
      obj$predict_std <- function(X) obj$predict(X) * 0
      obj$score <- function(X, y, sample_weight = NULL) {
        from_target(if (is.null(X)) matrix(0, NROW(y), 1) else X, y,
                    sample_weight)
      }
    },
    input = raw_features, weighted = TRUE, targets = "multi"
  )
})

# scikit-learn's _weighted_percentile(): the first value whose cumulative weight
# reaches the share q of the total
weighted_quantile <- function(x, w, q) {
  o <- order(x)
  reached <- cumsum(w[o])
  goal <- q * reached[length(reached)]
  at <- if (goal == 0) which(reached > 0)[1] else which(reached >= goal)[1]
  if (is.na(at)) at <- length(x)
  x[o][at]
}
