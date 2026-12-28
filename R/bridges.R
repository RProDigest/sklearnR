#' R generics for sklearnR models
#'
#' Optional S3 methods so fitted sklearnR objects work with R's own tools. The
#' scikit-learn methods stay as they are: `predict(model, newdata)` calls
#' `model$predict(newdata)`, and so on.
#'
#' * `predict()` for estimators, pipelines and searches, with `type =
#'   "response"` (`$predict()`), `"prob"` (`$predict_proba()`) or
#'   `"decision"` (`$decision_function()`).
#' * `as.data.frame()` for a grid or randomised search gives `cv_results_`.
#' * `tidy()` and `glance()` (generics from the 'generics' package, used by
#'   'broom') for searches, classification reports and fitted estimators:
#'   one row per candidate, class or term, and a one-row summary.
#' * `autoplot()` (from 'ggplot2') draws the scores of a search against its
#'   first parameter, a classification report's precision, recall and F1, or
#'   an estimator's feature importances or coefficients.
#'
#' 'generics', 'ggplot2' and 'tibble' are suggested packages: the methods are
#' registered when those packages are loaded, and `tidy()` and `glance()`
#' return tibbles when 'tibble' is installed, data frames otherwise.
#'
#' @param object,x A fitted estimator, [Pipeline], [GridSearchCV] or
#'   [RandomizedSearchCV], or the result of [classification_report()].
#' @param newdata Features to predict for.
#' @param type `"response"`, `"prob"` or `"decision"`.
#' @param ... Not used.
#' @return `predict()` returns what the matching `$` method returns;
#'   `tidy()`, `glance()` and `as.data.frame()` return data frames (tibbles
#'   for `tidy()` and `glance()` when 'tibble' is installed); `autoplot()`
#'   returns a ggplot.
#' @name sklearnR_generics
#' @examples
#' model <- LogisticRegression$new()$fit(iris[1:4], iris$Species)
#' head(predict(model, iris[1:4], type = "prob"), 3)
#' report <- classification_report(iris$Species, predict(model, iris[1:4]))
#' if (requireNamespace("generics", quietly = TRUE)) {
#'   generics::tidy(report)
#'   generics::glance(report)
#'   generics::tidy(model)
#' }
#' search <- GridSearchCV$new(LogisticRegression$new(),
#'                            list(C = c(0.01, 0.1, 1)), cv = 3)
#' search$fit(iris[1:4], iris$Species)
#' head(as.data.frame(search)[c("param_C", "mean_test_score")])
#' if (requireNamespace("ggplot2", quietly = TRUE)) {
#'   ggplot2::autoplot(search)
#' }
NULL

predict_dispatch <- function(object, newdata, type) {
  type <- match.arg(type, c("response", "prob", "decision"))
  method <- switch(type, response = "predict", prob = "predict_proba",
                   decision = "decision_function")
  f <- object[[method]]
  if (!is.function(f)) {
    stop("This model has no $", method, "() method", call. = FALSE)
  }
  f(newdata)
}

#' @rdname sklearnR_generics
#' @export
predict.sklearnR_estimator <- function(object, newdata, type = "response",
                                       ...) {
  predict_dispatch(object, newdata, type)
}

#' @rdname sklearnR_generics
#' @export
predict.sklearnR_pipeline <- function(object, newdata, type = "response",
                                      ...) {
  predict_dispatch(object, newdata, type)
}

#' @rdname sklearnR_generics
#' @export
predict.sklearnR_search <- function(object, newdata, type = "response", ...) {
  predict_dispatch(object, newdata, type)
}

#' @rdname sklearnR_generics
#' @param row.names,optional Not used.
#' @export
as.data.frame.sklearnR_search <- function(x, row.names = NULL,
                                          optional = FALSE, ...) {
  if (is.null(x$cv_results_)) stop("Call fit first", call. = FALSE)
  x$cv_results_
}

as_tidy_frame <- function(d) {
  rownames(d) <- NULL
  if (requireNamespace("tibble", quietly = TRUE)) tibble::as_tibble(d) else d
}

#' @rdname sklearnR_generics
#' @exportS3Method generics::tidy
tidy.sklearnR_search <- function(x, ...) {
  r <- as.data.frame(x)
  keep <- c(grep("^param_", names(r), value = TRUE), "mean_test_score",
            "std_test_score", "rank_test_score",
            intersect(c("mean_train_score", "std_train_score"), names(r)))
  as_tidy_frame(r[keep])
}

#' @rdname sklearnR_generics
#' @exportS3Method generics::glance
glance.sklearnR_search <- function(x, ...) {
  if (is.null(x$cv_results_)) stop("Call fit first", call. = FALSE)
  as_tidy_frame(data.frame(
    best_score = x$best_score_, best_index = x$best_index_,
    best_params = paste(names(x$best_params_),
                        vapply(x$best_params_, param_label, ""),
                        sep = " = ", collapse = ", "),
    n_candidates = nrow(x$cv_results_), n_splits = x$n_splits_,
    stringsAsFactors = FALSE))
}

#' @rdname sklearnR_generics
#' @exportS3Method generics::tidy
tidy.sklearnR_classification_report <- function(x, ...) {
  as_tidy_frame(data.frame(class = rownames(x), precision = x$precision,
                           recall = x$recall, f1 = x$f1, support = x$support,
                           stringsAsFactors = FALSE))
}

#' @rdname sklearnR_generics
#' @exportS3Method generics::glance
glance.sklearnR_classification_report <- function(x, ...) {
  w <- x$support / sum(x$support)
  as_tidy_frame(data.frame(
    accuracy = attr(x, "accuracy") %||% NA_real_,
    macro_precision = mean(x$precision), macro_recall = mean(x$recall),
    macro_f1 = mean(x$f1), weighted_precision = sum(w * x$precision),
    weighted_recall = sum(w * x$recall), weighted_f1 = sum(w * x$f1),
    n = sum(x$support)))
}

#' @rdname sklearnR_generics
#' @exportS3Method generics::tidy
tidy.sklearnR_estimator <- function(x, ...) {
  if (is.null(x$n_features_in_)) stop("Call fit first", call. = FALSE)
  if (!is.null(x$coef_)) {
    coef <- x$coef_
    if (is.matrix(coef) && nrow(coef) > 1) {
      terms <- colnames(coef) %||% paste0("x", seq_len(ncol(coef)) - 1)
      groups <- rownames(coef) %||% as.character(seq_len(nrow(coef)))
      d <- data.frame(class = rep(groups, times = ncol(coef)),
                      term = rep(terms, each = nrow(coef)),
                      estimate = as.vector(coef), stringsAsFactors = FALSE)
      if (length(x$intercept_) == nrow(coef)) {
        d <- rbind(data.frame(class = groups, term = "(Intercept)",
                              estimate = as.vector(x$intercept_),
                              stringsAsFactors = FALSE), d)
      }
      return(as_tidy_frame(d))
    }
    coef <- as.vector(coef)
    terms <- names(x$coef_) %||% colnames(x$coef_) %||%
      x$feature_names_in_ %||% paste0("x", seq_along(coef) - 1)
    d <- data.frame(term = terms, estimate = coef, stringsAsFactors = FALSE)
    if (length(x$intercept_) == 1) {
      d <- rbind(data.frame(term = "(Intercept)", estimate = x$intercept_),
                 d)
    }
    return(as_tidy_frame(d))
  }
  if (!is.null(x$feature_importances_)) {
    imp <- x$feature_importances_
    return(as_tidy_frame(data.frame(
      term = names(imp) %||% x$feature_names_in_ %||%
        paste0("x", seq_along(imp) - 1),
      importance = as.vector(imp), stringsAsFactors = FALSE)))
  }
  stop(x$name, " has no coefficients or feature importances to tidy",
       call. = FALSE)
}

#' @rdname sklearnR_generics
#' @exportS3Method generics::glance
glance.sklearnR_estimator <- function(x, ...) {
  if (is.null(x$n_features_in_)) stop("Call fit first", call. = FALSE)
  d <- data.frame(model = x$name, kind = x$kind,
                  n_features_in = x$n_features_in_, stringsAsFactors = FALSE)
  if (!is.null(x$classes_)) d$n_classes <- length(x$classes_)
  if (!is.null(x$n_iter_)) d$n_iter <- sum(x$n_iter_)
  as_tidy_frame(d)
}

#' @rdname sklearnR_generics
#' @exportS3Method ggplot2::autoplot
autoplot.sklearnR_search <- function(object, ...) {
  r <- as.data.frame(object)
  params <- grep("^param_", names(r), value = TRUE)
  first <- if (length(params)) params[1] else NULL
  d <- data.frame(
    x = if (is.null(first)) seq_len(nrow(r)) else
      vapply(r[[first]], function(v) {
        if (is.numeric(v) && length(v) == 1) as.character(v) else
          param_label(v)
      }, ""),
    score = r$mean_test_score, sd = r$std_test_score,
    group = if (length(params) > 1) {
      apply(vapply(params[-1], function(p) vapply(r[[p]], param_label, ""),
                   character(nrow(r))), 1, paste, collapse = ", ")
    } else "all", stringsAsFactors = FALSE)
  numeric_x <- !is.null(first) &&
    all(vapply(r[[first]], function(v) is.numeric(v) && length(v) == 1, NA))
  if (numeric_x) d$x <- as.numeric(d$x)
  p <- ggplot2::ggplot(d, ggplot2::aes(.data$x, .data$score,
                                       colour = .data$group,
                                       group = .data$group)) +
    ggplot2::geom_errorbar(ggplot2::aes(ymin = .data$score - .data$sd,
                                        ymax = .data$score + .data$sd),
                           width = 0) +
    ggplot2::geom_point() + ggplot2::geom_line() +
    ggplot2::labs(x = if (is.null(first)) "candidate" else
      sub("^param_", "", first), y = "mean test score", colour = NULL)
  if (numeric_x && all(d$x > 0) && max(d$x) / min(d$x) >= 100) {
    p <- p + ggplot2::scale_x_log10()
  }
  if (length(params) < 2) p <- p + ggplot2::guides(colour = "none")
  p
}

#' @rdname sklearnR_generics
#' @exportS3Method ggplot2::autoplot
autoplot.sklearnR_classification_report <- function(object, ...) {
  t <- as.data.frame(tidy.sklearnR_classification_report(object))
  d <- data.frame(class = rep(t$class, 3),
                  metric = factor(rep(c("precision", "recall", "f1"),
                                      each = nrow(t)),
                                  c("precision", "recall", "f1")),
                  value = c(t$precision, t$recall, t$f1))
  ggplot2::ggplot(d, ggplot2::aes(.data$class, .data$value,
                                  fill = .data$metric)) +
    ggplot2::geom_col(position = "dodge") +
    ggplot2::coord_cartesian(ylim = c(0, 1)) +
    ggplot2::labs(x = NULL, y = NULL, fill = NULL)
}

#' @rdname sklearnR_generics
#' @exportS3Method ggplot2::autoplot
autoplot.sklearnR_estimator <- function(object, ...) {
  t <- as.data.frame(tidy.sklearnR_estimator(object))
  value <- if ("importance" %in% names(t)) "importance" else "estimate"
  t <- t[t$term != "(Intercept)", , drop = FALSE]
  t$term <- stats::reorder(t$term, t[[value]])
  p <- ggplot2::ggplot(t, ggplot2::aes(.data[[value]], .data$term)) +
    ggplot2::geom_col() + ggplot2::labs(x = value, y = NULL,
                                        title = object$name)
  if ("class" %in% names(t)) p <- p + ggplot2::facet_wrap(~class)
  p
}
