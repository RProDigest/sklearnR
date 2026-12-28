check_pair <- function(y_true, y_pred) {
  if (!length(y_true) || length(y_true) != length(y_pred) ||
      anyNA(y_true) || anyNA(y_pred)) {
    stop("y_true and y_pred must be complete and equally long", call. = FALSE)
  }
}

#' Classification metrics
#'
#' @param y_true Observed classes.
#' @param y_pred Predicted classes.
#' @return
#' * `accuracy_score()`: the share of correct predictions.
#' * `confusion_matrix()`: a table of counts with observed classes in rows and
#'   predicted classes in columns. Numeric classes are ordered by value.
#' * `classification_report()`: a data frame (class
#'   `sklearnR_classification_report`, with the accuracy as attribute
#'   `accuracy`) with `precision`, `recall`, `f1`
#'   and `support` for each class. Undefined ratios are reported as 0.
#' @name classification_metrics
#' @examples
#' truth <- c("cat", "dog", "dog", "bird")
#' guess <- c("cat", "dog", "cat", "bird")
#' accuracy_score(truth, guess)
#' confusion_matrix(truth, guess)
#' classification_report(truth, guess)
NULL

#' @rdname classification_metrics
#' @export
accuracy_score <- function(y_true, y_pred) {
  check_pair(y_true, y_pred)
  sum(as.character(y_true) == as.character(y_pred)) / length(y_true)
}

#' @rdname classification_metrics
#' @export
confusion_matrix <- function(y_true, y_pred) {
  check_pair(y_true, y_pred)
  plain <- function(y) if (is.factor(y)) as.character(y) else y
  labels <- class_labels(c(plain(y_true), plain(y_pred)))
  table(actual = factor(y_true, labels), predicted = factor(y_pred, labels))
}

#' @rdname classification_metrics
#' @export
classification_report <- function(y_true, y_pred) {
  cm <- confusion_matrix(y_true, y_pred)
  hit <- diag(cm)
  report <- data.frame(
    precision = hit / pmax(1, colSums(cm)),
    recall = hit / pmax(1, rowSums(cm)),
    f1 = 2 * hit / pmax(1, rowSums(cm) + colSums(cm)),
    support = rowSums(cm),
    row.names = rownames(cm)
  )
  attr(report, "accuracy") <- sum(hit) / sum(cm)
  class(report) <- c("sklearnR_classification_report", "data.frame")
  report
}

#' Regression metrics
#'
#' @param y_true Observed values.
#' @param y_pred Predicted values.
#' @return A single number. `r2_score()` is `NA` for a single observation. For a
#'   constant `y_true` it is 1 if every prediction is exact and 0 otherwise.
#' @name regression_metrics
#' @examples
#' mean_squared_error(c(3, 5, 7), c(2.5, 5, 8))
#' r2_score(c(3, 5, 7), c(2.5, 5, 8))
NULL

#' @rdname regression_metrics
#' @export
mean_squared_error <- function(y_true, y_pred) {
  check_pair(y_true, y_pred)
  mean((y_true - y_pred)^2)
}

#' @rdname regression_metrics
#' @export
r2_score <- function(y_true, y_pred) {
  error <- mean_squared_error(y_true, y_pred)
  if (length(y_true) < 2) return(NA_real_)
  variance <- mean((y_true - mean(y_true))^2)
  if (variance == 0) as.numeric(error == 0) else 1 - error / variance
}
