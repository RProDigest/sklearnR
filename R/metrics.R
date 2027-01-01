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
#' @param adjusted Whether to correct for chance.
#' @return
#' * `accuracy_score()`: the share of correct predictions.
#' * `confusion_matrix()`: a table of counts with observed classes in rows and
#'   predicted classes in columns. Numeric classes are ordered by value.
#' * `classification_report()`: a data frame (class
#'   `sklearnR_classification_report`, with the accuracy as attribute
#'   `accuracy`) with `precision`, `recall`, `f1`
#'   and `support` for each class. Undefined ratios are reported as 0.
#' * `balanced_accuracy_score()`: the average recall of the observed classes,
#'   so every class counts the same however rare it is. With
#'   `adjusted = TRUE`, guessing scores 0 and perfection 1.
#' @name classification_metrics
#' @examples
#' truth <- c("cat", "dog", "dog", "bird")
#' guess <- c("cat", "dog", "cat", "bird")
#' accuracy_score(truth, guess)
#' confusion_matrix(truth, guess)
#' classification_report(truth, guess)
#' balanced_accuracy_score(truth, guess)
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

#' @rdname classification_metrics
#' @export
balanced_accuracy_score <- function(y_true, y_pred, adjusted = FALSE) {
  stopifnot(is_flag(adjusted))
  cm <- confusion_matrix(y_true, y_pred)
  seen <- rowSums(cm) > 0
  if (!all(seen)) {
    warning("y_pred contains classes not in y_true", call. = FALSE)
  }
  recall <- unname((diag(cm) / rowSums(cm))[seen])
  score <- mean(recall)
  if (adjusted) score <- (score - 1 / length(recall)) / (1 - 1 / length(recall))
  score
}

#' Area under the ROC curve
#'
#' How well scores rank the classes: 0.5 is guessing and 1 is a perfect
#' ranking. Follows `sklearn.metrics.roc_auc_score()`.
#'
#' @param y_true Observed classes.
#' @param y_score For two classes, a vector of scores that are larger for the
#'   second class, such as `model$predict_proba(X)[, 2]` or
#'   `model$decision_function(X)`. For more, a matrix of probabilities with one
#'   column per class, in the order of the classes.
#' @param average `"macro"` weights classes (or pairs) equally and
#'   `"weighted"` by their number of rows. `NULL` returns one value per class
#'   and needs `multi_class = "ovr"`.
#' @param multi_class For more than two classes, `"ovr"` compares each class
#'   with the rest and `"ovo"` averages over all pairs of classes. The default
#'   asks you to choose.
#' @param labels For more than two classes, the class of each column, in order.
#'   Needed when `y_true` lacks one of them.
#' @return One number, or one per class for `average = NULL`. `NaN`, with a
#'   warning, when a class that is needed does not occur.
#' @export
#' @examples
#' roc_auc_score(c("no", "no", "yes", "yes"), c(0.1, 0.4, 0.35, 0.8))
#'
#' model <- LogisticRegression$new()$fit(iris[1:4], iris$Species)
#' roc_auc_score(iris$Species, model$predict_proba(iris[1:4]),
#'               multi_class = "ovr")
roc_auc_score <- function(y_true, y_score, average = "macro",
                          multi_class = "raise", labels = NULL) {
  if (!is.null(average) &&
      !(is.character(average) && length(average) == 1 &&
        average %in% c("macro", "weighted"))) {
    stop("average must be \"macro\", \"weighted\" or NULL", call. = FALSE)
  }
  if (is.data.frame(y_score)) y_score <- as.matrix(y_score)
  if (!is.numeric(y_score) || any(!is.finite(y_score)) || !length(y_true) ||
      anyNA(y_true) || NROW(y_score) != length(y_true)) {
    stop("y_true and y_score must be complete, with one score or row of ",
         "scores per class label", call. = FALSE)
  }
  classes <- class_labels(y_true)
  if (length(classes) <= 2 && NCOL(y_score) <= 2) {
    if (NCOL(y_score) == 2) {
      stop("With two classes, give the scores of the second class only, such ",
           "as predict_proba(X)[, 2]", call. = FALSE)
    }
    return(binary_auc(as.character(y_true) %in% as.character(classes[2]),
                      as.vector(y_score)))
  }
  if (!is.character(multi_class) || length(multi_class) != 1 ||
      !multi_class %in% c("ovr", "ovo")) {
    stop("With more than two classes, multi_class must be \"ovr\" or \"ovo\"",
         call. = FALSE)
  }
  if (!is.null(labels)) {
    if (anyDuplicated(labels)) stop("labels must be unique", call. = FALSE)
    if (!all(as.character(classes) %in% as.character(labels))) {
      stop("y_true contains classes that are not in labels", call. = FALSE)
    }
    classes <- labels
  }
  classes <- as.character(classes)
  k <- length(classes)
  if (NCOL(y_score) != k) {
    stop("y_score needs one column per class: ", k, " classes, ",
         NCOL(y_score), " columns", call. = FALSE)
  }
  if (!is.null(colnames(y_score)) && all(classes %in% colnames(y_score)) &&
      !identical(colnames(y_score), classes)) {
    stop("The columns of y_score must be in the order of the classes: ",
         paste(classes, collapse = ", "), call. = FALSE)
  }
  if (any(abs(rowSums(y_score) - 1) > 1e-5)) {
    stop("With more than two classes, y_score must be probabilities that sum ",
         "to 1 in each row", call. = FALSE)
  }
  code <- match(as.character(y_true), classes)
  if (multi_class == "ovr") {
    each <- vapply(seq_len(k), function(j) {
      binary_auc(code == j, y_score[, j])
    }, numeric(1))
    if (is.null(average)) return(stats::setNames(each, classes))
    if (average == "macro") return(mean(each))
    return(sum(each * tabulate(code, k)) / length(code))
  }
  if (is.null(average)) {
    stop("average = NULL needs multi_class = \"ovr\"", call. = FALSE)
  }
  pairs <- utils::combn(sort(unique(code)), 2)
  score <- apply(pairs, 2, function(pair) {
    rows <- code %in% pair
    mean(vapply(pair, function(j) {
      binary_auc(code[rows] == j, y_score[rows, j])
    }, numeric(1)))
  })
  if (average == "macro") return(mean(score))
  share <- apply(pairs, 2, function(pair) sum(code %in% pair))
  sum(score * share) / sum(share)
}

# The share of (positive, negative) pairs that are ranked correctly, ties
# counting half, which is the area under the ROC curve
binary_auc <- function(positive, score) {
  n1 <- as.numeric(sum(positive))
  n0 <- length(positive) - n1
  if (n1 == 0 || n0 == 0) {
    warning("Only one class is present in y_true, so ROC AUC is not defined",
            call. = FALSE)
    return(NaN)
  }
  (sum(rank(score)[positive]) - n1 * (n1 + 1) / 2) / (n1 * n0)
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
