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
#' @param sample_weight Optional weight of each row.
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
balanced_accuracy_score <- function(y_true, y_pred, sample_weight = NULL,
                                    adjusted = FALSE) {
  stopifnot(is_flag(adjusted))
  cm <- confusion_matrix(y_true, y_pred)
  if (!is.null(sample_weight)) {
    w <- check_sample_weight(sample_weight, length(y_true))
    at <- function(y, names) factor(as.character(y), names)
    cm <- tapply(w, list(at(y_true, rownames(cm)), at(y_pred, colnames(cm))),
                 sum, default = 0)
  }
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
#' @param y_true Observed classes, or a matrix of 0 and 1 with one column per
#'   label when a row can have several labels.
#' @param y_score For two classes, a vector of scores that are larger for the
#'   second class, such as `model$predict_proba(X)[, 2]` or
#'   `model$decision_function(X)`. For more classes, a matrix of probabilities
#'   with one column per class, in the order of the classes. For several labels,
#'   a matrix of scores shaped like `y_true`.
#' @param average `"macro"` weights classes, pairs or labels equally and
#'   `"weighted"` by their number of rows. `"micro"` pools every cell (not for
#'   `multi_class = "ovo"`), `"samples"` averages over rows (several labels
#'   only), and `NULL` returns one value per class or label (not for `"ovo"`).
#'   Ignored for two classes.
#' @param sample_weight Optional weight of each row. Not for
#'   `multi_class = "ovo"`.
#' @param max_fpr For two classes or several labels, a number in (0, 1]: use
#'   only the curve up to this false positive rate, standardised so that
#'   guessing is still 0.5 and perfection 1.
#' @param multi_class For more than two classes, `"ovr"` compares each class
#'   with the rest and `"ovo"` averages over all pairs of classes. The default,
#'   `"raise"`, asks you to choose.
#' @param labels For more than two classes, the class of each column, in order.
#'   Needed when `y_true` lacks one of them.
#' @return One number, or one per class or label for `average = NULL`. `NaN`,
#'   with a warning, when a class that is needed does not occur.
#' @export
#' @examples
#' roc_auc_score(c("no", "no", "yes", "yes"), c(0.1, 0.4, 0.35, 0.8))
#' roc_auc_score(c(0, 0, 1, 1), c(0.1, 0.4, 0.35, 0.8), max_fpr = 0.5)
#'
#' model <- LogisticRegression$new()$fit(iris[1:4], iris$Species)
#' roc_auc_score(iris$Species, model$predict_proba(iris[1:4]),
#'               multi_class = "ovr")
roc_auc_score <- function(y_true, y_score, average = "macro",
                          sample_weight = NULL, max_fpr = NULL,
                          multi_class = "raise", labels = NULL) {
  choices <- c("micro", "macro", "weighted", "samples")
  if (!is.null(average) && !(is.character(average) && length(average) == 1 &&
                             average %in% choices)) {
    stop("average must be NULL or one of: ", paste(choices, collapse = ", "),
         call. = FALSE)
  }
  if (!is.null(max_fpr) && !(is.numeric(max_fpr) && length(max_fpr) == 1 &&
                             !is.na(max_fpr) && max_fpr > 0 && max_fpr <= 1)) {
    stop("max_fpr must be a number in (0, 1]", call. = FALSE)
  }
  if (is.data.frame(y_true)) y_true <- as.matrix(y_true)
  if (is.data.frame(y_score)) y_score <- as.matrix(y_score)
  if (!is.numeric(y_score) || any(!is.finite(y_score)) || !length(y_true) ||
      anyNA(y_true) || NROW(y_score) != NROW(y_true)) {
    stop("y_true and y_score must be complete, with one score or row of ",
         "scores per row of y_true", call. = FALSE)
  }
  n <- NROW(y_true)
  w <- if (is.null(sample_weight)) rep(1, n) else
    check_sample_weight(sample_weight, n)
  if (NCOL(y_true) > 1) {
    if (!all(y_true %in% c(0, 1)) || !identical(dim(y_true), dim(y_score))) {
      stop("A y_true with several columns must hold 0 and 1, with a y_score ",
           "of the same shape", call. = FALSE)
    }
    return(average_auc(y_true, y_score, average, w, max_fpr))
  }
  y_true <- if (is.null(dim(y_true))) y_true else y_true[, 1]
  classes <- class_labels(y_true)
  if (length(classes) <= 2 && NCOL(y_score) <= 2) {
    if (NCOL(y_score) == 2) {
      stop("With two classes, give the scores of the second class only, such ",
           "as predict_proba(X)[, 2]", call. = FALSE)
    }
    return(binary_auc(as.character(y_true) %in% as.character(classes[2]),
                      as.vector(y_score), w, max_fpr))
  }
  if (!is.null(max_fpr) && max_fpr != 1) {
    stop("max_fpr is not available for more than two classes", call. = FALSE)
  }
  if (!is.character(multi_class) || length(multi_class) != 1 ||
      !multi_class %in% c("ovr", "ovo")) {
    stop("With more than two classes, multi_class must be \"ovr\" or \"ovo\"",
         call. = FALSE)
  }
  if (any(abs(rowSums(y_score) - 1) > 1e-5)) {
    stop("With more than two classes, y_score must be probabilities that sum ",
         "to 1 in each row", call. = FALSE)
  }
  if (identical(average, "samples") ||
      (multi_class == "ovo" && identical(average, "micro"))) {
    stop("average = \"", average, "\" is not available for multi_class = \"",
         multi_class, "\"", call. = FALSE)
  }
  if (multi_class == "ovo" && is.null(average)) {
    stop("average = NULL needs multi_class = \"ovr\"", call. = FALSE)
  }
  if (!is.null(labels)) {
    if (!identical(as.character(class_labels(labels)), as.character(labels))) {
      stop("labels must be unique and in order", call. = FALSE)
    }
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
  code <- match(as.character(y_true), classes)
  if (multi_class == "ovr") {
    Y <- outer(code, seq_len(k), "==") + 0
    colnames(Y) <- classes
    return(average_auc(Y, y_score, average, w))
  }
  if (!is.null(sample_weight)) {
    stop("sample_weight is not available for multi_class = \"ovo\"",
         call. = FALSE)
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

# scikit-learn's _average_binary_score(): one score per column of 0/1 targets
average_auc <- function(Y, S, average, w, max_fpr = NULL) {
  if (identical(average, "micro")) {
    return(binary_auc(as.vector(Y) == 1, as.vector(S), rep(w, ncol(Y)),
                      max_fpr))
  }
  if (identical(average, "samples")) {
    each <- vapply(seq_len(nrow(Y)), function(i) {
      binary_auc(Y[i, ] == 1, S[i, ], rep(1, ncol(Y)), max_fpr)
    }, numeric(1))
    each[w == 0] <- 0
    return(sum(each * w) / sum(w))
  }
  each <- vapply(seq_len(ncol(Y)), function(j) {
    binary_auc(Y[, j] == 1, S[, j], w, max_fpr)
  }, numeric(1))
  if (is.null(average)) return(stats::setNames(each, colnames(Y)))
  if (average == "macro") return(mean(each))
  size <- colSums(Y * w)
  if (sum(size) == 0) return(0)
  each[size == 0] <- 0                 # a class of no weight has no say
  sum(each * size) / sum(size)
}

# Area under the ROC curve, or the standardised part of it up to max_fpr
binary_auc <- function(positive, score, w = rep(1, length(score)),
                       max_fpr = NULL) {
  if (length(unique(positive)) != 2) {
    warning("Only one class is present in y_true, so ROC AUC is not defined",
            call. = FALSE)
    return(NaN)
  }
  used <- w != 0
  o <- order(score[used], decreasing = TRUE)
  score <- score[used][o]
  hit <- positive[used][o]
  w <- w[used][o]
  last <- c(diff(score) != 0, TRUE)          # the last row of each tied score
  tpr <- c(0, cumsum(w * hit)[last])
  fpr <- c(0, cumsum(w * !hit)[last])
  tpr <- tpr / tpr[length(tpr)]
  fpr <- fpr / fpr[length(fpr)]
  area <- function(x, y) {
    sum(diff(x) * (y[-1] + y[-length(y)])) / 2
  }
  if (is.null(max_fpr) || max_fpr == 1) return(area(fpr, tpr))
  stop <- sum(fpr <= max_fpr)
  slope <- (tpr[stop + 1] - tpr[stop]) / (fpr[stop + 1] - fpr[stop])
  part <- area(c(fpr[seq_len(stop)], max_fpr),
               c(tpr[seq_len(stop)], tpr[stop] + slope * (max_fpr - fpr[stop])))
  least <- max_fpr^2 / 2
  (1 + (part - least) / (max_fpr - least)) / 2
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
