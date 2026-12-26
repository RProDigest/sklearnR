#' Chain transformers and a final model
#'
#' Fits each transformer on the output of the previous one, then fits the final
#' model. Prediction applies the fitted transformers without refitting them, so
#' nothing learned from held-out rows leaks into the model.
#'
#' @section Construction:
#' `Pipeline$new(steps)`
#'
#' `steps` is a list of estimators, optionally named, that ends with a
#' classifier or regressor. The objects you pass in are cloned, never modified.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$clone()` and, when the last
#' step is a classifier, `$predict_proba(X)`.
#'
#' @section Fitted attributes:
#' `steps_` (the fitted steps, with any names you gave) and, for classifiers,
#' `classes_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' model <- Pipeline$new(list(
#'   scale = StandardScaler$new(),
#'   pca = PCA$new(n_components = 2),
#'   classify = LogisticRegression$new()
#' ))
#' model$fit(iris[, 1:4], iris$Species)
#' model$score(iris[, 1:4], iris$Species)
#' model$steps_$pca$explained_variance_ratio_
Pipeline <- list(new = function(steps) {
  n <- length(steps)
  ok <- is.list(steps) && n >= 1 && is.function(steps[[n]]$predict) &&
    all(vapply(steps[-n], function(s) is.function(s$transform), NA))
  if (!ok) {
    stop("steps must be a list of transformers ending with a model",
         call. = FALSE)
  }
  obj <- structure(new.env(parent = emptyenv()), class = "sklearnR_pipeline")
  obj$steps <- steps
  obj$classifier <- steps[[n]]$classifier
  obj$clone <- function() Pipeline$new(lapply(steps, function(s) s$clone()))
  obj$fit <- function(X, y) {
    fresh <- lapply(steps, function(s) s$clone())
    for (i in seq_len(n - 1)) X <- fresh[[i]]$fit_transform(X, y)
    fresh[[n]]$fit(X, y)
    obj$steps_ <- fresh
    if (obj$classifier) obj$classes_ <- fresh[[n]]$classes_
    invisible(obj)
  }
  apply_steps <- function(X) {
    if (is.null(obj$steps_)) stop("Call fit first", call. = FALSE)
    for (i in seq_len(n - 1)) X <- obj$steps_[[i]]$transform(X)
    X
  }
  obj$predict <- function(X) {
    X <- apply_steps(X)
    obj$steps_[[n]]$predict(X)
  }
  if (obj$classifier) {
    obj$predict_proba <- function(X) {
      X <- apply_steps(X)
      obj$steps_[[n]]$predict_proba(X)
    }
  }
  obj$score <- function(X, y) {
    X <- apply_steps(X)
    obj$steps_[[n]]$score(X, y)
  }
  obj
})

#' @export
print.sklearnR_pipeline <- function(x, ...) {
  cat("Pipeline with", length(x$steps), "steps\n")
  for (i in seq_along(x$steps)) {
    label <- names(x$steps)[i]
    cat("  ", if (is.null(label) || !nzchar(label)) i else label, ": ", sep = "")
    print(x$steps[[i]])
  }
  invisible(x)
}
