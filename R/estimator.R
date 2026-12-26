# Shared machinery for every estimator.
#
# An estimator is an environment, so $fit() updates it in place as in Python.
# `fit` receives (X, y, params) and returns a named list of fitted attributes.
# They are stored only when fitting succeeds, so a failed refit keeps the
# previous model. `transform`, `predict` and `predict_proba` receive (self, X).
new_estimator <- function(name, kind, params, fit, transform = NULL,
                          predict = NULL, predict_proba = NULL) {
  obj <- structure(new.env(parent = emptyenv()), class = "sklearnR_estimator")
  obj$name <- name
  obj$params <- params
  obj$classifier <- kind == "classifier"
  obj$clone <- function() {
    new_estimator(name, kind, params, fit, transform, predict, predict_proba)
  }
  obj$fit <- function(X, y = NULL) {
    X <- features(X)
    if (kind != "transformer") check_target(X, y)
    if (kind == "regressor") check_numeric_target(y)
    if (kind == "classifier") {
      labels <- class_labels(y)
      if (length(labels) < 2) {
        stop("A classifier needs at least two classes", call. = FALSE)
      }
      y <- factor(y, levels = labels)
    }
    fitted <- fit(X, y, params)
    rm(list = grep("_$", ls(obj), value = TRUE), envir = obj)
    list2env(fitted, envir = obj)
    if (kind == "classifier") obj$classes_ <- labels
    obj$n_features_in_ <- ncol(X)
    obj$feature_names_in_ <- colnames(X)
    invisible(obj)
  }
  check <- function(X) {
    if (is.null(obj$n_features_in_)) stop("Call fit first", call. = FALSE)
    X <- features(X)
    if (ncol(X) != obj$n_features_in_ ||
        !identical(colnames(X), obj$feature_names_in_)) {
      stop("Feature count, names or order changed", call. = FALSE)
    }
    X
  }
  if (kind == "transformer") {
    obj$transform <- function(X) transform(obj, check(X))
    obj$fit_transform <- function(X, y = NULL) obj$fit(X, y)$transform(X)
    return(obj)
  }
  if (kind == "classifier") {
    obj$predict_proba <- function(X) {
      p <- predict_proba(obj, check(X))
      dimnames(p) <- list(rownames(p), obj$classes_)
      p
    }
    obj$predict <- function(X) {
      obj$classes_[max.col(obj$predict_proba(X), ties.method = "first")]
    }
    obj$score <- function(X, y) accuracy_score(y, obj$predict(X))
  } else {
    obj$predict <- function(X) predict(obj, check(X))
    obj$score <- function(X, y) r2_score(y, obj$predict(X))
  }
  obj
}

#' @export
print.sklearnR_estimator <- function(x, ...) {
  shown <- vapply(x$params, function(p) paste(deparse(p), collapse = ""), "")
  cat(x$name, "(", paste(names(shown), shown, sep = " = ", collapse = ", "),
      ")\n", sep = "")
  invisible(x)
}
