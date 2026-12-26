# Shared machinery for every estimator.
#
# An estimator is an environment, so $fit() updates it in place as in Python.
# `fit` receives (X, y, params) and returns a named list of fitted attributes.
# They are stored only when fitting succeeds, so a failed refit keeps the
# previous model. `transform`, `predict` and `predict_proba` receive (self, X).
# `input` validates X and returns the form those functions expect.
new_estimator <- function(name, kind, params, fit, transform = NULL,
                          predict = NULL, predict_proba = NULL,
                          input = features) {
  obj <- structure(new.env(parent = emptyenv()), class = "sklearnR_estimator")
  obj$name <- name
  obj$params <- params
  obj$classifier <- kind == "classifier"
  obj$clone <- function() {
    new_estimator(name, kind, obj$params, fit, transform, predict,
                  predict_proba, input)
  }
  obj$set_params <- function(...) {
    new <- named_params(list(...))
    unknown <- setdiff(names(new), names(obj$params))
    if (length(unknown)) {
      stop(name, " has no parameter '", unknown[1], "'. ",
           if (length(obj$params)) {
             paste("Choose from:", paste(names(obj$params), collapse = ", "))
           } else "It takes none", call. = FALSE)
    }
    params <- obj$params
    for (key in names(new)) params[key] <- list(new[[key]])   # keeps NULL
    obj$params <- params
    invisible(obj)
  }
  obj$fit <- function(X, y = NULL) {
    X <- input(X)
    if (kind != "transformer") check_target(X, y)
    if (kind == "regressor") check_numeric_target(y)
    if (kind == "classifier") {
      labels <- class_labels(y)
      if (length(labels) < 2) {
        stop("A classifier needs at least two classes", call. = FALSE)
      }
      y <- factor(y, levels = labels)
    }
    fitted <- fit(X, y, obj$params)
    rm(list = grep("_$", ls(obj), value = TRUE), envir = obj)
    list2env(fitted, envir = obj)
    if (kind == "classifier") obj$classes_ <- labels
    obj$n_features_in_ <- ncol(X)
    obj$feature_names_in_ <- colnames(X)
    invisible(obj)
  }
  check <- function(X) {
    if (is.null(obj$n_features_in_)) stop("Call fit first", call. = FALSE)
    X <- input(X)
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

named_params <- function(params) {
  if (length(params) && (is.null(names(params)) || !all(nzchar(names(params))) ||
                         anyDuplicated(names(params)))) {
    stop("Parameters must be uniquely named", call. = FALSE)
  }
  params
}

# How a parameter value is shown in printed estimators and in cv_results_
param_label <- function(value) {
  if (inherits(value, "sklearnR_estimator")) {
    shown <- vapply(value$params, param_label, "")
    return(paste0(value$name, "(",
                  paste(names(shown), shown, sep = " = ", collapse = ", "), ")"))
  }
  if (is.environment(value)) return(paste0("<", class(value)[1], ">"))
  paste(deparse(value), collapse = "")
}

#' @export
print.sklearnR_estimator <- function(x, ...) {
  cat(param_label(x), "\n", sep = "")
  invisible(x)
}
