#' Chain transformers and a final model
#'
#' Fits each transformer on the output of the previous one, then fits the final
#' model. Prediction applies the fitted transformers without refitting them, so
#' nothing learned from held-out rows leaks into the model.
#'
#' @section Construction:
#' `Pipeline$new(steps)`
#'
#' `steps` is a list of estimators that ends with a classifier or regressor,
#' or a list of transformers only, which makes the pipeline a transformer with
#' `$transform(X)` and `$fit_transform(X, y = NULL)` (for example to impute and
#' then encode inside a [ColumnTransformer]).
#' Steps without a name are called after their class in lower case, for example
#' `standardscaler`. The objects you pass in are cloned, never modified.
#'
#' @section Methods:
#' `$fit(X, y)`, `$clone()` and, when the last step has them, `$predict(X)`,
#' `$score(X, y)`, `$predict_proba(X)`, `$predict_log_proba(X)`,
#' `$decision_function(X)`, `$score_samples(X)`, `$transform(X)`,
#' `$fit_transform(X, y)` and `$fit_predict(X, y)`. When every step can be
#' undone there is `$inverse_transform(X)`.
#'
#' `$get_feature_names_out()` follows the feature names through the steps. It is
#' an error if a step, such as a final classifier, has no output names.
#'
#' `$set_params(...)` changes settings for the next fit. Join a step and its
#' parameter with two underscores, as in `$set_params(pca__n_components = 3)`,
#' or replace a whole step by name.
#'
#' @section Fitted attributes:
#' `steps_` (the fitted steps, by name) and, for classifiers,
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
  steps <- check_steps(steps)
  n <- length(steps)
  obj <- structure(new.env(parent = emptyenv()), class = "sklearnR_pipeline")
  obj$steps <- lapply(steps, function(s) s$clone())
  obj$classifier <- steps[[n]]$classifier
  obj$clone <- function() Pipeline$new(obj$steps)
  obj$set_params <- function(...) {
    new <- named_params(list(...))
    # change a copy, so that a rejected setting leaves the pipeline as it was
    steps <- lapply(obj$steps, function(s) s$clone())
    whole <- names(new) %in% names(steps)
    for (key in names(new)[whole]) steps[[key]] <- new[[key]]$clone()
    for (key in names(new)[!whole]) {
      at <- regexpr("__", key, fixed = TRUE)
      step <- substr(key, 1, at - 1)
      if (at < 1 || !step %in% names(steps)) {
        stop("The pipeline has no parameter '", key, "'. Use step__parameter ",
             "with one of these steps: ", paste(names(steps), collapse = ", "),
             call. = FALSE)
      }
      value <- stats::setNames(new[key], substring(key, at + 2))
      do.call(steps[[step]]$set_params, value)
    }
    obj$steps <- check_steps(steps)
    set_kind()
    invisible(obj)
  }
  obj$fit <- function(X, y = NULL) {
    fit_all(X, y)
    invisible(obj)
  }
  fit_all <- function(X, y) {
    fresh <- lapply(obj$steps, function(s) s$clone())
    for (i in seq_len(n - 1)) X <- fresh[[i]]$fit_transform(X, y)
    out <- if (obj$kind == "transformer") {
      fresh[[n]]$fit_transform(X, y)
    } else {
      fresh[[n]]$fit(X, y)
      NULL
    }
    obj$steps_ <- fresh
    obj$classes_ <- fresh[[n]]$classes_
    set_methods()
    out
  }
  apply_steps <- function(X) {
    if (is.null(obj$steps_)) stop("Call fit first", call. = FALSE)
    for (i in seq_len(n - 1)) X <- obj$steps_[[i]]$transform(X)
    X
  }
  predict_fn <- function(X) {
    X <- apply_steps(X)
    obj$steps_[[n]]$predict(X)
  }
  fitted <- function() {
    if (is.null(obj$steps_)) stop("Call fit first", call. = FALSE)
    obj$steps_
  }
  set_methods <- function() {
    # until the next fit, a fitted pipeline answers with the steps it has
    steps <- obj$steps_ %||% obj$steps
    offer_methods(obj, steps[[n]], function(method) {
      force(method)
      function(X, ...) {
        X <- apply_steps(X)
        obj$steps_[[n]][[method]](X, ...)
      }
    }, c("score", "predict_proba", "predict_log_proba", "decision_function",
         "score_samples", "transform"))
    obj$fit_transform <- if (is.function(steps[[n]]$transform)) {
      function(X, y = NULL) {
        out <- fit_all(X, y)
        if (obj$kind == "transformer") out else obj$transform(X)
      }
    }
    obj$fit_predict <- if (is.function(steps[[n]]$fit_predict)) {
      function(X, y = NULL) {
        fit_all(X, y)
        X <- apply_steps(X)
        last <- obj$steps_[[n]]
        if (is.null(last$labels_)) last$predict(X) else last$labels_
      }
    }
    invertible <- all(vapply(steps, function(s) {
      is.function(s$inverse_transform)
    }, NA))
    obj$inverse_transform <- if (invertible) function(X) {
      force(X)
      for (step in rev(fitted())) X <- step$inverse_transform(X)
      X
    }
  }
  set_kind <- function() {
    last <- obj$steps[[n]]
    obj$kind <- if (is.function(last$predict)) "model" else "transformer"
    # a pipeline of transformers is itself a transformer
    obj$classifier <- obj$kind == "model" && isTRUE(last$classifier)
    obj$predict <- if (obj$kind == "model") predict_fn
    set_methods()
  }
  obj$.names_out <- function(names) {
    for (step in names(fitted())) {
      s <- obj$steps_[[step]]
      names <- if (is.function(s$.names_out)) s$.names_out(names) else
        if (is.function(s$get_feature_names_out)) s$get_feature_names_out() else
          stop("The step ", step, " has no get_feature_names_out()",
               call. = FALSE)
    }
    names
  }
  obj$get_feature_names_out <- function(input_features = NULL) {
    first <- fitted()[[1]]
    if (!is.null(first$n_features_in_)) {
      input_features <- check_names_in(first, input_features)
    }
    obj$.names_out(input_features)
  }
  set_kind()
  obj
})

# Give `obj` those optional methods that `model` has, and remove the others, so
# that is.function(obj$predict_proba) tells the truth. `delegate(method)`
# returns the function that passes a call on.
offer_methods <- function(obj, model, delegate, methods) {
  for (method in methods) {
    obj[[method]] <- if (is.function(model[[method]])) delegate(method)
  }
}

check_steps <- function(steps) {
  n <- length(steps)
  ok <- is.list(steps) && n >= 1 && all(vapply(steps, is.environment, NA)) &&
    (is.function(steps[[n]]$predict) || is.function(steps[[n]]$transform)) &&
    all(vapply(steps[-n], function(s) is.function(s$transform), NA))
  if (!ok) {
    stop("steps must be a list of transformers, optionally ending with a model",
         call. = FALSE)
  }
  given <- names(steps)
  if (is.null(given)) given <- character(n)
  blank <- !nzchar(given)
  auto <- vapply(steps, function(s) tolower(s$name %||% class(s)[1]), "")[blank]
  repeated <- auto %in% auto[duplicated(auto)]
  count <- stats::ave(seq_along(auto), auto, FUN = seq_along)
  auto[repeated] <- paste0(auto, "-", count)[repeated]
  given[blank] <- auto
  if (anyDuplicated(given) || any(grepl("__", given, fixed = TRUE))) {
    stop("Step names must be unique and must not contain two underscores",
         call. = FALSE)
  }
  stats::setNames(steps, given)
}

`%||%` <- function(a, b) if (is.null(a)) b else a

#' @export
print.sklearnR_pipeline <- function(x, ...) {
  cat("Pipeline with", length(x$steps), "steps\n")
  for (name in names(x$steps)) {
    cat("  ", name, ": ", param_label(x$steps[[name]]), "\n", sep = "")
  }
  invisible(x)
}
