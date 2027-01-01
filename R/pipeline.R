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
#' `$fit(X, y)`, `$predict(X)`, `$clone()` and, when the last step has them,
#' `$score(X, y)`, `$predict_proba(X)` and `$decision_function(X)`.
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
    if (obj$kind == "model") set_methods()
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
  set_methods <- function() {
    # until the next fit, a fitted pipeline answers with the model it has
    offer_methods(obj, (obj$steps_ %||% obj$steps)[[n]], function(method) {
      force(method)
      function(X, ...) {
        X <- apply_steps(X)
        obj$steps_[[n]][[method]](X, ...)
      }
    })
  }
  set_kind <- function() {
    last <- obj$steps[[n]]
    obj$kind <- if (is.function(last$predict)) "model" else "transformer"
    if (obj$kind == "transformer") {
      # a pipeline of transformers is itself a transformer
      obj$classifier <- FALSE
      obj$predict <- obj$score <- NULL
      obj$predict_proba <- obj$decision_function <- NULL
      obj$transform <- function(X) {
        X <- apply_steps(X)
        obj$steps_[[n]]$transform(X)
      }
      obj$fit_transform <- function(X, y = NULL) fit_all(X, y)
      obj$get_feature_names_out <- function(input_features = NULL) {
        if (is.null(obj$steps_)) stop("Call fit first", call. = FALSE)
        f <- obj$steps_[[n]]$get_feature_names_out
        if (is.function(f)) f() else NULL
      }
      return(invisible())
    }
    obj$transform <- obj$fit_transform <- obj$get_feature_names_out <- NULL
    obj$predict <- predict_fn
    obj$classifier <- obj$steps[[n]]$classifier
    set_methods()
  }
  set_kind()
  obj
})

# Give `obj` those optional methods that `model` has, and remove the others, so
# that is.function(obj$predict_proba) tells the truth. `delegate(method)`
# returns the function that passes a call on.
offer_methods <- function(obj, model, delegate,
                          methods = c("score", "predict_proba",
                                      "decision_function")) {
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
