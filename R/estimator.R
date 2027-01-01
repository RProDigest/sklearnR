# Shared machinery for every estimator.
#
# An estimator is an environment, so $fit() updates it in place as in Python.
# `fit` receives (X, y, params) and returns a named list of fitted attributes.
# They are stored only when fitting succeeds, so a failed refit keeps the
# previous model. `transform`, `predict`, `predict_proba` and
# `decision_function` receive (self, X). `input` validates X and returns the
# form those functions expect.
#
# `kind` is "transformer", "regressor", "classifier", "clusterer" or
# "unsupervised" (fit only; methods come from `extra`). A
# classifier without `predict_proba` predicts from `decision_function`; one with
# its own `predict` (returning class indices) uses that instead. `targets` is
# "single" or "multi" (a numeric matrix of responses is also accepted).
# `unlabeled = TRUE` lets a classifier take NA (or -1 in a numeric target) for
# rows without a label, as scikit-learn's semi-supervised models do.
new_estimator <- function(name, kind, params, fit, transform = NULL,
                          predict = NULL, predict_proba = NULL,
                          input = features, decision_function = NULL,
                          targets = "single", unlabeled = FALSE,
                          extra = NULL, weighted = FALSE) {
  spec <- list(fit = fit, transform = transform, predict = predict,
               predict_proba = predict_proba, input = input,
               decision_function = decision_function, targets = targets,
               unlabeled = unlabeled, extra = extra, weighted = weighted)
  obj <- structure(new.env(parent = emptyenv()), class = "sklearnR_estimator")
  obj$name <- name
  obj$params <- params
  obj$classifier <- kind == "classifier"
  obj$kind <- kind
  obj$clone <- function() {
    do.call(new_estimator, c(list(name, kind, obj$params), spec))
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
  obj$fit <- function(X, y = NULL, sample_weight = NULL) {
    X <- input(X)
    if (!is.null(sample_weight)) {
      if (!weighted) {
        stop(name, " does not take sample_weight", call. = FALSE)
      }
      sample_weight <- check_sample_weight(sample_weight, nrow(X))
    }
    if (kind %in% c("regressor", "classifier")) {
      if (targets == "multi" && is.matrix(y)) {
        if (nrow(y) != nrow(X) || !is.numeric(y) || any(!is.finite(y))) {
          stop("Expected one complete numeric target row per row", call. = FALSE)
        }
      } else if (unlabeled) {
        if (!is.atomic(y) || !is.null(dim(y)) || length(y) != nrow(X)) {
          stop("Expected one target per row", call. = FALSE)
        }
      } else {
        check_target(X, y)
      }
    }
    if (kind == "regressor") check_numeric_target(y)
    labels <- NULL
    if (kind == "classifier") {
      if (unlabeled) {
        known <- !is.na(y) & !(is.numeric(y) & y %in% -1)
        labels <- class_labels(y[known])
        y <- factor(ifelse(known, as.character(y), NA),
                    levels = as.character(labels))
      } else {
        labels <- class_labels(y)
        y <- factor(y, levels = labels)
      }
      if (length(labels) < 2) {
        stop("A classifier needs at least two classes", call. = FALSE)
      }
    }
    fitted <- if (weighted) fit(X, y, obj$params, sample_weight) else
      fit(X, y, obj$params)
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
  obj$check_input <- check
  finish <- function() {
    if (!is.null(extra)) extra(obj, check)
    shared_methods(obj, check)
    obj
  }
  if (kind == "transformer") {
    obj$transform <- function(X) transform(obj, check(X))
    obj$fit_transform <- function(X, y = NULL) obj$fit(X, y)$transform(X)
    return(finish())
  }
  if (kind == "unsupervised") return(finish())
  if (kind == "clusterer") {
    obj$fit_predict <- function(X, y = NULL) obj$fit(X)$labels_
    if (!is.null(predict)) obj$predict <- function(X) predict(obj, check(X))
    if (!is.null(transform)) {
      obj$transform <- function(X) transform(obj, check(X))
      obj$fit_transform <- function(X, y = NULL) obj$fit(X)$transform(X)
    }
    return(finish())
  }
  if (!is.null(decision_function)) {
    obj$decision_function <- function(X) decision_function(obj, check(X))
  }
  if (kind == "classifier") {
    if (!is.null(predict_proba)) {
      obj$predict_proba <- function(X) {
        p <- predict_proba(obj, check(X))
        dimnames(p) <- list(rownames(p), obj$classes_)
        p
      }
    }
    obj$predict <- function(X) {
      if (!is.null(predict)) return(obj$classes_[predict(obj, check(X))])
      if (is.null(predict_proba)) {
        d <- as.matrix(obj$decision_function(X))
        if (ncol(d) == 1) return(obj$classes_[(d[, 1] > 0) + 1])
        return(obj$classes_[max.col(d, ties.method = "first")])
      }
      obj$classes_[max.col(obj$predict_proba(X), ties.method = "first")]
    }
    obj$score <- function(X, y, sample_weight = NULL) {
      p <- obj$predict(X)
      if (is.null(sample_weight)) return(accuracy_score(y, p))
      w <- check_sample_weight(sample_weight, length(y))
      sum(w * (as.character(y) == as.character(p))) / sum(w)
    }
  } else {
    obj$predict <- function(X) predict(obj, check(X))
    obj$score <- function(X, y, sample_weight = NULL) {
      p <- obj$predict(X)
      if (!is.null(sample_weight)) {
        w <- check_sample_weight(sample_weight, NROW(y))
        return(weighted_r2(y, p, w))
      }
      if (is.matrix(y)) return(mean(vapply(seq_len(ncol(y)), function(j)
        r2_score(y[, j], as.matrix(p)[, j]), 0)))
      r2_score(y, p)
    }
  }
  finish()
}

# For predictors that are transformers too, as scikit-learn's TransformerMixin
add_fit_transform <- function(obj) {
  obj$fit_transform <- function(X, y = NULL) obj$fit(X, y)$transform(X)
}

# A method that exists only while available() is TRUE, like scikit-learn's
# available_if: obj$name is NULL otherwise, also after set_params()
method_if <- function(obj, name, available, method) {
  force(method)
  makeActiveBinding(name, function() if (available()) method, obj)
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
  if (inherits(value, "sklearnR_column_transformer")) {
    shown <- vapply(value$params$transformers, function(t) {
      paste0(t[[1]], " = ", if (is.character(t[[2]])) t[[2]] else
        param_label(t[[2]]))
    }, "")
    return(paste0("ColumnTransformer(", paste(shown, collapse = ", "), ")"))
  }
  if (is.environment(value)) return(paste0("<", class(value)[1], ">"))
  paste(deparse(value), collapse = "")
}

#' @export
print.sklearnR_estimator <- function(x, ...) {
  cat(param_label(x), "\n", sep = "")
  invisible(x)
}

check_sample_weight <- function(w, n) {
  if (!is.numeric(w) || length(w) != n || any(!is.finite(w)) || any(w < 0) ||
      sum(w) <= 0) {
    stop("sample_weight must be one non-negative number per row, not all ",
         "zero", call. = FALSE)
  }
  as.double(w)
}

weighted_r2 <- function(y, p, w) {
  r2 <- function(a, b) {
    m <- sum(w * a) / sum(w)
    1 - sum(w * (a - b)^2) / sum(w * (a - m)^2)
  }
  if (is.matrix(y)) {
    p <- as.matrix(p)
    return(mean(vapply(seq_len(ncol(y)), function(j) r2(y[, j], p[, j]), 0)))
  }
  r2(y, p)
}

# Weighted least squares as scikit-learn does it: centre with weighted means,
# scale rows by the square root of the weights, solve without an intercept
weighted_lsq <- function(X, y, w, fit_intercept, solve) {
  w <- w %||% rep(1, nrow(X))
  x_mean <- if (fit_intercept) colSums(X * w) / sum(w) else numeric(ncol(X))
  y_mean <- if (!fit_intercept) 0 else if (is.matrix(y)) {
    colSums(y * w) / sum(w)
  } else sum(w * y) / sum(w)
  r <- sqrt(w)
  Xs <- sweep(X, 2, x_mean) * r
  ys <- if (is.matrix(y)) sweep(y, 2, y_mean) * r else (y - y_mean) * r
  list(fit = solve(Xs, ys), x_mean = x_mean, y_mean = y_mean)
}
