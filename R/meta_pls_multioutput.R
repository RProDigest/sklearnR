#' Error-correcting output codes
#'
#' Multiclass classification by error-correcting output codes, following
#' `sklearn.multiclass.OutputCodeClassifier`. Each class gets a random code
#' word of `floor(n_classes * code_size)` bits; one binary model is fitted
#' per bit, and a row is given the class whose code word is nearest (in
#' Euclidean distance) to the models' outputs.
#'
#' Bits are coded -1/1 and read from `$decision_function()` when the model
#' has one, otherwise 0/1 and read from the positive-class probability
#' (or, for a regressor, its prediction). A bit that is the same for every
#' class is a constant. A whole-number `random_state` gives the code book
#' NumPy's `RandomState` would draw, so it matches scikit-learn's; `NULL`
#' uses R's generator.
#'
#' @section Construction:
#' `OutputCodeClassifier$new(estimator, code_size = 1.5, random_state = NULL)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `code_book_` (classes by bits), `estimators_` (a fitted model, or the
#' constant bit, per column), `classes_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' ecoc <- OutputCodeClassifier$new(LinearDiscriminantAnalysis$new(),
#'                                  code_size = 2, random_state = 0)
#' ecoc$fit(iris[1:4], iris$Species)$score(iris[1:4], iris$Species)
#' ecoc$code_book_
OutputCodeClassifier <- list(new = function(estimator, code_size = 1.5,
                                            random_state = NULL) {
  new_estimator(
    "OutputCodeClassifier", "classifier",
    list(estimator = estimator, code_size = code_size,
         random_state = random_state),
    input = identity_input,
    fit = function(X, y, params) {
      base <- mp_check_base(params$estimator)
      size <- params$code_size
      if (!is.numeric(size) || length(size) != 1 || !is.finite(size) ||
          size <= 0) {
        stop("code_size must be a positive number", call. = FALSE)
      }
      k <- nlevels(y)
      bits <- floor(k * size)
      if (bits < 1) {
        stop("code_size is too small: n_classes * code_size must be at ",
             "least 1", call. = FALSE)
      }
      if (!is.null(params$random_state)) numpy_state(params$random_state)
      draws <- mp_uniform_stream(params$random_state)(k * bits)
      book <- matrix(draws, k, bits, byrow = TRUE)
      low <- if (is.function(base$decision_function)) -1 else 0
      book <- ifelse(book > 0.5, 1, low)
      dimnames(book) <- list(levels(y), NULL)
      Y <- book[as.integer(y), , drop = FALSE]
      models <- lapply(seq_len(bits), function(j) {
        target <- Y[, j]
        if (length(unique(target)) == 1) return(target[1])
        base$clone()$fit(X, target)
      })
      list(code_book_ = book, estimators_ = models)
    },
    predict = function(self, X) {
      force(X)
      S <- vapply(self$estimators_, function(m) mp_binary_output(m, X),
                  numeric(nrow(X)))
      S <- matrix(S, nrow(X))
      book <- unname(self$code_book_)
      D <- outer(rowSums(S^2), rowSums(book^2), "+") - 2 * tcrossprod(S, book)
      max.col(-D, ties.method = "first")
    }
  )
})

mp_check_base <- function(estimator) {
  ok <- is.environment(estimator) &&
    all(vapply(c("fit", "predict", "clone"),
               function(m) is.function(estimator[[m]]), TRUE))
  if (!ok) {
    stop("estimator must be an sklearnR estimator or pipeline",
         call. = FALSE)
  }
  estimator
}

# The score scikit-learn's _predict_binary takes from a binary model
mp_binary_output <- function(model, X) {
  if (is.numeric(model)) return(rep(model, nrow(X)))
  if (identical(model$kind, "regressor")) return(as.vector(model$predict(X)))
  if (is.function(model$decision_function)) {
    return(as.vector(model$decision_function(X)))
  }
  model$predict_proba(X)[, 2]
}

#' Classifier and regressor chains
#'
#' Multi-output models that feed each output to the models after it,
#' following `sklearn.multioutput.ClassifierChain` and `RegressorChain`. One
#' copy of `estimator` is fitted per column of `Y`, in the chain order; each
#' sees `X` plus the columns before it in the chain. In training those extra
#' columns are the true targets (`cv = NULL`) or, with `cv` a number of
#' folds or a splitter, out-of-fold predictions as from
#' `cross_val_predict()` (unshuffled [StratifiedKFold] for classifiers and
#' [KFold] for regressors when `cv` is a number). At prediction time they are
#' the chain's own outputs: from `chain_method` for `ClassifierChain`
#' (`"predict"`, `"predict_proba"`, `"predict_log_proba"` or
#' `"decision_function"`, or several, taking the first the model has; the
#' probability methods give the positive class and need two classes per
#' output), and predictions for `RegressorChain`.
#'
#' `order` is `NULL` (the columns as given), a permutation of column numbers
#' counted from 1 (scikit-learn counts from 0), or `"random"`. A whole-number
#' `random_state` gives the random order NumPy's `RandomState` would draw;
#' `NULL` uses R's generator.
#'
#' @section Construction:
#' `ClassifierChain$new(estimator, order = NULL, cv = NULL,
#' chain_method = "predict", random_state = NULL)`
#'
#' `RegressorChain$new(estimator, order = NULL, cv = NULL,
#' random_state = NULL)`
#'
#' @section Methods:
#' `$fit(X, Y)` (`Y` a numeric matrix or data frame, one column per output),
#' `$predict(X)` (a matrix in the column order of `Y`), `$score(X, Y)`
#' (subset accuracy for `ClassifierChain`, R squared averaged over outputs for
#' `RegressorChain`), `$set_params(...)` and `$clone()`. `ClassifierChain`
#' also has `$predict_proba(X)` and `$decision_function(X)` (positive-class
#' values, one column per output) when its model has them.
#'
#' @section Fitted attributes:
#' `estimators_` (in chain order), `order_` (column numbers from 1),
#' `classes_` (`ClassifierChain`, a list in chain order), `chain_method_`
#' (`ClassifierChain`), `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name chains
#' @examples
#' X <- scale(as.matrix(mtcars[c("mpg", "disp", "hp", "wt")]))
#' Y <- as.matrix(mtcars[c("vs", "am")])
#' chain <- ClassifierChain$new(LogisticRegression$new(), order = c(2, 1))
#' head(chain$fit(X, Y)$predict_proba(X))
#' reg <- RegressorChain$new(LinearRegression$new())
#' X <- mtcars[c("wt", "hp")]
#' head(reg$fit(X, as.matrix(mtcars[c("mpg", "qsec")]))$predict(X))
NULL

#' @rdname chains
#' @format NULL
#' @usage NULL
#' @export
ClassifierChain <- list(new = function(estimator, order = NULL, cv = NULL,
                                       chain_method = "predict",
                                       random_state = NULL) {
  mp_chain("ClassifierChain", TRUE,
           list(estimator = estimator, order = order, cv = cv,
                chain_method = chain_method, random_state = random_state))
})

#' @rdname chains
#' @format NULL
#' @usage NULL
#' @export
RegressorChain <- list(new = function(estimator, order = NULL, cv = NULL,
                                      random_state = NULL) {
  mp_chain("RegressorChain", FALSE,
           list(estimator = estimator, order = order, cv = cv,
                random_state = random_state))
})

mp_chain_targets <- function(Y, n) {
  if (is.data.frame(Y)) {
    if (!all(vapply(Y, is.numeric, TRUE))) {
      stop("Y must be numeric", call. = FALSE)
    }
    Y <- as.matrix(Y)
  }
  if (!is.matrix(Y) || !is.numeric(Y) || nrow(Y) != n || ncol(Y) < 1 ||
      any(!is.finite(Y))) {
    stop("Y must be a complete numeric matrix with one row per row of X",
         call. = FALSE)
  }
  Y
}

mp_chain_order <- function(order, q, random_state) {
  if (is.null(order)) return(seq_len(q))
  if (identical(order, "random")) {
    if (!is.null(random_state)) numpy_state(random_state)
    return(make_shuffler(random_state)(seq_len(q) - 1L) + 1L)
  }
  if (!is.numeric(order) || length(order) != q ||
      !identical(sort(as.integer(order)), seq_len(q)) ||
      any(order != floor(order))) {
    stop("order must be NULL, \"random\" or a permutation of 1 to ", q,
         call. = FALSE)
  }
  as.integer(order)
}

mp_chain_method <- function(estimator, methods) {
  allowed <- c("predict", "predict_proba", "predict_log_proba",
               "decision_function")
  if (!is.character(methods) || !length(methods) ||
      !all(methods %in% allowed)) {
    stop("chain_method must be one or more of ",
         paste0("\"", allowed, "\"", collapse = ", "), call. = FALSE)
  }
  has <- function(m) {
    if (m == "predict_log_proba") m <- "predict_proba"
    is.function(estimator[[m]])
  }
  found <- Filter(has, methods)
  if (!length(found)) {
    stop("The estimator has none of the chain_method responses: ",
         paste(methods, collapse = ", "), call. = FALSE)
  }
  found[[1]]
}

# One response per row, as scikit-learn's _get_response_values gives it
mp_response <- function(model, X, method) {
  if (method == "predict") return(as.vector(model$predict(X)))
  if (method == "decision_function") {
    d <- model$decision_function(X)
    if (!is.null(dim(d)) && ncol(d) > 1) {
      stop("decision_function needs two classes per output", call. = FALSE)
    }
    return(as.vector(d))
  }
  p <- model$predict_proba(X)
  if (ncol(p) != 2) {
    stop(method, " needs two classes per output", call. = FALSE)
  }
  if (method == "predict_log_proba") log(p[, 2]) else p[, 2]
}

# Out-of-fold responses, as cross_val_predict() gives them
mp_cv_predict <- function(estimator, X, y, cv, classifier, method) {
  folds <- make_folds(cv, classifier, X, y)
  out <- numeric(nrow(X))
  seen <- logical(nrow(X))
  for (fold in folds) {
    if (any(seen[fold$test])) {
      stop("cv must give each row to one test fold", call. = FALSE)
    }
    m <- estimator$clone()$fit(X[fold$train, , drop = FALSE], y[fold$train])
    out[fold$test] <- mp_response(m, X[fold$test, , drop = FALSE], method)
    seen[fold$test] <- TRUE
  }
  if (!all(seen)) {
    stop("cv must give every row to a test fold", call. = FALSE)
  }
  out
}

mp_chain <- function(name, classify, params) {
  new_estimator(
    name, "unsupervised", params,
    fit = function(X, Y, params) {
      base <- mp_check_base(params$estimator)
      q <- ncol(Y)
      order <- mp_chain_order(params$order, q, params$random_state)
      method <- if (classify) {
        mp_chain_method(base, params$chain_method)
      } else "predict"
      extra_names <- if (is.null(colnames(X))) NULL else
        utils::tail(make.unique(c(colnames(X), paste0("chain_", order))), q)
      aug <- if (is.null(params$cv)) Y[, order, drop = FALSE] else
        matrix(0, nrow(X), q)
      dimnames(aug) <- list(NULL, extra_names)
      models <- vector("list", q)
      for (j in seq_len(q)) {
        Xj <- cbind(X, aug[, seq_len(j - 1), drop = FALSE])
        y <- Y[, order[j]]
        models[[j]] <- base$clone()$fit(Xj, y)
        if (!is.null(params$cv) && j < q) {
          aug[, j] <- mp_cv_predict(base, Xj, y, params$cv, classify, method)
        }
      }
      out <- list(estimators_ = models, order_ = order,
                  chain_names_ = extra_names, chain_method_ = method,
                  y_names_ = colnames(Y))
      if (classify) {
        out$classes_ <- lapply(models, function(m) m$classes_)
      } else {
        out$chain_method_ <- NULL
      }
      out
    },
    extra = function(obj, check) {
      fit <- obj$fit
      obj$fit <- function(X, Y) {
        Y <- mp_chain_targets(Y, nrow(as.matrix(X)))
        fit(X, Y)
      }
      chain_output <- function(X, output) {
        X <- check(X)
        q <- length(obj$estimators_)
        feature <- out <- matrix(0, nrow(X), q)
        colnames(feature) <- obj$chain_names_
        method <- if (is.null(obj$chain_method_)) "predict" else
          obj$chain_method_
        for (j in seq_len(q)) {
          Xj <- cbind(X, feature[, seq_len(j - 1), drop = FALSE])
          m <- obj$estimators_[[j]]
          feature[, j] <- mp_response(m, Xj, method)
          out[, j] <- if (output == method) feature[, j] else
            mp_response(m, Xj, output)
        }
        out <- out[, order(obj$order_), drop = FALSE]
        colnames(out) <- obj$y_names_
        out
      }
      obj$predict <- function(X) chain_output(X, "predict")
      if (classify) {
        response <- function(method) {
          function(X) {
            if (!is.null(obj$estimators_) &&
                !is.function(obj$estimators_[[1]][[method]])) {
              stop("The chain's estimator has no ", method, call. = FALSE)
            }
            chain_output(X, method)
          }
        }
        obj$predict_proba <- response("predict_proba")
        obj$predict_log_proba <- function(X) log(obj$predict_proba(X))
        obj$decision_function <- response("decision_function")
        obj$score <- function(X, Y) {
          Y <- mp_chain_targets(Y, nrow(as.matrix(X)))
          mean(apply(unname(obj$predict(X)) == unname(Y), 1, all))
        }
      } else {
        obj$score <- function(X, Y) {
          Y <- mp_chain_targets(Y, nrow(as.matrix(X)))
          p <- obj$predict(X)
          mean(vapply(seq_len(ncol(Y)), function(j) r2_score(Y[, j], p[, j]),
                      0))
        }
      }
    }
  )
}
