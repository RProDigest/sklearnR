#' Multiclass and multi-output strategies
#'
#' Build multiclass or multi-output models from simpler ones, following
#' `sklearn.multiclass` and `sklearn.multioutput`.
#'
#' * `OneVsRestClassifier` fits one binary model per class against all others.
#'   Probabilities are the positive-class probabilities normalised to sum to 1;
#'   prediction picks the largest decision value or probability.
#' * `OneVsOneClassifier` fits one model per pair of classes and predicts by
#'   votes, with ties broken by summed confidences as in scikit-learn.
#' * `MultiOutputRegressor` and `MultiOutputClassifier` fit one model per
#'   column of a target matrix or data frame.
#'
#' @section Construction:
#' `OneVsRestClassifier$new(estimator)`, `OneVsOneClassifier$new(estimator)`,
#' `MultiOutputRegressor$new(estimator)`, `MultiOutputClassifier$new(estimator)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
#' `$clone()`; `$decision_function(X)` for the one-versus models, and
#' `$predict_proba(X)` for `OneVsRestClassifier` (when its model has one)
#' and `MultiOutputClassifier` (a list, one matrix per output).
#'
#' @section Fitted attributes:
#' `estimators_`, `n_features_in_`, `feature_names_in_` and, for the
#' one-versus models, `classes_`.
#'
#' @format NULL
#' @usage NULL
#' @name multiclass
#' @examples
#' ovr <- OneVsRestClassifier$new(LogisticRegression$new())
#' ovr$fit(iris[1:4], iris$Species)$score(iris[1:4], iris$Species)
#' multi <- MultiOutputRegressor$new(Ridge$new())
#' multi$fit(mtcars[c("wt", "hp")], as.matrix(mtcars[c("mpg", "qsec")]))
NULL

binary_score <- function(model, X) {
  if (is.function(model$decision_function)) {
    return(as.vector(model$decision_function(X)))
  }
  model$predict_proba(X)[, 2]
}

#' @rdname multiclass
#' @format NULL
#' @usage NULL
#' @export
OneVsRestClassifier <- list(new = function(estimator) {
  new_estimator(
    "OneVsRestClassifier", "classifier", list(estimator = estimator),
    fit = function(X, y, params) {
      models <- lapply(levels(y), function(k) {
        params$estimator$clone()$fit(X, as.integer(y == k))
      })
      list(estimators_ = models)
    },
    decision_function = function(self, X) {
      d <- matrix(vapply(self$estimators_, function(m) binary_score(m, X),
                         numeric(nrow(X))), nrow(X))
      if (ncol(d) == 2) d[, 2] else d
    },
    predict = function(self, X) {
      d <- matrix(vapply(self$estimators_, function(m) binary_score(m, X),
                         numeric(nrow(X))), nrow(X))
      max.col(d, ties.method = "first")
    },
    extra = function(obj, check) {
      obj$predict_proba <- function(X) {
        X <- check(X)
        p <- matrix(vapply(obj$estimators_, function(m) {
          m$predict_proba(X)[, 2]
        }, numeric(nrow(X))), nrow(X))
        if (ncol(p) == 2) p[, 1] <- 1 - p[, 2] else p <- p / rowSums(p)
        dimnames(p) <- list(NULL, obj$classes_)
        p
      }
    },
    input = identity_input
  )
})

#' @rdname multiclass
#' @format NULL
#' @usage NULL
#' @export
OneVsOneClassifier <- list(new = function(estimator) {
  new_estimator(
    "OneVsOneClassifier", "classifier", list(estimator = estimator),
    fit = function(X, y, params) {
      pairs <- utils::combn(nlevels(y), 2)
      models <- lapply(seq_len(ncol(pairs)), function(c) {
        keep <- as.integer(y) %in% pairs[, c]
        target <- as.integer(as.integer(y)[keep] == pairs[2, c])
        params$estimator$clone()$fit(X[keep, , drop = FALSE], target)
      })
      list(estimators_ = models, pairs_ = pairs)
    },
    decision_function = function(self, X) {
      d <- ovo_decision(self, X)
      if (ncol(d) == 2) d[, 2] else d
    },
    predict = function(self, X) {
      max.col(ovo_decision(self, X), ties.method = "first")
    },
    input = identity_input
  )
})

ovo_decision <- function(self, X) {
  k <- length(self$classes_)
  n <- nrow(X)
  votes <- conf <- matrix(0, n, k)
  for (c in seq_along(self$estimators_)) {
    m <- self$estimators_[[c]]
    i <- self$pairs_[1, c]
    j <- self$pairs_[2, c]
    pred <- as.integer(as.character(m$predict(X)))
    s <- binary_score(m, X)
    conf[, i] <- conf[, i] - s
    conf[, j] <- conf[, j] + s
    votes[, i] <- votes[, i] + (pred == 0)
    votes[, j] <- votes[, j] + (pred == 1)
  }
  votes + conf / (3 * (abs(conf) + 1))
}

multi_targets <- function(y) {
  if (is.data.frame(y)) return(y)
  if (is.matrix(y)) return(as.data.frame(y))
  stop("y must be a matrix or data frame with one column per output",
       call. = FALSE)
}

new_multioutput <- function(name, classify, estimator) {
  new_estimator(
    name, "unsupervised", list(estimator = estimator),
    fit = function(X, y, params) {
      list(estimators_ = lapply(y, function(col) {
        params$estimator$clone()$fit(X, col)
      }))
    },
    input = identity_input,
    extra = function(obj, check) {
      fit <- obj$fit
      obj$fit <- function(X, y) {
        y <- multi_targets(y)
        if (nrow(y) != nrow(as_rows(X)) || anyNA(y)) {
          stop("Expected one complete target row per row", call. = FALSE)
        }
        fit(X, y)
      }
      obj$predict <- function(X) {
        X <- check(X)
        out <- lapply(obj$estimators_, function(m) m$predict(X))
        if (classify) as.data.frame(out) else do.call(cbind, out)
      }
      obj$score <- function(X, y) {
        y <- multi_targets(y)
        p <- obj$predict(X)
        s <- vapply(seq_along(y), function(j) {
          if (classify) accuracy_score(y[[j]], p[[j]]) else
            r2_score(y[[j]], p[, j])
        }, 0)
        if (classify) mean(apply(as.matrix(as.data.frame(p)) ==
                                   as.matrix(y), 1, all)) else mean(s)
      }
      if (classify) {
        obj$predict_proba <- function(X) {
          X <- check(X)
          lapply(obj$estimators_, function(m) m$predict_proba(X))
        }
      }
    }
  )
}

#' @rdname multiclass
#' @format NULL
#' @usage NULL
#' @export
MultiOutputRegressor <- list(new = function(estimator) {
  new_multioutput("MultiOutputRegressor", FALSE, estimator)
})

#' @rdname multiclass
#' @format NULL
#' @usage NULL
#' @export
MultiOutputClassifier <- list(new = function(estimator) {
  new_multioutput("MultiOutputClassifier", TRUE, estimator)
})

#' Semi-supervised classification
#'
#' Learn from partly labelled data, following `sklearn.semi_supervised`.
#' Mark unlabelled rows with `NA` (or, as in scikit-learn, -1 in a numeric
#' target).
#'
#' * `LabelPropagation` spreads labels over an RBF or k-nearest-neighbour
#'   graph, clamping the known labels.
#' * `LabelSpreading` uses the normalised graph Laplacian and lets known labels
#'   change by `alpha`.
#' * `SelfTrainingClassifier` repeatedly fits a classifier and adopts its
#'   confident predictions (probability at least `threshold`) as labels.
#'
#' @section Construction:
#' `LabelPropagation$new(kernel = "rbf", gamma = 20, n_neighbors = 7,
#' max_iter = 1000, tol = 1e-3)`
#'
#' `LabelSpreading$new(kernel = "rbf", gamma = 20, n_neighbors = 7,
#' alpha = 0.2, max_iter = 30, tol = 1e-3)`
#'
#' `SelfTrainingClassifier$new(estimator, threshold = 0.75, max_iter = 10)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`, `$score(X, y)`,
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `transduction_` (labels for the training rows), `label_distributions_`
#' (graph models), `n_iter_`, `estimator_` and `labeled_iter_` (self-training),
#' `classes_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name semi_supervised
#' @examples
#' y <- as.character(iris$Species)
#' y[-c(1, 51, 101)] <- NA
#' lp <- LabelSpreading$new()$fit(iris[1:4], y)
#' mean(lp$transduction_ == iris$Species)
NULL

graph_affinity <- function(A, B, params) {
  if (params$kernel == "rbf") {
    return(exp(-params$gamma * pairwise_distances(A, B, "sqeuclidean")))
  }
  if (params$kernel != "knn") {
    stop("kernel must be \"rbf\" or \"knn\"", call. = FALSE)
  }
  D <- pairwise_distances(A, B)
  k <- params$n_neighbors
  W <- matrix(0, nrow(A), nrow(B))
  nn <- nearest(D, k)
  W[cbind(rep(seq_len(nrow(A)), k), as.vector(nn$index))] <- 1
  W
}

new_label_graph <- function(name, params, spreading) {
  new_estimator(
    name, "classifier", params, unlabeled = TRUE,
    fit = function(X, y, params) {
      stopifnot(is_count(params$max_iter))
      n <- nrow(X)
      k <- nlevels(y)
      known <- !is.na(y)
      W <- graph_affinity(X, X, params)
      if (params$kernel == "knn") W <- (W + t(W)) / 2
      if (spreading) {
        diag(W) <- 0
        deg <- rowSums(W)
        s <- ifelse(deg > 0, 1 / sqrt(deg), 0)
        G <- W * outer(s, s)
        diag(G) <- 0
      } else {
        G <- W / colSums(W)
      }
      Y0 <- matrix(0, n, k)
      Y0[cbind(which(known), as.integer(y[known]))] <- 1
      static <- if (spreading) (1 - params$alpha) * Y0 else Y0
      L <- Y0
      prev <- matrix(0, n, k)
      it <- 0
      for (it in seq_len(params$max_iter)) {
        if (sum(abs(L - prev)) < params$tol) break
        prev <- L
        L <- G %*% L
        if (spreading) {
          L <- params$alpha * L + static
        } else {
          norm <- rowSums(L)
          norm[norm == 0] <- 1
          L <- L / norm
          L[known, ] <- static[known, ]
        }
      }
      norm <- rowSums(L)
      norm[norm == 0] <- 1
      L <- L / norm
      list(label_distributions_ = L, X_ = X,
           transduction_ = levels(y)[max.col(L, ties.method = "first")],
           n_iter_ = it)
    },
    predict_proba = function(self, X) {
      W <- graph_affinity(X, self$X_, self$params)
      p <- W %*% self$label_distributions_
      norm <- rowSums(p)
      norm[norm == 0] <- 1
      p / norm
    }
  )
}

#' @rdname semi_supervised
#' @format NULL
#' @usage NULL
#' @export
LabelPropagation <- list(new = function(kernel = "rbf", gamma = 20,
                                        n_neighbors = 7, max_iter = 1000,
                                        tol = 1e-3) {
  new_label_graph("LabelPropagation",
                  list(kernel = kernel, gamma = gamma,
                       n_neighbors = n_neighbors, max_iter = max_iter,
                       tol = tol), FALSE)
})

#' @rdname semi_supervised
#' @format NULL
#' @usage NULL
#' @export
LabelSpreading <- list(new = function(kernel = "rbf", gamma = 20,
                                      n_neighbors = 7, alpha = 0.2,
                                      max_iter = 30, tol = 1e-3) {
  new_label_graph("LabelSpreading",
                  list(kernel = kernel, gamma = gamma,
                       n_neighbors = n_neighbors, alpha = alpha,
                       max_iter = max_iter, tol = tol), TRUE)
})

#' @rdname semi_supervised
#' @format NULL
#' @usage NULL
#' @export
SelfTrainingClassifier <- list(new = function(estimator, threshold = 0.75,
                                              max_iter = 10) {
  new_estimator(
    "SelfTrainingClassifier", "classifier",
    list(estimator = estimator, threshold = threshold, max_iter = max_iter),
    unlabeled = TRUE, input = identity_input,
    fit = function(X, y, params) {
      labels <- as.character(y)
      iter <- ifelse(is.na(labels), -1L, 0L)
      model <- NULL
      it <- 0
      repeat {
        known <- !is.na(labels)
        model <- params$estimator$clone()$fit(
          X[known, , drop = FALSE], factor(labels[known], levels(y)))
        if (all(known) || (!is.null(params$max_iter) &&
                           it >= params$max_iter)) break
        it <- it + 1
        P <- aligned_proba(model, X[!known, , drop = FALSE], levels(y))
        conf <- apply(P, 1, max)
        take <- conf >= params$threshold
        if (!any(take)) break
        rows <- which(!known)[take]
        labels[rows] <- levels(y)[max.col(P[take, , drop = FALSE],
                                          ties.method = "first")]
        iter[rows] <- it
      }
      list(estimator_ = model, transduction_ = labels, labeled_iter_ = iter,
           n_iter_ = it)
    },
    predict_proba = function(self, X) {
      aligned_proba(self$estimator_, X, self$classes_)
    },
    extra = function(obj, check) {
      for (method in c("decision_function", "predict_log_proba")) local({
        method <- method
        method_if(obj, method, function() {
          is.function((obj$estimator_ %||% obj$params$estimator)[[method]])
        }, function(X) {
          X <- check(X)
          obj$estimator_[[method]](X)
        })
      })
    }
  )
})

#' Probability calibration
#'
#' Calibrates a classifier's scores by cross-validation, following
#' `sklearn.calibration.CalibratedClassifierCV` with `ensemble = TRUE`: in
#' each fold a copy is fitted on the training part and a calibrator on the
#' held-out part, and predictions average over folds. `method = "sigmoid"`
#' fits Platt's logistic curve (with his smoothed targets) and `"isotonic"` a
#' monotone step function, per class; probabilities are then normalised. The
#' model's probabilities are used when it has them (as logits for the sigmoid,
#' as scikit-learn 1.10 does), otherwise its decision values.
#'
#' @section Construction:
#' `CalibratedClassifierCV$new(estimator = NULL, method = "sigmoid", cv = 5)`
#'
#' `estimator = NULL` means [LinearSVC].
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`, `$score(X, y)`,
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `calibrated_classifiers_`, `classes_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' cal <- CalibratedClassifierCV$new(GaussianNB$new(), cv = 3)
#' head(cal$fit(iris[1:4], iris$Species)$predict_proba(iris[1:4]))
CalibratedClassifierCV <- list(new = function(estimator = NULL,
                                              method = "sigmoid", cv = 5) {
  new_estimator(
    "CalibratedClassifierCV", "classifier",
    list(estimator = estimator, method = method, cv = cv),
    input = identity_input,
    fit = function(X, y, params) {
      stopifnot(params$method %in% c("sigmoid", "isotonic"))
      base <- if (is.null(params$estimator)) LinearSVC$new() else
        params$estimator
      classes <- levels(y)
      folds <- make_folds(params$cv, TRUE, X, y)
      fitted <- lapply(folds, function(fold) {
        m <- base$clone()$fit(X[fold$train, , drop = FALSE], y[fold$train])
        S <- calibration_scores(m, X[fold$test, , drop = FALSE], classes,
                                params$method)
        yt <- y[fold$test]
        cols <- if (length(classes) == 2) 2 else seq_along(classes)
        cal <- lapply(seq_along(cols), function(j) {
          target <- as.integer(yt == classes[cols[j]])
          if (params$method == "sigmoid") platt(S[, j], target) else
            IsotonicRegression$new(out_of_bounds = "clip")$fit(S[, j], target)
        })
        list(model = m, calibrators = cal)
      })
      list(calibrated_classifiers_ = fitted)
    },
    predict_proba = function(self, X) {
      classes <- as.character(self$classes_)
      Reduce(`+`, lapply(self$calibrated_classifiers_, function(cc) {
        S <- calibration_scores(cc$model, X, classes, self$params$method)
        P <- vapply(seq_along(cc$calibrators), function(j) {
          cal <- cc$calibrators[[j]]
          if (is.function(cal)) cal(S[, j]) else cal$predict(S[, j])
        }, numeric(nrow(X)))
        P <- matrix(P, nrow(X))
        if (length(classes) == 2) return(cbind(1 - P[, 1], P[, 1]))
        total <- rowSums(P)
        P <- P / total
        P[total == 0, ] <- 1 / length(classes)
        P
      })) / length(self$calibrated_classifiers_)
    }
  )
})

# Scores handed to the calibrators. Probabilities become logits for Platt
# scaling, as in scikit-learn 1.10
calibration_scores <- function(model, X, classes, method) {
  if (is.function(model$predict_proba)) {
    p <- aligned_proba(model, X, classes)
    if (length(classes) == 2) p <- p[, 2, drop = FALSE]
    if (method == "sigmoid") {
      eps <- .Machine$double.eps
      p <- stats::qlogis(pmin(pmax(p, eps), 1 - eps))
    }
    return(p)
  }
  as.matrix(model$decision_function(X))
}

# Platt scaling with smoothed targets; returns a function of the scores
platt <- function(f, y) {
  n1 <- sum(y == 1)
  n0 <- sum(y == 0)
  t <- ifelse(y == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))
  loss <- function(ab) {
    z <- ab[1] * f + ab[2]
    sum(pmax(z, 0) + log1p(exp(-abs(z))) - (1 - t) * z)
  }
  grad <- function(ab) {
    p <- stats::plogis(-(ab[1] * f + ab[2]))
    g <- (1 - p) - (1 - t)
    c(sum(g * f), sum(g))
  }
  start <- c(0, log((n0 + 1) / (n1 + 1)))
  ab <- stats::optim(start, loss, grad, method = "BFGS",
                     control = list(reltol = 1e-12, maxit = 1000))$par
  function(s) stats::plogis(-(ab[1] * s + ab[2]))
}
