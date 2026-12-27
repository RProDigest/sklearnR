#' Ridge classification with built-in cross-validation
#'
#' Chooses the penalty of [RidgeClassifier], following
#' `sklearn.linear_model.RidgeClassifierCV`. By default (`cv = NULL`) every
#' alpha is scored by efficient leave-one-out cross-validation: the mean
#' squared leave-one-out error of the regression on targets of -1 and 1, over
#' all rows and target columns, worked out in closed form from one singular
#' value decomposition. With `cv` set, each alpha is scored by the mean
#' accuracy (or `scoring`) of [RidgeClassifier] over the folds, as
#' scikit-learn's grid search does. The best alpha is the first with the best
#' score; the model is then refitted on all the rows.
#'
#' @section Construction:
#' `RidgeClassifierCV$new(alphas = c(0.1, 1, 10), fit_intercept = TRUE,
#' scoring = NULL, cv = NULL)`
#'
#' * `alphas`: the penalties to try, positive for leave-one-out and
#'   non-negative with `cv`.
#' * `scoring`: only with `cv`; `NULL` for accuracy, or any scoring that
#'   [cross_val_score()] accepts. Leave-one-out scoring by another metric, class
#'   weights and `store_cv_results` are not supported.
#' * `cv`: `NULL` for leave-one-out, a number of folds ([StratifiedKFold]) or a
#'   splitter.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$decision_function(X)`, `$score(X, y)`,
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `alpha_`, `best_score_` (the negative mean squared leave-one-out error, or
#' the mean fold score with `cv`), `coef_` (one row for two classes, otherwise
#' one per class), `intercept_`, `classes_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' m <- RidgeClassifierCV$new(alphas = 10^(-2:2))$fit(iris[1:4], iris$Species)
#' m$alpha_
#' m$score(iris[1:4], iris$Species)
RidgeClassifierCV <- list(new = function(alphas = c(0.1, 1, 10),
                                         fit_intercept = TRUE, scoring = NULL,
                                         cv = NULL) {
  new_estimator(
    "RidgeClassifierCV", "classifier",
    list(alphas = alphas, fit_intercept = fit_intercept, scoring = scoring,
         cv = cv),
    fit = function(X, y, params) {
      alphas <- params$alphas
      loo <- is.null(params$cv)
      if (!is.numeric(alphas) || !length(alphas) || any(!is.finite(alphas)) ||
          any(alphas < 0) || (loo && any(alphas == 0))) {
        stop("alphas must be ", if (loo) "positive" else "non-negative",
             " numbers", call. = FALSE)
      }
      stopifnot(is_flag(params$fit_intercept))
      Y <- signed_targets(y)
      if (loo) {
        if (!is.null(params$scoring)) {
          stop("scoring needs cv; leave-one-out uses the squared error",
               call. = FALSE)
        }
        errors <- lcv_ridge_loo(X, Y, alphas, params$fit_intercept)
        best <- which.min(errors)
        best_score <- -errors[best]
      } else {
        score <- make_scorer(params$scoring)
        folds <- make_folds(params$cv, TRUE, X, y)
        means <- vapply(alphas, function(a) {
          mean(vapply(folds, function(fold) {
            model <- RidgeClassifier$new(alpha = a,
                                         fit_intercept = params$fit_intercept)
            fit_and_score(model, X, y, fold, score)
          }, 0))
        }, 0)
        best <- which.max(means)
        best_score <- means[best]
      }
      s <- ridge_solve(X, Y, alphas[best], params$fit_intercept)
      coef <- t(matrix(s$coef, ncol(X)))
      colnames(coef) <- colnames(X)
      list(alpha_ = alphas[best], best_score_ = best_score, coef_ = coef,
           intercept_ = s$intercept)
    },
    decision_function = linear_decision
  )
})

# Mean squared leave-one-out error of ridge regression on every column of Y,
# for each alpha, from one SVD of the centred features
lcv_ridge_loo <- function(X, Y, alphas, fit_intercept) {
  d <- centre(X, Y, fit_intercept)
  s <- svd(d$X)
  uty <- crossprod(s$u, d$y)
  vapply(alphas, function(a) {
    f <- s$d^2 / (s$d^2 + a)
    fitted <- s$u %*% (f * uty)
    h <- rowSums(sweep(s$u^2, 2, f, "*"))
    if (fit_intercept) h <- h + 1 / nrow(X)
    mean(((d$y - fitted) / (1 - h))^2)
  }, 0)
}

#' Logistic regression with built-in cross-validation
#'
#' Chooses the penalty of [LogisticRegression] by stratified cross-validation,
#' following `sklearn.linear_model.LogisticRegressionCV` (scikit-learn 1.10,
#' where the penalty is set by `alphas`, with `alpha = 1 / C`). Each alpha is
#' fitted on every training fold and scored on the held-out fold; the alpha
#' with the best total score over the folds (the first, on ties) is refitted on
#' all the rows. With `refit = FALSE` the coefficients are instead the average
#' of each fold's best model, and `alpha_` the average of their alphas.
#'
#' The penalty is L2 only; `l1_ratios` other than 0 (L1 and elastic net) raise
#' an error. Models are fitted by the package's Newton solver to the gradient
#' tolerance `tol`, so they match scikit-learn's at the optimum; compare with a
#' small `tol` in Python too. Class and sample weights are not supported.
#'
#' @section Construction:
#' `LogisticRegressionCV$new(alphas = 10, Cs = NULL, l1_ratios = 0,
#' fit_intercept = TRUE, cv = NULL, scoring = NULL, tol = 1e-8,
#' max_iter = 100, refit = TRUE)`
#'
#' * `alphas`: a whole number for that many values from \eqn{10^4} down to
#'   \eqn{10^{-4}} on a log scale (scikit-learn's grid), or the penalties to
#'   try, in that order.
#' * `Cs`: scikit-learn's older, deprecated way to give the grid, as inverse
#'   penalties: a whole number for that many values from \eqn{10^{-4}} up to
#'   \eqn{10^4}, or the values. Set either `alphas` or `Cs`, not both.
#' * `cv`: `NULL` for five unshuffled stratified folds ([StratifiedKFold]), a
#'   number of folds or a splitter.
#' * `scoring`: `NULL` or `"accuracy"` for accuracy (scikit-learn 1.10's
#'   default), `"neg_log_loss"`, or any scoring that [cross_val_score()]
#'   accepts.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`, `$decision_function(X)`,
#' `$score(X, y)` (accuracy), `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `alpha_`, `C_` (its inverse), `alphas_`, `Cs_`, `l1_ratio_`, `l1_ratios_`,
#' `scores_` (folds by alphas), `coefs_paths_` (an array of folds by alphas by
#' coefficient rows by coefficients, the intercept last), `n_iter_` (Newton
#' steps, folds by alphas), `coef_`, `intercept_`, `classes_`,
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' m <- LogisticRegressionCV$new(alphas = 5, cv = 3)$fit(iris[51:150, 1:4],
#'                                                       iris$Species[51:150])
#' m$alpha_
#' m$scores_
LogisticRegressionCV <- list(new = function(alphas = 10, Cs = NULL,
                                            l1_ratios = 0,
                                            fit_intercept = TRUE, cv = NULL,
                                            scoring = NULL, tol = 1e-8,
                                            max_iter = 100, refit = TRUE) {
  new_estimator(
    "LogisticRegressionCV", "classifier",
    list(alphas = alphas, Cs = Cs, l1_ratios = l1_ratios,
         fit_intercept = fit_intercept, cv = cv, scoring = scoring, tol = tol,
         max_iter = max_iter, refit = refit),
    fit = function(X, y, params) {
      if (!is.numeric(params$l1_ratios) || !length(params$l1_ratios) ||
          any(params$l1_ratios != 0)) {
        stop("Only the L2 penalty is supported: l1_ratios must be 0",
             call. = FALSE)
      }
      stopifnot(is_flag(params$fit_intercept), is_flag(params$refit))
      grid <- lcv_logistic_grid(params$alphas, params$Cs)
      score <- lcv_logistic_scorer(params$scoring)
      folds <- make_folds(if (is.null(params$cv)) 5 else params$cv, TRUE, X, y)
      fit_one <- function(rows, a) {
        LogisticRegression$new(C = 1 / a, fit_intercept = params$fit_intercept,
                               max_iter = params$max_iter,
                               tol = params$tol)$fit(X[rows, , drop = FALSE],
                                                     y[rows])
      }
      n_rows <- if (nlevels(y) == 2) 1 else nlevels(y)
      n_alphas <- length(grid$alphas)
      scores <- matrix(0, length(folds), n_alphas)
      n_iter <- matrix(0L, length(folds), n_alphas)
      paths <- array(0, c(length(folds), n_alphas, n_rows,
                          ncol(X) + params$fit_intercept))
      for (f in seq_along(folds)) {
        train <- folds[[f]]$train
        test <- folds[[f]]$test
        if (any(table(y[train]) == 0)) {
          stop("Every training fold needs every class", call. = FALSE)
        }
        for (a in seq_len(n_alphas)) {
          m <- fit_one(train, grid$alphas[a])
          scores[f, a] <- score(m, X[test, , drop = FALSE], y[test])
          n_iter[f, a] <- m$n_iter_
          paths[f, a, , ] <- if (params$fit_intercept) {
            cbind(m$coef_, m$intercept_)
          } else m$coef_
        }
      }
      if (params$refit) {
        best <- which.max(colSums(scores))
        if (grid$by_C) {
          C <- grid$Cs[best]
          alpha <- 1 / C
        } else {
          alpha <- grid$alphas[best]
          C <- 1 / alpha
        }
        m <- fit_one(seq_len(nrow(X)), grid$alphas[best])
        coef <- m$coef_
        intercept <- m$intercept_
      } else {
        best <- apply(scores, 1, which.max)
        w <- Reduce(`+`, lapply(seq_along(folds), function(f) {
          matrix(paths[f, best[f], , ], n_rows)
        })) / length(folds)
        if (grid$by_C) {
          C <- mean(grid$Cs[best])
          alpha <- 1 / C
        } else {
          alpha <- mean(grid$alphas[best])
          C <- 1 / alpha
        }
        coef <- w[, seq_len(ncol(X)), drop = FALSE]
        dimnames(coef) <- list(if (n_rows > 1) levels(y), colnames(X))
        intercept <- if (params$fit_intercept) w[, ncol(X) + 1] else
          numeric(n_rows)
      }
      list(alpha_ = alpha, C_ = C, alphas_ = grid$alphas, Cs_ = grid$Cs,
           l1_ratio_ = 0, l1_ratios_ = params$l1_ratios, scores_ = scores,
           coefs_paths_ = paths, n_iter_ = n_iter, coef_ = coef,
           intercept_ = intercept)
    },
    predict_proba = function(self, X) {
      eta <- sweep(X %*% t(self$coef_), 2, self$intercept_, "+")
      if (ncol(eta) == 1) {
        return(cbind(stats::plogis(-eta), stats::plogis(eta)))
      }
      softmax(eta)
    },
    decision_function = linear_decision
  )
})

# Penalties to try, as scikit-learn's _logistic_regression_path builds them
lcv_logistic_grid <- function(alphas, Cs) {
  values <- function(v, what) {
    if (!is.numeric(v) || !length(v) || anyNA(v) || any(v < 0)) {
      stop(what, " must be a whole number or non-negative values",
           call. = FALSE)
    }
    v
  }
  inverse <- function(v) ifelse(v == 0, Inf, 1 / v)
  if (!is.null(Cs)) {
    if (!identical(alphas, 10)) {
      stop("Set either alphas or the deprecated Cs, not both", call. = FALSE)
    }
    Cs <- if (is_count(Cs)) 10^lcv_linspace(-4, 4, Cs) else values(Cs, "Cs")
    if (any(Cs == 0)) stop("Cs must be positive", call. = FALSE)
    return(list(alphas = ifelse(is.finite(Cs), 1 / Cs, 0), Cs = Cs,
                by_C = TRUE))
  }
  alphas <- if (is_count(alphas)) 10^lcv_linspace(4, -4, alphas) else
    values(alphas, "alphas")
  if (any(!is.finite(alphas))) stop("alphas must be finite", call. = FALSE)
  list(alphas = alphas, Cs = inverse(alphas), by_C = FALSE)
}

# numpy.linspace, the end point exact
lcv_linspace <- function(from, to, n) {
  if (n == 1) return(from)
  out <- (0:(n - 1)) * ((to - from) / (n - 1)) + from
  out[n] <- to
  out
}

lcv_logistic_scorer <- function(scoring) {
  if (identical(scoring, "neg_log_loss")) {
    return(function(model, X, y) {
      p <- model$predict_proba(X)
      eps <- .Machine$double.eps
      p <- pmin(pmax(p, eps), 1 - eps)
      p <- p / rowSums(p)
      mean(log(p[cbind(seq_along(y), match(as.character(y), colnames(p)))]))
    })
  }
  make_scorer(scoring)
}

#' Orthogonal matching pursuit with built-in cross-validation
#'
#' Chooses the number of non-zero coefficients of [OrthogonalMatchingPursuit]
#' by cross-validation, following
#' `sklearn.linear_model.OrthogonalMatchingPursuitCV`. On each fold the greedy
#' path is run for up to `max_iter` steps; the number of steps with the
#' smallest mean squared test error over the folds (paths cut to the shortest
#' fold's) is refitted on all the rows.
#'
#' @section Construction:
#' `OrthogonalMatchingPursuitCV$new(fit_intercept = TRUE, max_iter = NULL,
#' cv = NULL)`
#'
#' * `max_iter`: the longest path; `NULL` for 10% of the features, at least 5
#'   and at most all of them.
#' * `cv`: `NULL` for five unshuffled folds ([KFold]), a number of folds or a
#'   splitter.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `n_nonzero_coefs_`, `coef_`, `intercept_`, `n_iter_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' m <- OrthogonalMatchingPursuitCV$new()$fit(mtcars[-1], mtcars$mpg)
#' m$n_nonzero_coefs_
#' m$coef_
OrthogonalMatchingPursuitCV <- list(new = function(fit_intercept = TRUE,
                                                   max_iter = NULL,
                                                   cv = NULL) {
  new_estimator(
    "OrthogonalMatchingPursuitCV", "regressor",
    list(fit_intercept = fit_intercept, max_iter = max_iter, cv = cv),
    fit = function(X, y, params) {
      stopifnot(is_flag(params$fit_intercept))
      p <- ncol(X)
      if (p < 2) stop("At least two features are needed", call. = FALSE)
      steps <- params$max_iter
      if (is.null(steps)) steps <- min(max(floor(0.1 * p), 5), p)
      if (!is_count(steps) || steps > p) {
        stop("max_iter must be a whole number no larger than the number of ",
             "features", call. = FALSE)
      }
      folds <- make_folds(if (is.null(params$cv)) 5 else params$cv, FALSE,
                          X, y)
      paths <- lapply(folds, function(fold) {
        d <- centre(X[fold$train, , drop = FALSE], y[fold$train],
                    params$fit_intercept)
        coefs <- lcv_omp_path(d$X, d$y, steps)
        X_test <- sweep(X[fold$test, , drop = FALSE], 2, d$x_mean)
        residues <- t(X_test %*% coefs) -
          matrix(y[fold$test] - d$y_mean, ncol(coefs), length(fold$test),
                 byrow = TRUE)
        rowMeans(residues^2)
      })
      shortest <- min(lengths(paths))
      mse <- rowMeans(vapply(paths, function(m) m[seq_len(shortest)],
                             numeric(shortest)))
      best <- which.min(mse)
      omp <- OrthogonalMatchingPursuit$new(
        n_nonzero_coefs = best, fit_intercept = params$fit_intercept
      )$fit(X, y)
      list(n_nonzero_coefs_ = best, coef_ = omp$coef_,
           intercept_ = omp$intercept_, n_iter_ = omp$n_iter_)
    },
    predict = linear_predict
  )
})

# The coefficients after each step of orthogonal matching pursuit, one column
# per step, by scikit-learn's Cholesky updates. The path ends early, with a
# warning, when the next feature depends linearly on those already chosen.
lcv_omp_path <- function(X, y, steps) {
  p <- ncol(X)
  active <- integer()
  coefs <- matrix(0, p, 0)
  xty <- drop(crossprod(X, y))
  r <- y
  L <- matrix(0, 0, 0)
  tiny <- .Machine$double.xmin
  for (step in seq_len(steps)) {
    lam <- which.max(abs(drop(crossprod(X, r))))
    if (lam %in% active || xty[lam]^2 < tiny) {
      lcv_omp_premature()
      break
    }
    x <- X[, lam]
    if (length(active)) {
      v <- forwardsolve(L, crossprod(X[, active, drop = FALSE], x))
      lkk <- sum(x^2) - sum(v^2)
      if (lkk <= tiny) {
        lcv_omp_premature()
        break
      }
      L <- rbind(cbind(L, 0), c(v, sqrt(lkk)))
    } else {
      L <- matrix(sqrt(sum(x^2)), 1, 1)
    }
    active <- c(active, lam)
    gamma <- backsolve(t(L), forwardsolve(L, xty[active]))
    beta <- numeric(p)
    beta[active] <- gamma
    coefs <- cbind(coefs, beta)
    r <- y - X[, active, drop = FALSE] %*% gamma
  }
  unname(coefs)
}

lcv_omp_premature <- function() {
  warning("Orthogonal matching pursuit ended early: the remaining features ",
          "depend linearly on those chosen", call. = FALSE)
}
