class_means <- function(X, y) {
  m <- rowsum(X, y, reorder = TRUE) / as.vector(table(y))
  m[levels(y), , drop = FALSE]
}

priors_from <- function(y, priors) {
  if (is.null(priors)) return(as.vector(table(y)) / length(y))
  if (length(priors) != nlevels(y) || any(priors < 0)) {
    stop("priors must give one non-negative weight per class", call. = FALSE)
  }
  priors / sum(priors)
}

# Probabilities from joint log likelihoods, one column per class
jll_proba <- function(jll) {
  jll <- as.matrix(jll)
  softmax(jll)
}

#' Linear and quadratic discriminant analysis
#'
#' Gaussian class models with a shared covariance (linear) or one covariance per
#' class (quadratic), following
#' `sklearn.discriminant_analysis.LinearDiscriminantAnalysis` (its default
#' `"svd"` solver) and `QuadraticDiscriminantAnalysis`. The shared covariance is
#' the maximum-likelihood estimate (divided by \eqn{n}, and each class
#' covariance by \eqn{n_k}), as in scikit-learn 1.10.
#'
#' @section Construction:
#' `LinearDiscriminantAnalysis$new(priors = NULL, n_components = NULL,
#' tol = 1e-4)`
#'
#' `QuadraticDiscriminantAnalysis$new(priors = NULL, reg_param = 0)`
#'
#' * `priors`: class probabilities; by default the class shares in the
#'   training data.
#' * `n_components`: columns that `$transform()` returns, at most one fewer than
#'   the classes and no more than the features. The default is that maximum.
#'   It does not affect predictions.
#' * `tol`: singular values below this count as zero in the projection.
#' * `reg_param`: shrinks each class covariance towards the identity,
#'   \eqn{(1 - r)\Sigma_k + rI}.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`, `$decision_function(X)`,
#' `$score(X, y)`, `$set_params(...)` and `$clone()`. The linear model also has
#' `$transform(X)` and `$fit_transform(X, y)`, which project the rows onto the
#' directions that separate the classes best. The sign of a direction is
#' arbitrary.
#'
#' @section Fitted attributes:
#' `means_`, `priors_`, `classes_`, `n_features_in_`, `feature_names_in_`;
#' `coef_`, `intercept_`, `covariance_`, `xbar_`, `scalings_` and
#' `explained_variance_ratio_` for the linear model;
#' `covariance_` (a list) for the quadratic one.
#'
#' @format NULL
#' @usage NULL
#' @name discriminant_analysis
#' @examples
#' lda <- LinearDiscriminantAnalysis$new()$fit(iris[1:4], iris$Species)
#' lda$score(iris[1:4], iris$Species)
#' qda <- QuadraticDiscriminantAnalysis$new()$fit(iris[1:4], iris$Species)
#' head(qda$predict_proba(iris[1:4]))
NULL

#' @rdname discriminant_analysis
#' @format NULL
#' @usage NULL
#' @export
LinearDiscriminantAnalysis <- list(new = function(priors = NULL,
                                                  n_components = NULL,
                                                  tol = 1e-4) {
  new_estimator(
    "LinearDiscriminantAnalysis", "classifier",
    list(priors = priors, n_components = n_components, tol = tol),
    fit = function(X, y, params) {
      most <- min(nlevels(y) - 1, ncol(X))
      if (!is.null(params$n_components) &&
          (!is_count(params$n_components) || params$n_components > most)) {
        stop("n_components must be a whole number no larger than ",
             "min(n_features, n_classes - 1)", call. = FALSE)
      }
      priors <- priors_from(y, params$priors)
      means <- class_means(X, y)
      within <- X - means[as.integer(y), , drop = FALSE]
      sigma <- crossprod(within) / nrow(X)
      xbar <- drop(priors %*% means)
      centred <- sweep(means, 2, xbar)
      projection <- lda_projection(within, centred, priors, params$tol,
                                   params$n_components %||% most)
      scores <- centred %*% projection$scalings_
      coef <- scores %*% t(projection$scalings_)
      intercept <- -0.5 * rowSums(scores^2) + log(priors) - drop(coef %*% xbar)
      if (nlevels(y) == 2) {
        coef <- coef[2, , drop = FALSE] - coef[1, , drop = FALSE]
        intercept <- intercept[2] - intercept[1]
      }
      dimnames(coef) <- list(NULL, colnames(X))
      list(coef_ = coef, intercept_ = unname(intercept), means_ = means,
           priors_ = priors, covariance_ = sigma, xbar_ = xbar) |>
        c(projection)
    },
    decision_function = linear_decision,
    predict_proba = function(self, X) {
      d <- linear_decision(self, X)
      if (is.null(dim(d))) return(cbind(stats::plogis(-d), stats::plogis(d)))
      softmax(d)
    },
    extra = function(obj, check) {
      obj$transform <- function(X) {
        Z <- sweep(check(X), 2, obj$xbar_) %*% obj$scalings_
        keep <- min(ncol(Z), length(obj$explained_variance_ratio_))
        Z <- Z[, seq_len(keep), drop = FALSE]
        colnames(Z) <- output_names(obj, keep)
        Z
      }
      set_names_out(obj, function(names) {
        output_names(obj, min(ncol(obj$scalings_),
                              length(obj$explained_variance_ratio_)))
      })
      add_fit_transform(obj)
      obj$predict_log_proba <- function(X) {
        p <- obj$predict_proba(X)
        p[p == 0] <- .Machine$double.xmin
        log(p)
      }
    }
  )
})

# The "svd" solver of scikit-learn: whiten the within-class scatter, then find
# the directions along which the class means differ most
lda_projection <- function(within, centred, priors, tol, n_components) {
  n <- nrow(within)
  sd <- sqrt(colMeans(sweep(within, 2, colMeans(within))^2))
  sd[sd == 0] <- 1
  s <- svd(sweep(within, 2, sd, "/") / sqrt(n), nu = 0)
  rank <- sum(s$d > tol)
  if (rank == 0) {
    return(list(scalings_ = matrix(0, ncol(within), 0),
                explained_variance_ratio_ = numeric()))
  }
  first <- seq_len(rank)
  whiten <- sweep(s$v[, first, drop = FALSE] / sd, 2, s$d[first], "/")
  between <- (sqrt(n * priors / (nrow(centred) - 1)) * centred) %*% whiten
  b <- svd(between, nu = 0)
  scalings <- whiten %*% b$v[, b$d > tol * b$d[1], drop = FALSE]
  rownames(scalings) <- colnames(within)
  share <- b$d^2 / sum(b$d^2)
  list(scalings_ = scalings,
       explained_variance_ratio_ = share[seq_len(min(n_components,
                                                     length(share)))])
}

#' @rdname discriminant_analysis
#' @format NULL
#' @usage NULL
#' @export
QuadraticDiscriminantAnalysis <- list(new = function(priors = NULL,
                                                     reg_param = 0) {
  new_estimator(
    "QuadraticDiscriminantAnalysis", "classifier",
    list(priors = priors, reg_param = reg_param),
    fit = function(X, y, params) {
      r <- params$reg_param
      stopifnot(is.numeric(r), r >= 0, r <= 1)
      priors <- priors_from(y, params$priors)
      means <- class_means(X, y)
      covs <- lapply(levels(y), function(k) {
        Xk <- X[y == k, , drop = FALSE]
        if (nrow(Xk) < 2) {
          stop("Each class needs at least two rows", call. = FALSE)
        }
        s <- crossprod(sweep(Xk, 2, colMeans(Xk))) / nrow(Xk)
        (1 - r) * s + diag(r, ncol(X))
      })
      names(covs) <- levels(y)
      list(means_ = means, priors_ = priors, covariance_ = covs)
    },
    decision_function = function(self, X) {
      d <- qda_jll(self, X)
      if (ncol(d) == 2) d[, 2] - d[, 1] else d
    },
    predict_proba = function(self, X) softmax(qda_jll(self, X)),
    extra = function(obj, check) {
      obj$predict_log_proba <- function(X) {
        log_proba_from(obj, qda_jll(obj, check(X)))
      }
    }
  )
})

qda_jll <- function(self, X) {
  out <- vapply(seq_along(self$covariance_), function(k) {
    s <- self$covariance_[[k]]
    e <- eigen(s, symmetric = TRUE)
    if (min(e$values) <= 1e-12 * max(e$values)) {
      warning("Variables are collinear", call. = FALSE)
    }
    z <- sweep(X, 2, self$means_[k, ]) %*% e$vectors
    -0.5 * (rowSums(sweep(z^2, 2, e$values, "/")) + sum(log(e$values))) +
      log(self$priors_[k])
  }, numeric(nrow(X)))
  matrix(out, nrow(X))
}

#' Naive Bayes classifiers
#'
#' The five naive Bayes models of `sklearn.naive_bayes`:
#'
#' * `GaussianNB`: a normal distribution per feature and class. Variances are
#'   widened by `var_smoothing` times the largest feature variance.
#' * `MultinomialNB`: counts, such as word counts, with additive smoothing.
#' * `ComplementNB`: the complement-class variant suited to unbalanced text
#'   data.
#' * `BernoulliNB`: binary features; values above `binarize` count as 1.
#'   `binarize = NULL` takes the data as already binary.
#' * `CategoricalNB`: categories coded as whole numbers from 0.
#'
#' @section Construction:
#' `GaussianNB$new(priors = NULL, var_smoothing = 1e-9)`
#'
#' `MultinomialNB$new(alpha = 1, fit_prior = TRUE, class_prior = NULL)`
#'
#' `ComplementNB$new(alpha = 1, fit_prior = TRUE, class_prior = NULL,
#' norm = FALSE)`
#'
#' `BernoulliNB$new(alpha = 1, binarize = 0, fit_prior = TRUE,
#' class_prior = NULL)`
#'
#' `CategoricalNB$new(alpha = 1, fit_prior = TRUE, class_prior = NULL)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`, `$predict_log_proba(X)`,
#' `$score(X, y)`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `class_prior_` (Gaussian) or `class_log_prior_`, `theta_` and `var_`
#' (Gaussian), `feature_count_` and `feature_log_prob_` (the discrete models),
#' `class_count_`, `classes_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name naive_bayes
#' @examples
#' GaussianNB$new()$fit(iris[1:4], iris$Species)$score(iris[1:4], iris$Species)
NULL

# `update(self, X, y, params)` adds a batch to the counts held in `self` (none
# on the first call) and returns the new attributes; y is a factor of all classes
nb_estimator <- function(name, params, update, jll) {
  new_estimator(
    name, "classifier", params,
    fit = function(X, y, params) update(list(), X, y, params),
    predict_proba = function(self, X) softmax(matrix(jll(self, X), nrow(X))),
    extra = function(obj, check) {
      obj$predict_log_proba <- function(X) {
        X <- check(X)
        log_proba_from(obj, matrix(jll(obj, X), nrow(X)))
      }
      obj$predict_joint_log_proba <- function(X) {
        X <- check(X)
        matrix(jll(obj, X), nrow(X), dimnames = list(NULL, obj$classes_))
      }
      obj$partial_fit <- function(X, y, classes = NULL) {
        X <- batch_input(obj, check, X)
        target <- batch_target(obj, X, y, classes)
        list2env(update(obj, X, target$y, obj$params), envir = obj)
        obj$classes_ <- target$classes
        invisible(obj)
      }
    }
  )
}

class_log_prior <- function(counts, fit_prior, class_prior) {
  k <- length(counts)
  if (!is.null(class_prior)) {
    if (length(class_prior) != k) {
      stop("class_prior needs one value per class", call. = FALSE)
    }
    return(log(class_prior))
  }
  if (fit_prior) return(log(counts / sum(counts)))
  rep(-log(k), k)
}

#' @rdname naive_bayes
#' @format NULL
#' @usage NULL
#' @export
GaussianNB <- list(new = function(priors = NULL, var_smoothing = 1e-9) {
  nb_estimator(
    "GaussianNB", list(priors = priors, var_smoothing = var_smoothing),
    update = function(self, X, y, params) {
      check_positive(params$var_smoothing, "var_smoothing", zero = TRUE)
      # as in scikit-learn, this batch's smoothing replaces the last one's by
      # taking its own value out before adding it back
      eps <- params$var_smoothing *
        max(apply(X, 2, function(v) mean((v - mean(v))^2)))
      k <- nlevels(y)
      shape <- list(levels(y), colnames(X))
      theta <- self$theta_ %||% matrix(0, k, ncol(X), dimnames = shape)
      var <- if (is.null(self$var_)) matrix(0, k, ncol(X), dimnames = shape) else
        self$var_ - eps
      count <- self$class_count_ %||% numeric(k)
      for (c in unique(as.integer(y))) {
        m <- pool_moments(count[c], theta[c, ], var[c, ],
                          X[as.integer(y) == c, , drop = FALSE])
        theta[c, ] <- m$mean
        var[c, ] <- m$var
        count[c] <- m$n
      }
      prior <- if (is.null(params$priors)) count / sum(count) else
        priors_from(y, params$priors)
      list(theta_ = theta, var_ = var + eps, epsilon_ = eps,
           class_prior_ = prior, class_count_ = count)
    },
    jll = function(self, X) {
      vapply(seq_len(nrow(self$theta_)), function(k) {
        log(self$class_prior_[k]) - 0.5 * sum(log(2 * pi * self$var_[k, ])) -
          0.5 * rowSums(sweep(sweep(X, 2, self$theta_[k, ])^2, 2,
                              self$var_[k, ], "/"))
      }, numeric(nrow(X)))
    }
  )
})

check_counts <- function(X) {
  if (any(X < 0)) stop("Naive Bayes needs non-negative features", call. = FALSE)
}

discrete_nb <- function(name, params, smooth) {
  nb_estimator(
    name, params,
    update = function(self, X, y, params) {
      check_positive(params$alpha, "alpha", zero = TRUE)
      alpha <- max(params$alpha, 1e-10)
      if (!is.null(params$binarize)) X <- (X > params$binarize) * 1
      check_counts(X)
      n <- as.vector(table(y))
      fc <- matrix(0, nlevels(y), ncol(X), dimnames = list(levels(y),
                                                           colnames(X)))
      fc[n > 0, ] <- rowsum(X, y, reorder = TRUE)[levels(y)[n > 0], ]
      if (!is.null(self$feature_count_)) {
        fc <- fc + self$feature_count_
        n <- n + self$class_count_
      }
      c(smooth(fc, alpha, n, params),
        list(feature_count_ = fc, class_count_ = n,
             class_log_prior_ = class_log_prior(n, params$fit_prior,
                                                params$class_prior)))
    },
    jll = function(self, X) {
      if (!is.null(self$params$binarize)) {
        X <- (X > self$params$binarize) * 1
      }
      check_counts(X)
      flp <- self$feature_log_prob_
      if (!is.null(self$neg_prob_)) {
        return(sweep(X %*% t(flp - self$neg_prob_), 2,
                     self$class_log_prior_ + rowSums(self$neg_prob_), "+"))
      }
      j <- X %*% t(flp)
      if (!isTRUE(self$complement_) || nrow(flp) == 1) {
        j <- sweep(j, 2, self$class_log_prior_, "+")
      }
      j
    }
  )
}

#' @rdname naive_bayes
#' @format NULL
#' @usage NULL
#' @export
MultinomialNB <- list(new = function(alpha = 1, fit_prior = TRUE,
                                     class_prior = NULL) {
  discrete_nb("MultinomialNB",
              list(alpha = alpha, fit_prior = fit_prior,
                   class_prior = class_prior),
              function(fc, alpha, n, params) {
                s <- fc + alpha
                list(feature_log_prob_ = log(s / rowSums(s)))
              })
})

#' @rdname naive_bayes
#' @format NULL
#' @usage NULL
#' @export
ComplementNB <- list(new = function(alpha = 1, fit_prior = TRUE,
                                    class_prior = NULL, norm = FALSE) {
  discrete_nb("ComplementNB",
              list(alpha = alpha, fit_prior = fit_prior,
                   class_prior = class_prior, norm = norm),
              function(fc, alpha, n, params) {
                comp <- sweep(-fc, 2, colSums(fc) + alpha, "+")
                logged <- log(comp / rowSums(comp))
                flp <- if (isTRUE(params$norm)) logged / rowSums(logged) else
                  -logged
                list(feature_log_prob_ = flp, complement_ = TRUE)
              })
})

#' @rdname naive_bayes
#' @format NULL
#' @usage NULL
#' @export
BernoulliNB <- list(new = function(alpha = 1, binarize = 0, fit_prior = TRUE,
                                   class_prior = NULL) {
  discrete_nb("BernoulliNB",
              list(alpha = alpha, binarize = binarize, fit_prior = fit_prior,
                   class_prior = class_prior),
              function(fc, alpha, n, params) {
                flp <- log((fc + alpha) / (n + 2 * alpha))
                list(feature_log_prob_ = flp, neg_prob_ = log(1 - exp(flp)))
              })
})

#' @rdname naive_bayes
#' @format NULL
#' @usage NULL
#' @export
CategoricalNB <- list(new = function(alpha = 1, fit_prior = TRUE,
                                     class_prior = NULL) {
  nb_estimator(
    "CategoricalNB",
    list(alpha = alpha, fit_prior = fit_prior, class_prior = class_prior),
    update = function(self, X, y, params) {
      check_positive(params$alpha, "alpha", zero = TRUE)
      alpha <- max(params$alpha, 1e-10)
      if (any(X < 0 | X != floor(X))) {
        stop("CategoricalNB needs categories coded as 0, 1, 2, ...",
             call. = FALSE)
      }
      n <- as.vector(table(y))
      before <- self$category_count_
      n_cat <- unname(apply(X, 2, max)) + 1
      if (!is.null(before)) {
        n_cat <- pmax(n_cat, vapply(before, ncol, 0))
        n <- n + self$class_count_
      }
      counts <- lapply(seq_len(ncol(X)), function(j) {
        new <- unclass(table(y, factor(X[, j], levels = 0:(n_cat[j] - 1))))
        old <- before[[j]]
        if (!is.null(old)) {
          new[, seq_len(ncol(old))] <- new[, seq_len(ncol(old))] + old
        }
        new
      })
      flp <- lapply(seq_along(counts), function(j) {
        log((counts[[j]] + alpha) / (n + alpha * n_cat[j]))
      })
      list(category_count_ = counts, feature_log_prob_ = flp,
           n_categories_ = n_cat, class_count_ = n,
           class_log_prior_ = class_log_prior(n, params$fit_prior,
                                              params$class_prior))
    },
    jll = function(self, X) {
      j <- matrix(self$class_log_prior_, nrow(X), length(self$class_log_prior_),
                  byrow = TRUE)
      for (f in seq_len(ncol(X))) {
        code <- X[, f] + 1
        if (any(code > self$n_categories_[f] | code < 1 | code != floor(code))) {
          stop("Feature ", f, " has a category not seen in fit", call. = FALSE)
        }
        j <- j + t(self$feature_log_prob_[[f]][, code, drop = FALSE])
      }
      j
    }
  )
})
