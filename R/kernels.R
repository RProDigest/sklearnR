# Kernel matrices with scikit-learn's pairwise_kernels conventions
kernel_matrix <- function(A, B, kernel, gamma = NULL, degree = 3, coef0 = 1) {
  if (is.function(kernel)) return(kernel(A, B))
  g <- if (is.null(gamma)) 1 / ncol(A) else gamma
  switch(kernel,
    linear = tcrossprod(A, B),
    poly = , polynomial = (g * tcrossprod(A, B) + coef0)^degree,
    rbf = exp(-g * pairwise_distances(A, B, "sqeuclidean")),
    laplacian = exp(-g * pairwise_distances(A, B, "manhattan")),
    sigmoid = tanh(g * tcrossprod(A, B) + coef0),
    cosine = 1 - pairwise_distances(A, B, "cosine"),
    stop("Unknown kernel '", kernel, "'", call. = FALSE)
  )
}

#' Kernel ridge regression
#'
#' Ridge regression in a kernel feature space, following
#' `sklearn.kernel_ridge.KernelRidge`. The dual coefficients solve
#' \eqn{(K + \alpha I)a = y}. There is no intercept, as in scikit-learn.
#'
#' @section Construction:
#' `KernelRidge$new(alpha = 1, kernel = "linear", gamma = NULL, degree = 3,
#' coef0 = 1)`
#'
#' * `kernel`: `"linear"`, `"poly"`, `"rbf"`, `"laplacian"`, `"sigmoid"`,
#'   `"cosine"` or a function of two matrices returning their kernel matrix.
#' * `gamma`: kernel scale; by default one over the number of features.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `dual_coef_`, `X_fit_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' m <- KernelRidge$new(kernel = "rbf", alpha = 0.1)$fit(scale(mtcars[-1]), mtcars$mpg)
#' m$score(scale(mtcars[-1]), mtcars$mpg)
KernelRidge <- list(new = function(alpha = 1, kernel = "linear", gamma = NULL,
                                   degree = 3, coef0 = 1) {
  new_estimator(
    "KernelRidge", "regressor",
    list(alpha = alpha, kernel = kernel, gamma = gamma, degree = degree,
         coef0 = coef0),
    fit = function(X, y, params) {
      check_positive(params$alpha, "alpha", zero = TRUE)
      K <- kernel_matrix(X, X, params$kernel, params$gamma, params$degree,
                         params$coef0)
      dual <- solve_symmetric_matrix(K + diag(params$alpha, nrow(X)), y)
      list(dual_coef_ = if (is.matrix(y)) dual else drop(dual), X_fit_ = X)
    },
    predict = function(self, X) {
      K <- kernel_matrix(X, self$X_fit_, self$params$kernel,
                         self$params$gamma, self$params$degree,
                         self$params$coef0)
      out <- K %*% self$dual_coef_
      if (is.matrix(self$dual_coef_)) out else drop(out)
    },
    targets = "multi"
  )
})

# Support vector machines --------------------------------------------------

svm_gamma <- function(gamma, X) {
  if (identical(gamma, "scale")) {
    v <- mean((X - mean(X))^2)
    return(if (v > 0) 1 / (ncol(X) * v) else 1)
  }
  if (identical(gamma, "auto")) return(1 / ncol(X))
  check_positive(gamma, "gamma")
  gamma
}

svm_kernel <- function(kernel) {
  k <- c(linear = "linear", poly = "polynomial", rbf = "radial",
         sigmoid = "sigmoid")[kernel]
  if (is.na(k)) {
    stop("kernel must be \"linear\", \"poly\", \"rbf\" or \"sigmoid\"",
         call. = FALSE)
  }
  unname(k)
}

libsvm_fit <- function(X, y, params, type) {
  if (!requireNamespace("e1071", quietly = TRUE)) {
    stop("Support vector machines need the 'e1071' package", call. = FALSE)
  }
  gamma <- svm_gamma(params$gamma, X)
  args <- list(x = X, y = y, type = type, kernel = svm_kernel(params$kernel),
               degree = params$degree, gamma = gamma, coef0 = params$coef0,
               tolerance = params$tol, scale = FALSE, shrinking = params$shrinking,
               fitted = FALSE, cachesize = params$cache_size)
  if (!is.null(params$C)) args$cost <- params$C
  if (!is.null(params$nu)) args$nu <- params$nu
  if (!is.null(params$epsilon)) args$epsilon <- params$epsilon
  if (isTRUE(params$probability)) args$probability <- TRUE
  if (!is.null(params$class_weight)) args$class.weights <- params$class_weight
  model <- with_seed(params$random_state, do.call(e1071::svm, args))
  list(model_ = model, gamma_ = gamma,
       support_ = model$index, support_vectors_ = model$SV,
       n_support_ = if (!is.null(model$nSV)) model$nSV,
       intercept_ = -model$rho, dual_coef_ = t(model$coefs))
}

# Pairwise decision values, column for classes (i, j), i < j, positive for i
libsvm_pairs <- function(self, X) {
  dv <- attr(stats::predict(self$model_, X, decision.values = TRUE),
             "decision.values")
  lev <- self$model_$levels
  k <- length(lev)
  pairs <- utils::combn(k, 2)
  vapply(seq_len(ncol(pairs)), function(c) {
    a <- lev[pairs[1, c]]
    b <- lev[pairs[2, c]]
    forward <- paste0(a, "/", b)
    if (forward %in% colnames(dv)) dv[, forward] else -dv[, paste0(b, "/", a)]
  }, numeric(nrow(X))) |> matrix(nrow(X))
}

ovr_from_ovo <- function(dec, k) {
  n <- nrow(dec)
  votes <- conf <- matrix(0, n, k)
  col <- 0
  for (i in seq_len(k - 1)) for (j in (i + 1):k) {
    col <- col + 1
    conf[, i] <- conf[, i] + dec[, col]
    conf[, j] <- conf[, j] - dec[, col]
    votes[, i] <- votes[, i] + (dec[, col] > 0)
    votes[, j] <- votes[, j] + (dec[, col] <= 0)
  }
  list(votes = votes, decision = votes + conf / (3 * (abs(conf) + 1)))
}

svc_estimator <- function(name, params, type) {
  new_estimator(
    name, "classifier", params,
    fit = function(X, y, params) {
      stopifnot(params$decision_function_shape %in% c("ovr", "ovo"))
      libsvm_fit(X, y, params, type)
    },
    decision_function = function(self, X) {
      dec <- libsvm_pairs(self, X)
      k <- length(self$model_$levels)
      if (k == 2) return(-dec[, 1])
      if (self$params$decision_function_shape == "ovo") return(dec)
      ovr_from_ovo(dec, k)$decision
    },
    predict = function(self, X) {
      dec <- libsvm_pairs(self, X)
      k <- length(self$model_$levels)
      if (k == 2) return((dec[, 1] <= 0) + 1L)
      if (isTRUE(self$params$break_ties)) {
        return(max.col(ovr_from_ovo(dec, k)$decision, ties.method = "first"))
      }
      max.col(ovr_from_ovo(dec, k)$votes, ties.method = "first")
    },
    extra = function(obj, check) {
      obj$predict_proba <- function(X) {
        if (!isTRUE(obj$params$probability)) {
          stop("predict_proba needs probability = TRUE", call. = FALSE)
        }
        p <- attr(stats::predict(obj$model_, check(X), probability = TRUE),
                  "probabilities")
        p <- p[, as.character(obj$classes_), drop = FALSE]
        dimnames(p) <- list(NULL, obj$classes_)
        p
      }
    }
  )
}

#' Support vector machines
#'
#' The kernel support vector machines of `sklearn.svm`, fitted by 'libsvm' (the
#' same library scikit-learn uses) through the 'e1071' package. Features are not
#' rescaled, matching scikit-learn.
#'
#' * `SVC` and `NuSVC` classify, one versus one internally. With
#'   `decision_function_shape = "ovr"` (the default) the decision values are
#'   turned into one column per class as scikit-learn does.
#' * `SVR` and `NuSVR` regress.
#' * `OneClassSVM` detects outliers: `$predict()` gives 1 for inliers and -1
#'   for outliers.
#' * `LinearSVC` is the linear classifier of `sklearn.svm.LinearSVC` with its
#'   default squared hinge loss and L2 penalty. Like 'liblinear' it penalises
#'   the intercept, treated as a feature of value `intercept_scaling`. It is
#'   solved in the primal by Newton's method to a tight tolerance.
#'
#' `probability = TRUE` gives `$predict_proba()` by 'libsvm''s internal
#' cross-validated Platt scaling, which agrees with scikit-learn's only
#' statistically.
#'
#' @section Construction:
#' `SVC$new(C = 1, kernel = "rbf", degree = 3, gamma = "scale", coef0 = 0,
#' shrinking = TRUE, probability = FALSE, tol = 1e-3, cache_size = 200,
#' class_weight = NULL, decision_function_shape = "ovr", break_ties = FALSE,
#' random_state = NULL)`
#'
#' `NuSVC$new(nu = 0.5, kernel = "rbf", ...)` with the same remaining
#' arguments as `SVC` except `C`.
#'
#' `SVR$new(kernel = "rbf", degree = 3, gamma = "scale", coef0 = 0, tol = 1e-3,
#' C = 1, epsilon = 0.1, shrinking = TRUE, cache_size = 200)`
#'
#' `NuSVR$new(nu = 0.5, C = 1, kernel = "rbf", degree = 3, gamma = "scale",
#' coef0 = 0, shrinking = TRUE, tol = 1e-3, cache_size = 200)`
#'
#' `OneClassSVM$new(kernel = "rbf", degree = 3, gamma = "scale", coef0 = 0,
#' tol = 1e-3, nu = 0.5, shrinking = TRUE, cache_size = 200)`
#'
#' `LinearSVC$new(C = 1, fit_intercept = TRUE, intercept_scaling = 1,
#' tol = 1e-4, max_iter = 1000)`
#'
#' * `gamma`: `"scale"` (one over features times the variance of `X`),
#'   `"auto"` (one over features) or a positive number.
#' * `class_weight`: a named vector of weights by class.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
#' `$clone()`, and `$decision_function(X)` for the classifiers and
#' `OneClassSVM`. `SVC` and `NuSVC` have `$predict_proba(X)` when
#' `probability = TRUE`.
#'
#' @section Fitted attributes:
#' `support_` (1-based row numbers), `support_vectors_`, `dual_coef_`,
#' `intercept_`, `n_support_` (classifiers), `model_` (the 'e1071' fit) and,
#' for `LinearSVC`, `coef_` and `intercept_`.
#'
#' @format NULL
#' @usage NULL
#' @name svm
#' @examples
#' m <- SVC$new()$fit(iris[1:4], iris$Species)
#' m$score(iris[1:4], iris$Species)
#' head(m$decision_function(iris[1:4]))
NULL

svc_params <- function(C, nu, kernel, degree, gamma, coef0, shrinking,
                       probability, tol, cache_size, class_weight,
                       decision_function_shape, break_ties, random_state) {
  list(C = C, nu = nu, kernel = kernel, degree = degree, gamma = gamma,
       coef0 = coef0, shrinking = shrinking, probability = probability,
       tol = tol, cache_size = cache_size, class_weight = class_weight,
       decision_function_shape = decision_function_shape,
       break_ties = break_ties, random_state = random_state)
}

#' @rdname svm
#' @format NULL
#' @usage NULL
#' @export
SVC <- list(new = function(C = 1, kernel = "rbf", degree = 3, gamma = "scale",
                           coef0 = 0, shrinking = TRUE, probability = FALSE,
                           tol = 1e-3, cache_size = 200, class_weight = NULL,
                           decision_function_shape = "ovr", break_ties = FALSE,
                           random_state = NULL) {
  params <- svc_params(C, NULL, kernel, degree, gamma, coef0, shrinking,
                       probability, tol, cache_size, class_weight,
                       decision_function_shape, break_ties, random_state)
  params$nu <- NULL
  svc_estimator("SVC", params, "C-classification")
})

#' @rdname svm
#' @format NULL
#' @usage NULL
#' @export
NuSVC <- list(new = function(nu = 0.5, kernel = "rbf", degree = 3,
                             gamma = "scale", coef0 = 0, shrinking = TRUE,
                             probability = FALSE, tol = 1e-3, cache_size = 200,
                             class_weight = NULL,
                             decision_function_shape = "ovr",
                             break_ties = FALSE, random_state = NULL) {
  params <- svc_params(NULL, nu, kernel, degree, gamma, coef0, shrinking,
                       probability, tol, cache_size, class_weight,
                       decision_function_shape, break_ties, random_state)
  params$C <- NULL
  svc_estimator("NuSVC", params, "nu-classification")
})

svr_estimator <- function(name, params, type) {
  new_estimator(
    name, "regressor", params,
    fit = function(X, y, params) libsvm_fit(X, y, params, type),
    predict = function(self, X) as.vector(stats::predict(self$model_, X))
  )
}

#' @rdname svm
#' @format NULL
#' @usage NULL
#' @export
SVR <- list(new = function(kernel = "rbf", degree = 3, gamma = "scale",
                           coef0 = 0, tol = 1e-3, C = 1, epsilon = 0.1,
                           shrinking = TRUE, cache_size = 200) {
  svr_estimator("SVR", list(kernel = kernel, degree = degree, gamma = gamma,
                            coef0 = coef0, tol = tol, C = C, epsilon = epsilon,
                            shrinking = shrinking, cache_size = cache_size),
                "eps-regression")
})

#' @rdname svm
#' @format NULL
#' @usage NULL
#' @export
NuSVR <- list(new = function(nu = 0.5, C = 1, kernel = "rbf", degree = 3,
                             gamma = "scale", coef0 = 0, shrinking = TRUE,
                             tol = 1e-3, cache_size = 200) {
  svr_estimator("NuSVR", list(nu = nu, C = C, kernel = kernel, degree = degree,
                              gamma = gamma, coef0 = coef0,
                              shrinking = shrinking, tol = tol,
                              cache_size = cache_size),
                "nu-regression")
})

#' @rdname svm
#' @format NULL
#' @usage NULL
#' @export
OneClassSVM <- list(new = function(kernel = "rbf", degree = 3, gamma = "scale",
                                   coef0 = 0, tol = 1e-3, nu = 0.5,
                                   shrinking = TRUE, cache_size = 200) {
  new_estimator(
    "OneClassSVM", "unsupervised",
    list(kernel = kernel, degree = degree, gamma = gamma, coef0 = coef0,
         tol = tol, nu = nu, shrinking = shrinking, cache_size = cache_size),
    fit = function(X, y, params) {
      libsvm_fit(X, NULL, params, "one-classification")
    },
    extra = function(obj, check) {
      obj$decision_function <- function(X) {
        as.vector(attr(stats::predict(obj$model_, check(X),
                                      decision.values = TRUE),
                       "decision.values"))
      }
      obj$score_samples <- function(X) obj$decision_function(X) - obj$intercept_
      obj$predict <- function(X) ifelse(obj$decision_function(X) >= 0, 1L, -1L)
      obj$fit_predict <- function(X, y = NULL) obj$fit(X)$predict(X)
    }
  )
})

#' @rdname svm
#' @format NULL
#' @usage NULL
#' @export
LinearSVC <- list(new = function(C = 1, fit_intercept = TRUE,
                                 intercept_scaling = 1, tol = 1e-4,
                                 max_iter = 1000) {
  new_estimator(
    "LinearSVC", "classifier",
    list(C = C, fit_intercept = fit_intercept,
         intercept_scaling = intercept_scaling, tol = tol, max_iter = max_iter),
    fit = function(X, y, params) {
      check_positive(params$C, "C")
      stopifnot(is_flag(params$fit_intercept), is_count(params$max_iter))
      s <- params$intercept_scaling
      A <- if (params$fit_intercept) cbind(X, s) else X
      Y <- signed_targets(y)
      theta <- vapply(seq_len(ncol(Y)), function(k) {
        squared_hinge(A, Y[, k], params$C, params$max_iter,
                      min(params$tol, 1e-10))
      }, numeric(ncol(A)))
      theta <- matrix(theta, ncol(A))
      p <- ncol(X)
      coef <- t(theta[seq_len(p), , drop = FALSE])
      colnames(coef) <- colnames(X)
      list(coef_ = coef,
           intercept_ = if (params$fit_intercept) theta[p + 1, ] * s else
             numeric(ncol(Y)))
    },
    decision_function = linear_decision
  )
})

# Minimise 0.5 ||w||^2 + C sum max(0, 1 - y A w)^2 by generalised Newton
squared_hinge <- function(A, y, C, max_iter, tol) {
  w <- numeric(ncol(A))
  value <- function(w) {
    m <- pmax(0, 1 - y * drop(A %*% w))
    0.5 * sum(w^2) + C * sum(m^2)
  }
  for (it in seq_len(max_iter)) {
    m <- 1 - y * drop(A %*% w)
    act <- m > 0
    g <- w - 2 * C * drop(crossprod(A[act, , drop = FALSE], y[act] * m[act]))
    if (max(abs(g)) <= tol * max(1, sum(abs(w)))) break
    H <- diag(1, ncol(A)) + 2 * C * crossprod(A[act, , drop = FALSE])
    step <- -solve(H, g)
    size <- 1
    v0 <- value(w)
    while (value(w + size * step) > v0 + 1e-4 * size * sum(step * g) &&
           size > 1e-10) size <- size / 2
    w <- w + size * step
  }
  w
}
