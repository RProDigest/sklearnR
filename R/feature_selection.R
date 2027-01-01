# Feature selection, following sklearn.feature_selection: the score functions,
# VarianceThreshold and the univariate filters. The selectors that wrap a model
# (SelectFromModel, RFE, RFECV, SequentialFeatureSelector) are in
# feature_selection_model.R.

# Shared selector machinery ----------------------------------------------------

# Feature names as scikit-learn writes them when X had none: x0, x1, ...
fs_names <- function(obj) {
  names <- obj$feature_names_in_
  if (is.null(names)) names <- paste0("x", seq_len(obj$n_features_in_) - 1)
  names
}

fs_select_columns <- function(X, mask) {
  force(X)                                 # validate X before warning
  if (!any(mask)) {
    warning("No features were selected: either the data is too noisy or the ",
            "selection test too strict.", call. = FALSE)
  }
  X[, which(mask), drop = FALSE]
}

# Adds $get_support(), $get_feature_names_out() and $inverse_transform() to a
# fitted selector whose kept features are in `support_`
fs_selector_methods <- function(obj) {
  fitted_mask <- function() {
    if (is.null(obj$support_)) stop("Call fit first", call. = FALSE)
    stats::setNames(obj$support_, fs_names(obj))
  }
  obj$get_support <- function(indices = FALSE) {
    stopifnot(is_flag(indices))
    mask <- fitted_mask()
    if (indices) which(unname(mask)) else mask
  }
  obj$get_feature_names_out <- function(input_features = NULL) {
    mask <- fitted_mask()
    if (is.null(input_features)) return(names(mask)[mask])
    if (!is.character(input_features) ||
        length(input_features) != length(mask) ||
        (!is.null(obj$feature_names_in_) &&
         !identical(input_features, obj$feature_names_in_))) {
      stop("input_features must match the feature names seen in fit",
           call. = FALSE)
    }
    input_features[mask]
  }
  obj$.names_out <- function(names) names[unname(fitted_mask())]
  obj$inverse_transform <- function(X) {
    mask <- fitted_mask()
    X <- as.matrix(X)
    if (is.null(dim(X)) || ncol(X) != sum(mask)) {
      stop("X has a different shape than during fitting.", call. = FALSE)
    }
    out <- matrix(if (is.numeric(X)) 0 else NA, nrow(X), length(mask),
                  dimnames = list(rownames(X), obj$feature_names_in_))
    storage.mode(out) <- storage.mode(X)
    out[, mask] <- X
    out
  }
}

# Numeric features that may hold NA or NaN but not infinite values
fs_numeric_na <- function(X) {
  X <- as.matrix(X)
  if (!is.numeric(X) || !length(X) || any(is.infinite(X)) ||
      anyDuplicated(colnames(X))) {
    stop("Supply numeric features with unique names; missing values are ",
         "allowed, infinite ones are not", call. = FALSE)
  }
  X
}

fs_check_y <- function(X, y, who) {
  if (is.null(y)) stop(who, " needs a target y", call. = FALSE)
  check_target(X, y)
}

# VarianceThreshold ------------------------------------------------------------

#' Remove low-variance features
#'
#' Drops every feature whose variance is not above `threshold`, following
#' `sklearn.feature_selection.VarianceThreshold`. It looks only at the
#' features, never at the target, so it suits unsupervised work too. Missing
#' values (`NA` or `NaN`) are allowed and left out of each variance.
#'
#' Variances are population variances (divisor `n`). With the default
#' `threshold = 0`, a feature's variance is replaced by its range when that is
#' smaller, so that constant features are removed even when rounding leaves a
#' tiny positive variance, as in scikit-learn.
#'
#' @section Construction:
#' `VarianceThreshold$new(threshold = 0)`
#'
#' * `threshold`: features with a variance at or below this are removed. Fitting
#'   stops with an error when no feature is above it.
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$get_support(indices =
#' FALSE)`, `$get_feature_names_out()`, `$inverse_transform(X)`,
#' `$set_params(...)` and `$clone()`.
#'
#' `$transform()` returns the kept columns of `X` as a matrix with their names.
#' `$get_support()` returns a logical vector named by feature, or with `indices
#' = TRUE` the positions of the kept features counted from 1. A feature matrix
#' without column names gets scikit-learn's names `x0`, `x1`, ... in
#' `$get_feature_names_out()`. `$inverse_transform()` puts the kept columns
#' back in place and fills the removed ones with 0.
#'
#' @section Fitted attributes:
#' `variances_`, `support_` (the logical mask behind `$get_support()`),
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' X <- cbind(mtcars[c("mpg", "wt")], constant = 1)
#' selector <- VarianceThreshold$new()
#' head(selector$fit_transform(X), 3)
#' selector$variances_
#'
#' # missing values are left out of each variance
#' selector <- VarianceThreshold$new(threshold = 100)
#' selector$fit(airquality)$get_feature_names_out()
VarianceThreshold <- list(new = function(threshold = 0) {
  new_estimator(
    "VarianceThreshold", "transformer", list(threshold = threshold),
    input = fs_numeric_na,
    fit = function(X, y, params) {
      threshold <- params$threshold
      if (!is.numeric(threshold) || length(threshold) != 1 ||
          is.na(threshold) || threshold < 0) {
        stop("threshold must be a number of at least 0", call. = FALSE)
      }
      variances <- apply(X, 2, function(v) {
        v <- v[!is.na(v)]
        if (!length(v)) return(NaN)
        mean((v - mean(v))^2)
      })
      if (threshold == 0) {
        range <- apply(X, 2, function(v) {
          if (anyNA(v)) NaN else max(v) - min(v)
        })
        variances <- ifelse(is.na(range), variances, pmin(variances, range))
      }
      variances <- stats::setNames(variances, colnames(X))
      keep <- is.finite(variances) & variances > threshold
      if (!any(keep)) {
        stop(sprintf("No feature in X meets the variance threshold %.5f%s",
                     threshold,
                     if (nrow(X) == 1) " (X contains only one sample)" else ""),
             call. = FALSE)
      }
      list(variances_ = variances, support_ = unname(keep))
    },
    transform = function(self, X) fs_select_columns(X, self$support_),
    extra = function(obj, check) fs_selector_methods(obj)
  )
})

# Score functions --------------------------------------------------------------

#' Univariate scores for feature selection
#'
#' Test statistics that score each feature on its own against the target, as
#' the functions of the same names in `sklearn.feature_selection` do. They are
#' the usual `score_func` of [SelectKBest] and the other univariate selectors.
#'
#' * `f_classif()`: the one-way ANOVA F statistic of each feature across the
#'   classes of `y`, with its p-value.
#' * `f_oneway()`: the same test for groups of samples given one by one.
#' * `r_regression()`: Pearson's correlation of each feature with a numeric `y`.
#' * `f_regression()`: the F statistic of the simple regression of `y` on each
#'   feature, \eqn{F = r^2 / (1 - r^2) \times (n - 2)}, with its p-value.
#' * `chi2()`: the chi-squared statistic between each non-negative feature
#'   (such as counts or frequencies) and the classes of `y`, with its p-value.
#'
#' A constant feature has an undefined F statistic. `f_classif()` and
#' `f_oneway()` return `NaN` for it, with a warning when some other feature is
#' also uninformative; `f_regression()` and `r_regression()` replace undefined
#' values as scikit-learn does when `force_finite = TRUE`: a correlation or F of
#' 0 and a p-value of 1 for a constant feature or target, and the largest
#' double instead of an infinite F for a perfectly correlated one.
#'
#' @param X Numeric matrix or data frame of features.
#' @param y Target with one value per row: classes for `f_classif()` and
#'   `chi2()`, numbers for `f_regression()` and `r_regression()`.
#' @param ... For `f_oneway()`, two or more groups: numeric vectors, or
#'   matrices with the same columns.
#' @param center Whether to centre `X` and `y` first. Without centring, the
#'   statistic describes a regression through the origin and the F test has
#'   `n - 1` degrees of freedom.
#' @param force_finite Whether to replace undefined and infinite values, as
#'   described above.
#' @return `r_regression()` returns a vector of correlations named by feature.
#'   The others return a list of two vectors named by feature, scikit-learn's
#'   pair: `f_statistic` and `p_values`, or for `chi2()`, `chi2` and
#'   `p_values`.
#' @seealso [mutual_info_classif()] for a score that also catches non-linear
#'   dependence.
#' @name univariate_scores
#' @examples
#' f_classif(iris[1:4], iris$Species)
#' f_regression(mtcars[-1], mtcars$mpg)$p_values
#' r_regression(mtcars[c("wt", "hp")], mtcars$mpg)
#' chi2(mtcars[c("cyl", "gear", "carb")], mtcars$am)
#' f_oneway(iris$Sepal.Width[1:50], iris$Sepal.Width[51:100])
NULL

#' @rdname univariate_scores
#' @export
f_oneway <- function(...) {
  groups <- lapply(list(...), function(a) {
    a <- as.matrix(a)
    if (!is.numeric(a) || !length(a) || any(!is.finite(a))) {
      stop("Each group must hold complete numeric values", call. = FALSE)
    }
    a
  })
  if (length(groups) < 2) stop("Supply at least two groups", call. = FALSE)
  if (length(unique(vapply(groups, ncol, 0))) != 1) {
    stop("Every group must have the same columns", call. = FALSE)
  }
  sizes <- vapply(groups, nrow, 0)
  n <- sum(sizes)
  k <- length(groups)
  sums <- lapply(groups, colSums)
  ss_all <- Reduce(`+`, lapply(groups, function(a) colSums(a^2)))
  square_all <- Reduce(`+`, sums)^2
  sstot <- ss_all - square_all / n
  ssbn <- Reduce(`+`, Map(function(s, m) s^2 / m, sums, sizes)) - square_all / n
  sswn <- sstot - ssbn
  msb <- ssbn / (k - 1)
  msw <- sswn / (n - k)
  if (any(msb == 0) && any(msw == 0)) {
    warning("Features ", paste(which(msw == 0), collapse = ", "),
            " are constant.", call. = FALSE)
  }
  f <- unname(msb / msw)
  p <- stats::pf(f, k - 1, n - k, lower.tail = FALSE)
  names(f) <- names(p) <- colnames(groups[[1]])
  list(f_statistic = f, p_values = p)
}

#' @rdname univariate_scores
#' @export
f_classif <- function(X, y) {
  X <- features(X)
  check_target(X, y)
  labels <- class_labels(y)
  do.call(f_oneway, lapply(labels, function(k) {
    X[which(y == k), , drop = FALSE]
  }))
}

#' @rdname univariate_scores
#' @export
chi2 <- function(X, y) {
  X <- features(X)
  check_target(X, y)
  if (any(X < 0)) stop("Input X must be non-negative.", call. = FALSE)
  labels <- class_labels(y)
  Y <- outer(as.character(y), as.character(labels), "==") * 1
  if (length(labels) == 1) Y <- cbind(1 - Y, Y)
  observed <- crossprod(Y, X)
  expected <- outer(colMeans(Y), colSums(X))
  statistic <- colSums((observed - expected)^2 / expected)
  p <- stats::pchisq(statistic, nrow(observed) - 1, lower.tail = FALSE)
  names(statistic) <- names(p) <- colnames(X)
  list(chi2 = statistic, p_values = p)
}

#' @rdname univariate_scores
#' @export
r_regression <- function(X, y, center = TRUE, force_finite = TRUE) {
  X <- features(X)
  check_target(X, y)
  check_numeric_target(y)
  stopifnot(is_flag(center), is_flag(force_finite))
  y <- as.numeric(y)
  if (center) {
    y <- y - mean(y)
    norms <- sqrt(colSums(X^2) - nrow(X) * colMeans(X)^2)
  } else {
    norms <- sqrt(colSums(X^2))
  }
  r <- drop(crossprod(X, y)) / norms / sqrt(sum(y^2))
  if (force_finite) r[is.nan(r)] <- 0
  stats::setNames(r, colnames(X))
}

#' @rdname univariate_scores
#' @export
f_regression <- function(X, y, center = TRUE, force_finite = TRUE) {
  r <- r_regression(X, y, center = center, force_finite = force_finite)
  dof <- length(y) - if (center) 2 else 1
  f <- r^2 / (1 - r^2) * dof
  p <- stats::pf(f, 1, dof, lower.tail = FALSE)
  if (force_finite) {
    f[is.infinite(f)] <- .Machine$double.xmax
    undefined <- is.nan(f)
    f[undefined] <- 0
    p[undefined] <- 1
  }
  list(f_statistic = f, p_values = p)
}

# Mutual information -----------------------------------------------------------

#' Mutual information between features and a target
#'
#' Estimates how much knowing each feature tells about the target, in nats, as
#' `sklearn.feature_selection.mutual_info_classif()` and
#' `mutual_info_regression()` do. Zero means independence; unlike an F test,
#' the estimate also picks up non-linear dependence.
#'
#' Continuous variables use the k-nearest-neighbour estimators of Kraskov,
#' Stoegbauer and Grassberger (2004) and, between a continuous and a discrete
#' variable, of Ross (2014), on features scaled to unit variance. Two discrete
#' variables use the counts in their contingency table, as
#' `sklearn.metrics.mutual_info_score()` does. Negative estimates are set to 0.
#'
#' As in scikit-learn, a tiny amount of noise (about \eqn{10^{-10}} of each
#' feature's scale) is added to continuous features, and to a continuous
#' target, to break ties between equal values, so results depend slightly on
#' `random_state`. A whole-number `random_state` draws the same noise as
#' NumPy's `RandomState` with that seed, so the estimates are those of
#' scikit-learn with the same `random_state`. With `NULL`, R's own random
#' stream is used, so [set.seed()] applies.
#'
#' The neighbour searches compare every pair of rows, so the time grows with
#' the square of the number of rows.
#'
#' To use these as the `score_func` of a selector with other settings, wrap
#' them: `function(X, y) mutual_info_classif(X, y, random_state = 0)`.
#'
#' @inheritParams univariate_scores
#' @param y Target: classes for `mutual_info_classif()`, numbers for
#'   `mutual_info_regression()`.
#' @param discrete_features Which features are discrete: `"auto"` or `FALSE`
#'   (none), `TRUE` (all), a logical vector with one value per feature, the
#'   positions of the discrete features counted from 1, or their names.
#' @param n_neighbors Neighbours used by the continuous estimators. More
#'   neighbours lower the variance and raise the bias.
#' @param random_state Optional seed from 0 to 2^32 - 1 for the noise.
#' @return A vector of estimates named by feature.
#' @references Kraskov, A., Stoegbauer, H. and Grassberger, P. (2004).
#'   Estimating mutual information. *Physical Review E*, 69, 066138.
#'
#'   Ross, B. C. (2014). Mutual information between discrete and continuous
#'   data sets. *PLoS ONE*, 9(2), e87357.
#' @name mutual_info
#' @examples
#' mutual_info_classif(iris[1:4], iris$Species, random_state = 0)
#' mutual_info_regression(mtcars[c("wt", "hp", "cyl")], mtcars$mpg,
#'                        discrete_features = "cyl", random_state = 0)
NULL

#' @rdname mutual_info
#' @export
mutual_info_regression <- function(X, y, discrete_features = "auto",
                                   n_neighbors = 3, random_state = NULL) {
  X <- features(X)
  check_target(X, y)
  check_numeric_target(y)
  fs_estimate_mi(X, as.numeric(y), discrete_features, FALSE, n_neighbors,
                 random_state)
}

#' @rdname mutual_info
#' @export
mutual_info_classif <- function(X, y, discrete_features = "auto",
                                n_neighbors = 3, random_state = NULL) {
  X <- features(X)
  check_target(X, y)
  if (is.numeric(y) && any(y != round(y))) {
    stop("Unknown label type: continuous. Use mutual_info_regression() for a ",
         "numeric target", call. = FALSE)
  }
  fs_estimate_mi(X, y, discrete_features, TRUE, n_neighbors, random_state)
}

fs_discrete_mask <- function(discrete_features, X) {
  p <- ncol(X)
  d <- discrete_features
  if (identical(d, "auto")) return(rep(FALSE, p))
  if (is_flag(d)) return(rep(d, p))
  if (is.logical(d) && length(d) == p && !anyNA(d)) return(unname(d))
  if (is.character(d) && !anyNA(d) && all(d %in% colnames(X))) {
    return(colnames(X) %in% d)
  }
  if (is.numeric(d) && length(d) && all(d == floor(d)) && all(d >= 1) &&
      all(d <= p)) {
    return(seq_len(p) %in% d)
  }
  stop("discrete_features must be \"auto\", TRUE, FALSE, a logical vector ",
       "with one value per feature, feature positions counted from 1 or ",
       "feature names", call. = FALSE)
}

# Population standard deviation, with scikit-learn's guard for constants
fs_unit_scale <- function(v) {
  s <- sqrt(mean((v - mean(v))^2))
  if (s < 10 * .Machine$double.eps) s <- 1
  v / s
}

fs_estimate_mi <- function(X, y, discrete_features, discrete_target,
                           n_neighbors, random_state) {
  if (!is_count(n_neighbors)) {
    stop("n_neighbors must be a whole number of at least 1", call. = FALSE)
  }
  discrete <- fs_discrete_mask(discrete_features, X)
  n <- nrow(X)
  normal <- if (is.null(random_state)) stats::rnorm else
    fs_numpy_normal(random_state)
  continuous <- which(!discrete)
  if (length(continuous)) {
    for (j in continuous) X[, j] <- fs_unit_scale(X[, j])
    means <- pmax(1, colMeans(abs(X[, continuous, drop = FALSE])))
    # NumPy fills its noise row by row
    noise <- matrix(normal(n * length(continuous)), n, byrow = TRUE)
    X[, continuous] <- X[, continuous] + 1e-10 * sweep(noise, 2, means, "*")
  }
  if (!discrete_target) {
    y <- fs_unit_scale(y)
    y <- y + 1e-10 * max(1, mean(abs(y))) * normal(n)
  }
  mi <- vapply(seq_len(ncol(X)), function(j) {
    x <- X[, j]
    if (discrete[j] && discrete_target) return(fs_mi_discrete(x, y))
    if (discrete[j]) return(fs_mi_mixed(y, x, n_neighbors))
    if (discrete_target) return(fs_mi_mixed(x, y, n_neighbors))
    fs_mi_continuous(x, y, n_neighbors)
  }, 0)
  stats::setNames(mi, colnames(X))
}

# The largest double below r (NumPy's nextafter(r, 0)) for r >= 0
fs_below <- function(r) {
  if (r <= 0) return(0)
  e <- floor(log2(r))
  if (2^e > r) e <- e - 1
  if (2^(e + 1) <= r) e <- e + 1
  r - 2^(e - if (r == 2^e) 53 else 52)
}

# Kraskov's estimator for two continuous variables. As in scikit-learn, the
# radius is one step below the distance to the k-th neighbour in the max norm.
fs_mi_continuous <- function(x, y, k) {
  n <- length(x)
  if (k >= n) {
    stop("n_neighbors must be below the number of rows", call. = FALSE)
  }
  nx <- ny <- numeric(n)
  for (i in seq_len(n)) {
    dx <- abs(x - x[i])
    dy <- abs(y - y[i])
    d <- pmax(dx, dy)
    d[i] <- Inf
    r <- fs_below(sort(d, partial = k)[k])
    nx[i] <- sum(dx <= r) - 1
    ny[i] <- sum(dy <= r) - 1
  }
  mi <- digamma(n) + digamma(k) - mean(digamma(nx + 1)) - mean(digamma(ny + 1))
  max(0, mi)
}

# Distance from c[i] to its k-th neighbour within a class. scikit-learn
# searches a k-d tree, which gives exact distances, unless k is at least half
# the class size; it then computes squared distances as x^2 - 2xy + y^2, where
# rounding can leave a point a small distance from itself, and drops the
# point itself, or the nearest one when the point is not among the k + 1
# nearest. Both are reproduced here.
fs_class_radius <- function(c, i, k) {
  if (k < length(c) %/% 2) {
    d <- abs(c - c[i])
    d[i] <- Inf
    return(sort(d, partial = k)[k])
  }
  d <- sqrt(pmax(0, (c[i]^2 + -2 * (c[i] * c)) + c^2))
  self <- d[i]
  others <- sort(d[-i])
  if (k < length(others) && self > others[k + 1]) others[k + 1] else others[k]
}

# Ross's estimator for a continuous c and a discrete d
fs_mi_mixed <- function(c, d, k) {
  n <- length(c)
  radius <- counts <- k_all <- numeric(n)
  labels <- as.character(d)
  for (label in unique(labels)) {
    rows <- which(labels == label)
    counts[rows] <- length(rows)
    if (length(rows) > 1) {
      kk <- min(k, length(rows) - 1)
      for (i in seq_along(rows)) {
        radius[rows[i]] <- fs_class_radius(c[rows], i, kk)
      }
      k_all[rows] <- kk
    }
  }
  keep <- counts > 1
  c <- c[keep]
  radius <- radius[keep]
  # the k-d tree compares squared distances
  m <- vapply(seq_along(c), function(i) {
    sum((c - c[i])^2 <= fs_below(radius[i])^2)
  }, 0)
  mi <- digamma(sum(keep)) + mean(digamma(k_all[keep])) -
    mean(digamma(counts[keep])) - mean(digamma(m))
  max(0, mi)
}

# Mutual information of two discrete variables, as mutual_info_score()
fs_mi_discrete <- function(x, y) {
  table <- table(as.character(x), as.character(y))
  pi <- rowSums(table)
  pj <- colSums(table)
  if (length(pi) == 1 || length(pj) == 1) return(0)
  nz <- which(table > 0, arr.ind = TRUE)
  value <- table[nz]
  total <- sum(table)
  share <- value / total
  log_outer <- -log(pi[nz[, 1]] * pj[nz[, 2]]) + log(sum(pi)) + log(sum(pj))
  mi <- share * (log(value) - log(total)) + share * log_outer
  mi[abs(mi) < .Machine$double.eps] <- 0
  max(0, sum(mi))
}

# numpy.random.RandomState(seed).standard_normal(): the legacy polar method,
# fed with 53-bit doubles built from the same Mersenne Twister stream as
# make_shuffler(). Successive calls continue the stream, keeping the spare
# value of each pair as NumPy does.
fs_numpy_normal <- function(seed) {
  state <- numpy_state(seed)
  buffer <- numeric()
  used <- 0
  spare <- NULL
  next_word <- function() {
    if (used == length(buffer)) {
      old <- get_seed()
      on.exit(restore_seed(old))
      assign(".Random.seed", state, envir = globalenv())
      buffer <<- floor(stats::runif(1024) * 2^32)
      state <<- get_seed()
      used <<- 0
    }
    used <<- used + 1
    buffer[used]
  }
  next_double <- function() {
    a <- next_word() %/% 32
    b <- next_word() %/% 64
    (a * 67108864 + b) / 9007199254740992
  }
  function(n) {
    out <- numeric(n)
    for (i in seq_len(n)) {
      if (!is.null(spare)) {
        out[i] <- spare
        spare <<- NULL
        next
      }
      repeat {
        x1 <- 2 * next_double() - 1
        x2 <- 2 * next_double() - 1
        r2 <- x1 * x1 + x2 * x2
        if (r2 < 1 && r2 != 0) break
      }
      f <- sqrt(-2 * log(r2) / r2)
      spare <<- f * x1
      out[i] <- f * x2
    }
    out
  }
}

# Univariate selectors ---------------------------------------------------------

#' Select features by univariate tests
#'
#' Score each feature on its own against the target with `score_func`, then
#' keep the best, following the selectors of the same names in
#' `sklearn.feature_selection`:
#'
#' * `SelectKBest`: the `k` highest scores.
#' * `SelectPercentile`: the highest `percentile` per cent of the scores.
#' * `SelectFpr`: p-values below `alpha` (false positive rate).
#' * `SelectFdr`: p-values passing the Benjamini-Hochberg procedure at false
#'   discovery rate `alpha`.
#' * `SelectFwe`: p-values below `alpha` divided by the number of features
#'   (Bonferroni, family-wise error).
#' * `GenericUnivariateSelect`: any of these, chosen by `mode`, with its
#'   setting in `param`.
#'
#' Ties are broken as in scikit-learn: `SelectKBest` keeps the later of equal
#' scores, `SelectPercentile` the earlier. Undefined (`NaN`) scores rank
#' lowest.
#'
#' @section Construction:
#' `SelectKBest$new(score_func = f_classif, k = 10)`
#'
#' `SelectPercentile$new(score_func = f_classif, percentile = 10)`
#'
#' `SelectFpr$new(score_func = f_classif, alpha = 0.05)`, and likewise
#' `SelectFdr` and `SelectFwe`.
#'
#' `GenericUnivariateSelect$new(score_func = f_classif, mode = "percentile",
#' param = 1e-5)`
#'
#' * `score_func`: a function of `(X, y)` returning one score per feature, or a
#'   list of scores and p-values, such as [f_classif()], [f_regression()],
#'   [chi2()], [r_regression()], [mutual_info_classif()] or
#'   [mutual_info_regression()]. Use `f_classif`, `chi2` or
#'   `mutual_info_classif` for classes and `f_regression`, `r_regression` or
#'   `mutual_info_regression` for numbers. The `alpha` selectors need
#'   p-values.
#' * `k`: number of features to keep, from 0 up, or `"all"`. More than there
#'   are keeps all, with a warning.
#' * `percentile`: share of the features to keep, from 0 to 100.
#' * `alpha`: the error rate, from 0 to 1.
#' * `mode`: `"percentile"`, `"k_best"`, `"fpr"`, `"fdr"` or `"fwe"`.
#'
#' @section Methods:
#' `$fit(X, y)`, `$transform(X)`, `$fit_transform(X, y)`, `$get_support(indices
#' = FALSE)`, `$get_feature_names_out()`, `$inverse_transform(X)`,
#' `$set_params(...)` and `$clone()`, as for [VarianceThreshold]. A new
#' setting takes effect at the next fit. The selectors work as steps of a
#' [Pipeline] and their settings can be tuned by [GridSearchCV].
#'
#' @section Fitted attributes:
#' `scores_`, `pvalues_` (`NULL` when `score_func` gives none), `support_`,
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name univariate_selection
#' @examples
#' selector <- SelectKBest$new(f_classif, k = 2)
#' head(selector$fit_transform(iris[1:4], iris$Species), 3)
#' selector$scores_
#'
#' SelectFdr$new(f_regression, alpha = 0.01)$fit(mtcars[-1], mtcars$mpg)$
#'   get_feature_names_out()
#'
#' model <- Pipeline$new(list(
#'   select = SelectPercentile$new(f_regression, percentile = 30),
#'   regress = LinearRegression$new()
#' ))
#' model$fit(mtcars[-1], mtcars$mpg)$score(mtcars[-1], mtcars$mpg)
NULL

fs_univariate <- function(name, params, mask) {
  new_estimator(
    name, "transformer", params,
    fit = function(X, y, params) {
      fs_check_y(X, y, name)
      if (!is.function(params$score_func)) {
        stop("score_func must be a function of (X, y)", call. = FALSE)
      }
      result <- params$score_func(X, y)
      pvalues <- NULL
      if (is.list(result)) {
        if (length(result) != 2) {
          stop("score_func must return scores, or a list of scores and ",
               "p-values", call. = FALSE)
        }
        pvalues <- stats::setNames(as.numeric(result[[2]]), colnames(X))
        result <- result[[1]]
      }
      scores <- stats::setNames(as.numeric(result), colnames(X))
      if (length(scores) != ncol(X) ||
          (!is.null(pvalues) && length(pvalues) != ncol(X))) {
        stop("score_func must return one score per feature", call. = FALSE)
      }
      support <- mask(scores, pvalues, params, ncol(X))
      list(scores_ = scores, pvalues_ = pvalues, support_ = support)
    },
    transform = function(self, X) fs_select_columns(X, self$support_),
    extra = function(obj, check) fs_selector_methods(obj)
  )
}

# NaN scores rank lowest
fs_clean_nans <- function(scores) {
  scores[is.nan(scores) | is.na(scores)] <- -.Machine$double.xmax
  scores
}

fs_need_pvalues <- function(pvalues) {
  if (is.null(pvalues)) {
    stop("This selector needs a score_func that returns p-values",
         call. = FALSE)
  }
  pvalues
}

fs_check_alpha <- function(alpha) {
  if (!is.numeric(alpha) || length(alpha) != 1 || is.na(alpha) ||
      alpha < 0 || alpha > 1) {
    stop("alpha must be a number from 0 to 1", call. = FALSE)
  }
}

fs_kbest_mask <- function(scores, pvalues, k, p) {
  if (identical(k, "all")) return(rep(TRUE, p))
  if (!is.numeric(k) || length(k) != 1 || is.na(k) || k < 0 || k != floor(k)) {
    stop("k must be a whole number from 0 up, or \"all\"", call. = FALSE)
  }
  if (k > p) {
    warning("k=", k, " is greater than n_features=", p, ". All the features ",
            "will be returned.", call. = FALSE)
  }
  mask <- rep(FALSE, p)
  if (k == 0) return(mask)
  rank <- order(fs_clean_nans(scores), method = "radix")   # stable, ascending
  mask[utils::tail(rank, k)] <- TRUE
  mask
}

fs_percentile_mask <- function(scores, pvalues, percentile, p) {
  if (!is.numeric(percentile) || length(percentile) != 1 ||
      is.na(percentile) || percentile < 0 || percentile > 100) {
    stop("percentile must be a number from 0 to 100", call. = FALSE)
  }
  if (percentile == 100) return(rep(TRUE, p))
  if (percentile == 0) return(rep(FALSE, p))
  scores <- unname(fs_clean_nans(scores))
  threshold <- stats::quantile(scores, (100 - percentile) / 100,
                               names = FALSE, type = 7)
  mask <- scores > threshold
  ties <- which(scores == threshold)
  if (length(ties)) {
    room <- floor(p * percentile / 100) - sum(mask)
    # Python's ties[:room], where a negative room counts from the end
    take <- if (room >= 0) min(room, length(ties)) else
      max(length(ties) + room, 0)
    mask[ties[seq_len(take)]] <- TRUE
  }
  mask
}

fs_fpr_mask <- function(scores, pvalues, alpha, p) {
  fs_check_alpha(alpha)
  unname(fs_need_pvalues(pvalues) < alpha)
}

fs_fdr_mask <- function(scores, pvalues, alpha, p) {
  fs_check_alpha(alpha)
  pvalues <- unname(fs_need_pvalues(pvalues))
  sorted <- sort(pvalues, method = "radix")
  passed <- sorted[sorted <= alpha / p * seq_len(p)]
  if (!length(passed)) return(rep(FALSE, p))
  pvalues <= max(passed)
}

fs_fwe_mask <- function(scores, pvalues, alpha, p) {
  fs_check_alpha(alpha)
  unname(fs_need_pvalues(pvalues) < alpha / p)
}

#' @rdname univariate_selection
#' @format NULL
#' @usage NULL
#' @export
SelectKBest <- list(new = function(score_func = f_classif, k = 10) {
  fs_univariate("SelectKBest", list(score_func = score_func, k = k),
                function(scores, pvalues, params, p) {
                  fs_kbest_mask(scores, pvalues, params$k, p)
                })
})

#' @rdname univariate_selection
#' @format NULL
#' @usage NULL
#' @export
SelectPercentile <- list(new = function(score_func = f_classif,
                                        percentile = 10) {
  fs_univariate("SelectPercentile",
                list(score_func = score_func, percentile = percentile),
                function(scores, pvalues, params, p) {
                  fs_percentile_mask(scores, pvalues, params$percentile, p)
                })
})

#' @rdname univariate_selection
#' @format NULL
#' @usage NULL
#' @export
SelectFpr <- list(new = function(score_func = f_classif, alpha = 0.05) {
  fs_univariate("SelectFpr", list(score_func = score_func, alpha = alpha),
                function(scores, pvalues, params, p) {
                  fs_fpr_mask(scores, pvalues, params$alpha, p)
                })
})

#' @rdname univariate_selection
#' @format NULL
#' @usage NULL
#' @export
SelectFdr <- list(new = function(score_func = f_classif, alpha = 0.05) {
  fs_univariate("SelectFdr", list(score_func = score_func, alpha = alpha),
                function(scores, pvalues, params, p) {
                  fs_fdr_mask(scores, pvalues, params$alpha, p)
                })
})

#' @rdname univariate_selection
#' @format NULL
#' @usage NULL
#' @export
SelectFwe <- list(new = function(score_func = f_classif, alpha = 0.05) {
  fs_univariate("SelectFwe", list(score_func = score_func, alpha = alpha),
                function(scores, pvalues, params, p) {
                  fs_fwe_mask(scores, pvalues, params$alpha, p)
                })
})

#' @rdname univariate_selection
#' @format NULL
#' @usage NULL
#' @export
GenericUnivariateSelect <- list(new = function(score_func = f_classif,
                                               mode = "percentile",
                                               param = 1e-5) {
  modes <- list(percentile = fs_percentile_mask, k_best = fs_kbest_mask,
                fpr = fs_fpr_mask, fdr = fs_fdr_mask, fwe = fs_fwe_mask)
  fs_univariate("GenericUnivariateSelect",
                list(score_func = score_func, mode = mode, param = param),
                function(scores, pvalues, params, p) {
                  if (!is.character(params$mode) || length(params$mode) != 1 ||
                      !params$mode %in% names(modes)) {
                    stop("mode must be one of: ",
                         paste(names(modes), collapse = ", "), call. = FALSE)
                  }
                  modes[[params$mode]](scores, pvalues, params$param, p)
                })
})
