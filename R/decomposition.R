#' Principal component analysis
#'
#' Exact PCA by singular value decomposition, following
#' `sklearn.decomposition.PCA`. Each component is signed so that its loading of
#' largest absolute value is positive, which is scikit-learn's convention.
#'
#' @section Construction:
#' `PCA$new(n_components = NULL)`
#'
#' `n_components` is one of
#' * `NULL`: keep every component;
#' * a whole number: keep that many;
#' * a number strictly between 0 and 1: keep the fewest components whose
#'   cumulative explained variance ratio exceeds it.
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)`, `$fit_transform(X)`,
#' `$inverse_transform(X)` (from components back to the features),
#' `$get_feature_names_out()`, `$set_params(...)` and `$clone()`. As a
#' probabilistic model it also has `$score_samples(X)` (the log-likelihood of
#' each row), `$score(X)` (their mean), `$get_covariance()` and
#' `$get_precision()`.
#'
#' @section Fitted attributes:
#' `components_` (one row per component), `explained_variance_`,
#' `explained_variance_ratio_`, `singular_values_`, `mean_`, `n_components_`,
#' `noise_variance_`, `n_samples_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' pca <- PCA$new(n_components = 0.95)$fit(iris[, 1:4])
#' pca$n_components_
#' pca$explained_variance_ratio_
#' head(pca$transform(iris[, 1:4]))
PCA <- list(new = function(n_components = NULL) {
  new_estimator(
    "PCA", "transformer", list(n_components = n_components),
    fit = function(X, y, params) {
      k <- params$n_components
      most <- min(dim(X))
      if (nrow(X) < 2) stop("PCA needs at least two rows", call. = FALSE)
      fraction <- is.numeric(k) && length(k) == 1 && !is.na(k) && k > 0 && k < 1
      if (!is.null(k) && !fraction && !(is_count(k) && k <= most)) {
        stop("n_components must be NULL, a fraction between 0 and 1, or a ",
             "whole number up to ", most, call. = FALSE)
      }
      mean <- colMeans(X)
      s <- svd(sweep(X, 2, mean), nu = 0, nv = most)
      loadings <- s$v
      top <- max.col(t(abs(loadings)), ties.method = "first")
      sign <- sign(loadings[cbind(top, seq_len(most))])
      variance <- s$d^2 / (nrow(X) - 1)
      ratio <- variance / sum(variance)
      if (is.null(k)) k <- most
      if (fraction) k <- min(sum(cumsum(ratio) <= k) + 1, most)
      keep <- seq_len(k)
      components <- t(loadings[, keep, drop = FALSE]) * sign[keep]
      dimnames(components) <- list(paste0("PC", keep), colnames(X))
      list(components_ = components, explained_variance_ = variance[keep],
           explained_variance_ratio_ = ratio[keep],
           singular_values_ = s$d[keep], mean_ = mean, n_components_ = k,
           n_samples_ = nrow(X),
           noise_variance_ = if (k < most) mean(variance[-keep]) else 0)
    },
    transform = function(self, X) {
      sweep(X, 2, self$mean_) %*% t(self$components_)
    },
    extra = function(obj, check) {
      obj$inverse_transform <- function(X) {
        force(X)                       # which may fit this very object
        need_fit(obj)
        Z <- transformed_rows(X, obj$n_components_)
        out <- sweep(Z %*% obj$components_, 2, obj$mean_, "+")
        colnames(out) <- obj$feature_names_in_
        out
      }
      obj$get_covariance <- function() dc_pca_covariance(obj)
      obj$get_precision <- function() solve(dc_pca_covariance(obj))
      obj$score_samples <- function(X) {
        centred <- sweep(check(X), 2, obj$mean_)
        precision <- obj$get_precision()
        -0.5 * unname(rowSums((centred %*% precision) * centred)) -
          0.5 * (ncol(centred) * log(2 * pi) - co_logdet(precision))
      }
      obj$score <- function(X, y = NULL) mean(obj$score_samples(X))
    }
  )
})
