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
#' `$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `components_` (one row per component), `explained_variance_`,
#' `explained_variance_ratio_`, `singular_values_`, `mean_`, `n_components_`,
#' `n_features_in_` and `feature_names_in_`.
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
           singular_values_ = s$d[keep], mean_ = mean, n_components_ = k)
    },
    transform = function(self, X) {
      sweep(X, 2, self$mean_) %*% t(self$components_)
    }
  )
})
