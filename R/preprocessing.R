#' Standardise features
#'
#' Centres each column and divides by its population standard deviation (the
#' divisor is `n`, not `n - 1`), as `sklearn.preprocessing.StandardScaler` does.
#' Constant columns are centred and left unscaled.
#'
#' @section Construction:
#' `StandardScaler$new()`
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$inverse_transform(X)`
#' (back to the original units), `$partial_fit(X)` (add a batch of rows to what was
#' learnt so far), `$get_feature_names_out()`, `$set_params(...)` and
#' `$clone()`, which returns an unfitted copy.
#'
#' @section Fitted attributes:
#' `mean_`, `var_`, `scale_`, `n_samples_seen_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' scaler <- StandardScaler$new()
#' z <- scaler$fit_transform(iris[, 1:4])
#' colMeans(z)
#' scaler$scale_
StandardScaler <- list(new = function() {
  # variance no larger than rounding error counts as constant
  scaling <- function(n, mean, var) {
    eps <- .Machine$double.eps
    scale <- sqrt(var)
    scale[var <= n * eps * var + (n * mean * eps)^2] <- 1
    list(mean_ = mean, var_ = var, scale_ = scale, n_samples_seen_ = n)
  }
  new_estimator(
    "StandardScaler", "transformer", list(),
    fit = function(X, y, params) {
      m <- pool_moments(0, NULL, NULL, X)
      scaling(m$n, m$mean, m$var)
    },
    transform = function(self, X) {
      sweep(sweep(X, 2, self$mean_), 2, self$scale_, "/")
    },
    extra = function(obj, check) {
      obj$partial_fit <- function(X, y = NULL) {
        X <- batch_input(obj, check, X)
        m <- pool_moments(obj$n_samples_seen_ %||% 0, obj$mean_, obj$var_, X)
        list2env(scaling(m$n, m$mean, m$var), envir = obj)
        invisible(obj)
      }
      obj$inverse_transform <- function(X) {
        force(X)                       # which may fit this very object
        need_fit(obj)
        X <- transformed_rows(X, obj$n_features_in_, missing = TRUE)
        out <- sweep(sweep(X, 2, obj$scale_, "*"), 2, obj$mean_, "+")
        colnames(out) <- obj$feature_names_in_
        out
      }
      set_names_out(obj, identity)
    }
  )
})
