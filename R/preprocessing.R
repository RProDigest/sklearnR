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
#' `$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$set_params(...)` and
#' `$clone()`, which returns an unfitted copy.
#'
#' @section Fitted attributes:
#' `mean_`, `var_`, `scale_`, `n_features_in_` and `feature_names_in_`.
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
  new_estimator(
    "StandardScaler", "transformer", list(),
    fit = function(X, y, params) {
      n <- nrow(X)
      eps <- .Machine$double.eps
      mean <- colMeans(X)
      var <- colMeans(sweep(X, 2, mean)^2)
      scale <- sqrt(var)
      # variance no larger than rounding error counts as constant
      scale[var <= n * eps * var + (n * mean * eps)^2] <- 1
      list(mean_ = mean, var_ = var, scale_ = scale)
    },
    transform = function(self, X) {
      sweep(sweep(X, 2, self$mean_), 2, self$scale_, "/")
    }
  )
})
