#' AdaBoost regression
#'
#' The AdaBoost.R2 algorithm of `sklearn.ensemble.AdaBoostRegressor`. Each
#' round fits a copy of the base regressor to a bootstrap sample drawn with
#' the current row weights, measures every row's error relative to the
#' largest (linearly, squared or exponentially), weights the copy by
#' \eqn{\log(1 / \beta)} with \eqn{\beta = \bar{L} / (1 - \bar{L})}, and
#' shrinks the weights of the rows it predicts well. Predictions are the
#' weighted median of the copies' predictions. Stopping rules (a perfect
#' copy, or an average loss of 0.5 or more) are scikit-learn's.
#'
#' The bootstrap samples come from R's random numbers, so results agree with
#' scikit-learn's statistically rather than draw for draw.
#'
#' @section Construction:
#' `AdaBoostRegressor$new(estimator = NULL, n_estimators = 50,
#' learning_rate = 1, loss = "linear", random_state = NULL)`
#'
#' * `estimator`: any regressor of this package; `NULL` means
#'   `DecisionTreeRegressor$new(max_depth = 3)`, as in scikit-learn. Copies
#'   that take a `random_state` get one drawn from `random_state`.
#' * `loss`: `"linear"`, `"square"` or `"exponential"`.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$staged_predict(X)` (a list with the
#' predictions after each round), `$score(X, y)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `estimators_`, `estimator_weights_` and `estimator_errors_` (one value per
#' requested round; rounds not run keep weight 0 and error 1, as in
#' scikit-learn), `feature_importances_` (when the copies have them),
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' ada <- AdaBoostRegressor$new(n_estimators = 20, random_state = 0)
#' ada$fit(mtcars[-1], mtcars$mpg)$score(mtcars[-1], mtcars$mpg)
AdaBoostRegressor <- list(new = function(estimator = NULL, n_estimators = 50,
                                         learning_rate = 1, loss = "linear",
                                         random_state = NULL) {
  new_estimator(
    "AdaBoostRegressor", "regressor",
    list(estimator = estimator, n_estimators = n_estimators,
         learning_rate = learning_rate, loss = loss,
         random_state = random_state),
    fit = function(X, y, params) {
      base <- params$estimator
      if (is.null(base)) base <- DecisionTreeRegressor$new(max_depth = 3)
      if (!inherits(base, "sklearnR_estimator") || base$kind != "regressor") {
        stop("estimator must be NULL or a regressor", call. = FALSE)
      }
      check_positive(params$learning_rate, "learning_rate")
      if (!is_count(params$n_estimators)) {
        stop("n_estimators must be a whole number from 1", call. = FALSE)
      }
      losses <- c("linear", "square", "exponential")
      if (!is.character(params$loss) || length(params$loss) != 1 ||
          !params$loss %in% losses) {
        stop("loss must be one of: ", paste(losses, collapse = ", "),
             call. = FALSE)
      }
      with_seed(params$random_state, hgb_ada_boost(X, y, base, params))
    },
    predict = function(self, X) {
      hgb_ada_median(self, X, length(self$estimators_))
    },
    extra = function(obj, check) {
      obj$staged_predict <- function(X) {
        X <- check(X)
        lapply(seq_along(obj$estimators_), function(k) {
          hgb_ada_median(obj, X, k)
        })
      }
      add_staged_score(obj, r2_score)
    }
  )
})

hgb_ada_boost <- function(X, y, base, params) {
  n <- nrow(X)
  total <- params$n_estimators
  lr <- params$learning_rate
  w <- rep(1 / n, n)
  models <- list()
  weights <- numeric(total)
  errors <- rep(1, total)
  for (m in seq_len(total)) {
    w <- pmax(w, .Machine$double.eps)
    model <- base$clone()
    if ("random_state" %in% names(model$params)) {
      model$set_params(random_state = sample.int(.Machine$integer.max, 1))
    }
    rows <- sample.int(n, n, replace = TRUE, prob = w)
    model$fit(X[rows, , drop = FALSE], y[rows])
    models[[m]] <- model
    err <- abs(model$predict(X) - y)
    top <- max(err)
    if (top != 0) err <- err / top
    if (params$loss == "square") err <- err^2
    if (params$loss == "exponential") err <- 1 - exp(-err)
    e <- sum(w * err)
    if (e <= 0) {
      weights[m] <- 1
      errors[m] <- 0
      break
    }
    if (e >= 0.5) {
      if (length(models) > 1) models[[m]] <- NULL
      break
    }
    beta <- e / (1 - e)
    weights[m] <- lr * log(1 / beta)
    errors[m] <- e
    if (m < total) w <- w * beta^((1 - err) * lr)
    s <- sum(w)
    if (!is.finite(s) || s <= 0) break
    if (m < total) w <- w / s
  }
  out <- list(estimators_ = models, estimator_weights_ = weights,
              estimator_errors_ = errors)
  imp <- lapply(models, `[[`, "feature_importances_")
  if (all(!vapply(imp, is.null, NA))) {
    used <- weights[seq_along(models)]
    total_imp <- Reduce(`+`, Map(`*`, used, imp))
    out$feature_importances_ <- stats::setNames(total_imp / sum(weights),
                                                colnames(X))
  }
  out
}

# Weighted median of the first `limit` copies' predictions
hgb_ada_median <- function(self, X, limit) {
  P <- matrix(vapply(self$estimators_[seq_len(limit)], function(m) {
    m$predict(X)
  }, numeric(nrow(X))), nrow(X))
  w <- self$estimator_weights_[seq_len(limit)]
  O <- matrix(t(apply(P, 1, order)), nrow(X))
  cdf <- matrix(t(apply(matrix(w[O], nrow(X)), 1, cumsum)), nrow(X))
  pick <- max.col(+(cdf >= 0.5 * cdf[, limit]), ties.method = "first")
  P[cbind(seq_len(nrow(X)), O[cbind(seq_len(nrow(X)), pick)])]
}
