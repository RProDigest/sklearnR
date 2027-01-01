#' Baselines that ignore the features
#'
#' `DummyClassifier` and `DummyRegressor` learn only from the target, following
#' `sklearn.dummy`. Score one next to your models: a model that does not beat
#' it has learnt nothing useful from the features.
#'
#' @section Construction:
#' `DummyClassifier$new(strategy = "prior", random_state = NULL,
#' constant = NULL)`
#'
#' `DummyRegressor$new(strategy = "mean", constant = NULL, quantile = NULL)`
#'
#' * `strategy` for the classifier: `"prior"` and `"most_frequent"` predict the
#'   commonest class, with the class shares or 0 and 1 as probabilities;
#'   `"stratified"` draws classes at random by their shares; `"uniform"` draws
#'   them with equal chances; `"constant"` always predicts `constant`.
#' * `strategy` for the regressor: the `"mean"`, the `"median"` or a
#'   `"quantile"` of the training target, or a `"constant"`.
#' * `constant`: the class or value for `strategy = "constant"`. A class must
#'   occur in the training target.
#' * `quantile`: a number from 0 to 1 for `strategy = "quantile"`.
#' * `random_state`: optional seed for the random strategies. R's random
#'   numbers differ from Python's, so those agree only on average.
#'
#' One target and at least two classes are needed, unlike in scikit-learn.
#'
#' @section Methods:
#' `$fit(X, y, sample_weight = NULL)`, `$predict(X)`, `$score(X, y)`,
#' `$set_params(...)`, `$clone()` and, for the classifier,
#' `$predict_proba(X)`. Only the number of rows of `X` matters, so missing
#' values and text are allowed. `DummyRegressor` takes weights with
#' `strategy = "mean"` or `"constant"`.
#'
#' @section Fitted attributes:
#' `class_prior_`, `n_classes_` and `classes_` (classifier), `constant_`
#' (regressor), `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name dummy
#' @examples
#' baseline <- DummyClassifier$new()$fit(iris[1:4], iris$Species)
#' baseline$score(iris[1:4], iris$Species)
#' DummyRegressor$new("median")$fit(mtcars[-1], mtcars$mpg)$constant_
NULL

check_strategy <- function(strategy, allowed) {
  if (!is.character(strategy) || length(strategy) != 1 ||
      !strategy %in% allowed) {
    stop("strategy must be one of: ", paste(allowed, collapse = ", "),
         call. = FALSE)
  }
}

#' @rdname dummy
#' @format NULL
#' @usage NULL
#' @export
DummyClassifier <- list(new = function(strategy = "prior", random_state = NULL,
                                       constant = NULL) {
  # one row per prediction with a single 1, drawn with probabilities `p`
  draw <- function(self, n, p) {
    k <- length(p)
    with_seed(self$params$random_state,
              sample.int(k, n, replace = TRUE, prob = p))
  }
  one_hot <- function(code, k) diag(k)[code, , drop = FALSE]
  new_estimator(
    "DummyClassifier", "classifier",
    list(strategy = strategy, random_state = random_state, constant = constant),
    fit = function(X, y, params, sample_weight) {
      check_strategy(params$strategy, c("prior", "most_frequent", "stratified",
                                        "uniform", "constant"))
      hit <- NULL
      if (params$strategy == "constant") {
        if (length(params$constant) != 1) {
          stop("strategy = \"constant\" needs one constant", call. = FALSE)
        }
        hit <- match(as.character(params$constant), levels(y))
        if (is.na(hit)) {
          stop("constant must be one of the training classes: ",
               paste(levels(y), collapse = ", "), call. = FALSE)
        }
      }
      w <- sample_weight %||% rep(1, length(y))
      share <- as.vector(rowsum(w, y, reorder = TRUE)) / sum(w)
      names(share) <- levels(y)
      list(class_prior_ = share, n_classes_ = nlevels(y),
           strategy_ = params$strategy, constant_index_ = hit)
    },
    predict_proba = function(self, X) {
      n <- nrow(X)
      p <- self$class_prior_
      k <- length(p)
      switch(self$strategy_,
        prior = matrix(p, n, k, byrow = TRUE),
        most_frequent = one_hot(rep(which.max(p), n), k),
        stratified = one_hot(draw(self, n, p), k),
        uniform = matrix(1 / k, n, k),
        constant = one_hot(rep(self$constant_index_, n), k))
    },
    predict = function(self, X) {
      n <- nrow(X)
      p <- self$class_prior_
      switch(self$strategy_,
        prior = , most_frequent = rep(which.max(p), n),
        stratified = draw(self, n, p),
        uniform = draw(self, n, rep(1, length(p))),
        constant = rep(self$constant_index_, n))
    },
    input = raw_features, weighted = TRUE
  )
})

#' @rdname dummy
#' @format NULL
#' @usage NULL
#' @export
DummyRegressor <- list(new = function(strategy = "mean", constant = NULL,
                                      quantile = NULL) {
  new_estimator(
    "DummyRegressor", "regressor",
    list(strategy = strategy, constant = constant, quantile = quantile),
    fit = function(X, y, params, sample_weight) {
      check_strategy(params$strategy, c("mean", "median", "quantile",
                                        "constant"))
      if (!is.null(sample_weight) &&
          params$strategy %in% c("median", "quantile")) {
        stop("sample_weight needs strategy \"mean\" or \"constant\"",
             call. = FALSE)
      }
      one_number <- function(v) {
        is.numeric(v) && length(v) == 1 && is.finite(v)
      }
      value <- switch(params$strategy,
        mean = if (is.null(sample_weight)) mean(y) else
          sum(sample_weight * y) / sum(sample_weight),
        median = stats::median(y),
        quantile = {
          q <- params$quantile
          if (!one_number(q) || q < 0 || q > 1) {
            stop("strategy = \"quantile\" needs a quantile from 0 to 1",
                 call. = FALSE)
          }
          stats::quantile(y, q, names = FALSE)
        },
        constant = {
          if (!one_number(params$constant)) {
            stop("strategy = \"constant\" needs one constant", call. = FALSE)
          }
          params$constant
        })
      list(constant_ = as.numeric(value))
    },
    predict = function(self, X) rep(self$constant_, nrow(X)),
    input = raw_features, weighted = TRUE
  )
})
