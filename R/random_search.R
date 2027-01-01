#' Tune parameters on random candidates
#'
#' Draws `n_iter` candidates from a parameter space, scores them on the same
#' folds and refits the best one on all the data, following
#' `sklearn.model_selection.RandomizedSearchCV`. With several parameters it
#' covers a space with far fewer fits than [GridSearchCV].
#'
#' @section Construction:
#' `RandomizedSearchCV$new(estimator, param_distributions, n_iter = 10,
#' scoring = NULL, refit = TRUE, cv = 5, random_state = NULL, error_score = NA,
#' return_train_score = FALSE, n_jobs = NULL)`
#'
#' * `param_distributions`: a named list with, for each parameter, the candidate
#'   values or a distribution: [loguniform()], [uniform()] or [randint()]. If
#'   every parameter has a list of values, no candidate is drawn twice. An
#'   unnamed list of such lists is allowed: one of them is picked for each
#'   candidate.
#' * `n_iter`: number of candidates.
#' * `random_state`: optional whole number that fixes the candidates. The same
#'   number draws the same candidates as scikit-learn.
#' * the rest: as in [GridSearchCV].
#'
#' @section Methods and fitted attributes:
#' As in [GridSearchCV].
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' search <- RandomizedSearchCV$new(
#'   DecisionTreeClassifier$new(random_state = 0),
#'   list(max_depth = randint(1, 8), min_samples_leaf = c(1, 5, 10)),
#'   n_iter = 8, random_state = 0
#' )
#' search$fit(iris[, 1:4], iris$Species)
#' search$best_params_
RandomizedSearchCV <- list(new = function(estimator, param_distributions,
                                          n_iter = 10, scoring = NULL,
                                          refit = TRUE, cv = 5,
                                          random_state = NULL, error_score = NA,
                                          return_train_score = FALSE,
                                          n_jobs = NULL) {
  check_count(n_iter, "n_iter")
  if (!is.null(random_state)) numpy_state(random_state)
  check_distributions(param_distributions)
  obj <- new_search("RandomizedSearchCV", estimator, scoring, refit, cv,
                    error_score, return_train_score, n_jobs,
                    run = function(evaluate, ...) {
                      evaluate(sample_candidates(param_distributions, n_iter,
                                                 random_state))
                    })
  obj$param_distributions <- param_distributions
  obj$n_iter <- n_iter
  obj$clone <- function() {
    RandomizedSearchCV$new(obj$estimator, param_distributions, n_iter, scoring,
                           refit, cv, random_state, error_score,
                           return_train_score, n_jobs)
  }
  obj
})

#' Distributions for a random search
#'
#' Ranges to draw candidates from in [RandomizedSearchCV], as in `scipy.stats`.
#'
#' `loguniform(a, b)` draws from `a` to `b`, evenly on a log scale;
#' `uniform(loc, scale)` from `loc` to `loc + scale`; and `randint(low, high)`
#' a whole number from `low` to `high - 1`.
#'
#' @param a,b Ends of the range, above zero.
#' @param loc,scale Start and width of the range.
#' @param low,high Whole numbers; `high` itself is not drawn.
#' @return A distribution.
#' @export
#' @examples
#' loguniform(0.001, 1000)
#' randint(1, 11)
loguniform <- function(a, b) {
  if (!is_finite_number(a) || !is_finite_number(b) || a <= 0 || b <= a) {
    stop("a and b must be numbers above zero, with a below b", call. = FALSE)
  }
  new_distribution(paste0("loguniform(", a, ", ", b, ")"), function(stream) {
    exp(log(a) + stream$double() * (log(b) - log(a)))
  })
}

#' @rdname loguniform
#' @export
uniform <- function(loc = 0, scale = 1) {
  if (!is_finite_number(loc) || !is_finite_number(scale) || scale <= 0) {
    stop("loc must be a number and scale a number above zero", call. = FALSE)
  }
  new_distribution(paste0("uniform(", loc, ", ", scale, ")"), function(stream) {
    stream$double() * scale + loc
  })
}

#' @rdname loguniform
#' @export
randint <- function(low, high) {
  if (!is_finite_number(low) || !is_finite_number(high) || low != floor(low) ||
      high != floor(high) || high <= low) {
    stop("low and high must be whole numbers, with low below high",
         call. = FALSE)
  }
  new_distribution(paste0("randint(", low, ", ", high, ")"), function(stream) {
    low + stream$below(high - low)
  })
}

new_distribution <- function(label, rvs) {
  structure(list(label = label, rvs = rvs), class = "sklearnR_distribution")
}

#' @export
print.sklearnR_distribution <- function(x, ...) {
  cat(x$label, "\n", sep = "")
  invisible(x)
}

is_finite_number <- function(x) {
  is.numeric(x) && length(x) == 1 && is.finite(x)
}

check_count <- function(x, name, least = 1) {
  if (!is_finite_number(x) || x != floor(x) || x < least) {
    stop(name, " must be a whole number of at least ", least, call. = FALSE)
  }
}

is_distribution <- function(x) inherits(x, "sklearnR_distribution")

check_distributions <- function(x) {
  spaces <- if (is.null(names(x))) x else list(x)
  ok <- is.list(x) && length(spaces) > 0 && all(vapply(spaces, function(s) {
    is.list(s) && length(s) > 0 && !is.null(names(s)) &&
      all(nzchar(names(s))) && !anyDuplicated(names(s)) &&
      all(vapply(s, function(v) {
        is_distribution(v) || ((is.atomic(v) || is.list(v)) && length(v) > 0)
      }, NA))
  }, NA))
  if (!ok) {
    stop("param_distributions must be a named list of values or ",
         "distributions, or a list of such lists", call. = FALSE)
  }
}

# sklearn.model_selection.ParameterSampler
sample_candidates <- function(distributions, n_iter, seed) {
  spaces <- if (is.null(names(distributions))) distributions else
    list(distributions)
  stream <- numpy_stream(seed)
  if (!any(vapply(unlist(lapply(spaces, lapply, is_distribution)), isTRUE, NA))) {
    grid <- expand_grid(distributions)
    if (length(grid) < n_iter) {
      warning("The space has ", length(grid), " candidates, fewer than ",
              "n_iter = ", n_iter, ". All of them are tried", call. = FALSE)
      n_iter <- length(grid)
    }
    return(grid[numpy_sample(stream, length(grid), n_iter)])
  }
  lapply(seq_len(n_iter), function(i) {
    space <- spaces[[stream$below(length(spaces)) + 1]]
    space <- space[sort(names(space), method = "radix")]
    out <- list()
    for (p in names(space)) {
      v <- space[[p]]
      value <- if (is_distribution(v)) v$rvs(stream) else
        as.list(v)[[stream$below(length(v)) + 1]]
      out[p] <- list(value)
    }
    out
  })
}
