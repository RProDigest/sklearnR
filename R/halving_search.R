#' Tune parameters by successive halving
#'
#' Scores every combination in a parameter grid on a few rows, keeps the best
#' third, gives those more rows, and so on, then refits the winner on all the
#' data. It follows `sklearn.model_selection.HalvingGridSearchCV` and is meant
#' for large grids and slow models: most candidates are dropped while they are
#' still cheap.
#'
#' When candidates tie for the last place in the next round, the later ones in
#' the grid go on. In scikit-learn that depends on how NumPy sorts on the
#' computer at hand, so after a tie the two can follow different candidates.
#'
#' @section Construction:
#' `HalvingGridSearchCV$new(estimator, param_grid, factor = 3,
#' resource = "n_samples", max_resources = "auto", min_resources = "exhaust",
#' aggressive_elimination = FALSE, cv = 5, scoring = NULL, refit = TRUE,
#' error_score = NA, return_train_score = TRUE, random_state = NULL,
#' n_jobs = NULL)`
#'
#' * `factor`: one candidate in `factor` goes on to the next round, with `factor`
#'   times the resources.
#' * `resource`: what grows from round to round: `"n_samples"`, or a parameter of
#'   the model with positive whole numbers, such as `"n_estimators"`.
#' * `max_resources`: the most that any candidate may use. `"auto"` is the number
#'   of rows, and is allowed only for `"n_samples"`.
#' * `min_resources`: what the first round uses: a number, `"smallest"`, or
#'   `"exhaust"`, which starts so that the last round uses as much as possible.
#' * `aggressive_elimination`: whether to repeat the first round until few enough
#'   candidates are left, when there are not enough resources for all rounds.
#' * `random_state`: optional whole number that fixes the rows used in each round.
#' * `cv`: as in [GridSearchCV], but a splitter must give the same folds every
#'   time, so set its `random_state` if it shuffles.
#' * the rest: as in [GridSearchCV].
#'
#' @section Methods:
#' As in [GridSearchCV].
#'
#' @section Fitted attributes:
#' As in [GridSearchCV], where `cv_results_` and `best_index_` are about the last
#' round, and:
#' * `all_cv_results_`: the results of every round, with the columns `iter`,
#'   counted from 0, and `n_resources`;
#' * `n_resources_`, `n_candidates_`: one value per round;
#' * `n_iterations_`, `n_required_iterations_`, `n_possible_iterations_`;
#' * `n_remaining_candidates_`, `min_resources_`, `max_resources_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' search <- HalvingGridSearchCV$new(
#'   DecisionTreeClassifier$new(random_state = 0),
#'   list(max_depth = 1:4, min_samples_leaf = c(1, 2, 5, 10)),
#'   random_state = 0
#' )
#' search$fit(iris[, 1:4], iris$Species)
#' search$n_candidates_
#' search$n_resources_
#' search$best_params_
HalvingGridSearchCV <- list(new = function(estimator, param_grid, factor = 3,
                                           resource = "n_samples",
                                           max_resources = "auto",
                                           min_resources = "exhaust",
                                           aggressive_elimination = FALSE,
                                           cv = 5, scoring = NULL, refit = TRUE,
                                           error_score = NA,
                                           return_train_score = TRUE,
                                           random_state = NULL, n_jobs = NULL) {
  candidates <- expand_grid(param_grid)
  if (!is_finite_number(factor) || factor <= 1) {
    stop("factor must be a number above 1", call. = FALSE)
  }
  if (!is.character(resource) || length(resource) != 1) {
    stop("resource must be \"n_samples\" or the name of a parameter",
         call. = FALSE)
  }
  if (!identical(max_resources, "auto")) check_count(max_resources,
                                                     "max_resources")
  if (!identical(min_resources, "exhaust") &&
      !identical(min_resources, "smallest")) {
    check_count(min_resources, "min_resources")
  }
  stopifnot(is_flag(aggressive_elimination))
  if (!is.null(random_state)) numpy_state(random_state)
  by_rows <- resource == "n_samples"
  if (!by_rows) {
    if (identical(max_resources, "auto")) {
      stop("resource can only be \"n_samples\" when max_resources = \"auto\"",
           call. = FALSE)
    }
    if (any(vapply(candidates, function(p) resource %in% names(p), NA))) {
      stop("resource cannot be one of the searched parameters", call. = FALSE)
    }
  }

  run <- function(evaluate, X, y, get_folds, obj) {
    folds <- get_folds()
    least <- min_resources
    if (is.character(least)) {
      least <- if (!by_rows) 1 else {
        length(folds) * 2 *
          (if (isTRUE(obj$estimator$classifier)) length(unique(y)) else 1)
      }
    }
    most <- if (is.character(max_resources)) nrow(X) else max_resources
    if (least > most) {
      stop("min_resources is ", least, ", which is more than max_resources, ",
           most, call. = FALSE)
    }
    needed <- 1 + floor_log(length(candidates), factor)
    if (identical(min_resources, "exhaust")) {
      least <- max(least, most %/% factor^(needed - 1))
    }
    possible <- 1 + floor_log(most %/% least, factor)
    rounds <- if (aggressive_elimination) needed else min(needed, possible)

    used <- tried <- numeric(rounds)
    tables <- list()
    now <- candidates
    for (i in seq_len(rounds)) {
      power <- if (aggressive_elimination) max(0, i - 1 - needed + possible) else
        i - 1
      used[i] <- min(floor(factor^power * least), most)
      tried[i] <- length(now)
      if (by_rows) {
        round <- evaluate(now, subsample_folds(folds, used[i] / nrow(X),
                                               random_state))
      } else {
        now <- lapply(now, function(p) {
          p[[resource]] <- used[i]
          p
        })
        round <- evaluate(now)
      }
      tables[[i]] <- cbind(iter = i - 1, n_resources = used[i], round$results)
      left <- ceiling(length(now) / factor)
      if (i < rounds) {
        mean <- round$results$mean_test_score
        o <- order(!is.na(mean), mean)          # failed ones first, best last
        now <- now[utils::tail(o, left)]
      }
    }
    obj$all_cv_results_ <- do.call(rbind, lapply(tables, function(t) {
      t[names(t) != "rank_test_score"]
    }))
    obj$n_resources_ <- used
    obj$n_candidates_ <- tried
    obj$n_iterations_ <- rounds
    obj$n_required_iterations_ <- needed
    obj$n_possible_iterations_ <- possible
    obj$n_remaining_candidates_ <- left
    obj$min_resources_ <- least
    obj$max_resources_ <- most
    list(candidates = now, results = tables[[rounds]], best = round$best)
  }

  obj <- new_search("HalvingGridSearchCV", estimator, scoring, refit, cv,
                    error_score, return_train_score, n_jobs, run)
  obj$param_grid <- param_grid
  obj$clone <- function() {
    HalvingGridSearchCV$new(obj$estimator, param_grid, factor, resource,
                            max_resources, min_resources,
                            aggressive_elimination, cv, scoring, refit,
                            error_score, return_train_score, random_state,
                            n_jobs)
  }
  obj
})

# Python's floor(math.log(x, base)), which divides the two logs
floor_log <- function(x, base) floor(log(x) / log(base))

# The same share of the rows of every fold
subsample_folds <- function(folds, share, seed) {
  take <- function(rows) {
    n <- floor(share * length(rows))
    if (n == 0) {
      stop("Too few rows in the first round. Give a larger min_resources",
           call. = FALSE)
    }
    rows[numpy_stream(seed)$shuffle(seq_along(rows))[seq_len(n)]]
  }
  lapply(folds, function(f) list(train = take(f$train), test = take(f$test)))
}
