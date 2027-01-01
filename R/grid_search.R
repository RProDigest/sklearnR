#' Tune parameters by cross-validated grid search
#'
#' Scores every combination in a parameter grid on the same folds, then refits
#' the best one on all the data, following
#' `sklearn.model_selection.GridSearchCV`.
#'
#' @section Construction:
#' `GridSearchCV$new(estimator, param_grid, scoring = NULL, refit = TRUE, cv = 5,
#' error_score = NA, return_train_score = FALSE, n_jobs = NULL)`
#'
#' * `estimator`: a classifier, regressor or [Pipeline]. It is not modified.
#' * `param_grid`: a named list of candidate values, for example
#'   `list(C = c(0.1, 1, 10))`. For a pipeline, join the step and the parameter
#'   with two underscores: `list(pca__n_components = 1:3)`. Use a list for
#'   candidates that are not single values, such as `list(NULL, 0.95)`. A step
#'   name on its own swaps whole steps. An unnamed list of grids searches each in
#'   turn.
#' * `scoring`: as in [cross_val_score()].
#' * `refit`: whether to refit the best candidate. Prediction needs it.
#' * `cv`: number of folds, or a splitter such as [KFold].
#' * `error_score`: score given, with a warning, to a fold where fitting fails.
#'   Use `"raise"` to stop instead.
#' * `return_train_score`: whether to record scores on the training folds too.
#' * `n_jobs`: number of processes for the candidate and fold fits; `NULL` or
#'   1 fits in this process and `-1` uses every core. Processes are forked
#'   with [parallel::mclapply()], so on Windows the fits stay in one process.
#'   Seeded estimators give the same results whatever `n_jobs` is.
#'
#' @section Methods:
#' `$fit(X, y, groups = NULL)` (`groups` is for a [GroupKFold] `cv`), then
#' `$predict(X)`, `$score(X, y)` and, when the model has them,
#' `$predict_proba(X)`, `$predict_log_proba(X)`, `$decision_function(X)`,
#' `$score_samples(X)`, `$transform(X)` and `$inverse_transform(X)` with the
#' refitted model, and
#' `$clone()`. A grid search can itself be passed to [cross_val_score()] for
#' nested cross-validation.
#'
#' @section Fitted attributes:
#' * `best_params_`, `best_score_`, `best_estimator_`;
#' * `best_index_`: row of the winner in `cv_results_`, counted from 1. The first
#'   candidate wins ties;
#' * `cv_results_`: a data frame with one row per candidate and scikit-learn's
#'   column names. Folds are numbered from `split0`, and `std_test_score` is the
#'   population standard deviation. Timings are not recorded;
#' * `n_splits_` and, for classifiers, `classes_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' model <- Pipeline$new(list(
#'   scale = StandardScaler$new(),
#'   classify = LogisticRegression$new()
#' ))
#' search <- GridSearchCV$new(model, list(classify__C = c(0.01, 1, 100)))
#' search$fit(iris[, 1:4], iris$Species)
#' search$best_params_
#' search$cv_results_[c("param_classify__C", "mean_test_score",
#'                      "rank_test_score")]
GridSearchCV <- list(new = function(estimator, param_grid, scoring = NULL,
                                    refit = TRUE, cv = 5, error_score = NA,
                                    return_train_score = FALSE,
                                    n_jobs = NULL) {
  candidates <- expand_grid(param_grid)
  obj <- new_search("GridSearchCV", estimator, scoring, refit, cv, error_score,
                    return_train_score, n_jobs,
                    run = function(evaluate, ...) evaluate(candidates))
  obj$param_grid <- param_grid
  obj$clone <- function() {
    GridSearchCV$new(obj$estimator, param_grid, scoring, refit, cv, error_score,
                     return_train_score, n_jobs)
  }
  obj
})

# The parts that all searches share. `run` gets `evaluate()`, which scores
# candidates on folds, and returns what it returns: the candidates, the results
# table and the row of the best one.
new_search <- function(name, estimator, scoring, refit, cv, error_score,
                       return_train_score, n_jobs, run) {
  if (!is.environment(estimator) || !is.function(estimator$predict) ||
      !is.function(estimator$set_params)) {
    stop("estimator must be a classifier, regressor or pipeline", call. = FALSE)
  }
  stopifnot(is_flag(refit), is_flag(return_train_score))
  raise <- check_error_score(error_score)
  estimator <- estimator$clone()
  score <- make_scorer(scoring)
  obj <- structure(new.env(parent = emptyenv()), class = "sklearnR_search")
  obj$name <- name
  obj$estimator <- estimator
  obj$classifier <- estimator$classifier
  configure <- function(params) do.call(estimator$clone()$set_params, params)

  obj$fit <- function(X, y, groups = NULL) {
    X <- as_rows(X)
    check_target(X, y)
    all_folds <- NULL
    get_folds <- function() {
      if (is.null(all_folds)) {
        all_folds <<- make_folds(cv, estimator$classifier, X, y, groups)
      }
      all_folds
    }
    evaluate <- function(candidates, folds = get_folds()) {
      models <- lapply(candidates, configure)   # reject bad names straight away
      force(folds)
      test <- matrix(NA_real_, length(models), length(folds))
      train <- test
      jobs <- expand.grid(k = seq_along(folds), i = seq_along(models))
      one <- function(j) {
        i <- jobs$i[j]
        k <- jobs$k[j]
        fit_one <- function() {
          model <- models[[i]]$clone()
          te <- fit_and_score(model, X, y, folds[[k]], score)
          tr <- NA_real_
          if (return_train_score) {
            rows <- folds[[k]]$train
            tr <- score(model, X[rows, , drop = FALSE], y[rows])
          }
          list(test = te, train = tr, error = NULL)
        }
        if (raise) return(fit_one())
        tryCatch(fit_one(), error = function(e) {
          list(test = as.numeric(error_score), train = as.numeric(error_score),
               error = conditionMessage(e))
        })
      }
      results <- run_jobs(seq_len(nrow(jobs)), one, n_jobs)
      failures <- character()
      for (j in seq_len(nrow(jobs))) {
        r <- results[[j]]
        test[jobs$i[j], jobs$k[j]] <- r$test
        train[jobs$i[j], jobs$k[j]] <- r$train
        if (!is.null(r$error)) failures <- c(failures, r$error)
      }
      if (length(failures) == length(test)) {
        stop("Every fit failed. The first error was: ", failures[1],
             call. = FALSE)
      }
      if (length(failures)) {
        warning(length(failures), " of ", length(test), " fits failed and were ",
                "scored ", error_score, ". The first error was: ", failures[1],
                call. = FALSE)
      }
      results <- search_results(candidates, test, if (return_train_score) train)
      list(candidates = candidates, results = results,
           best = which.min(results$rank_test_score))
    }
    found <- run(evaluate, X = X, y = y, get_folds = get_folds, obj = obj)
    best <- found$best
    fitted <- if (refit) configure(found$candidates[[best]])$fit(X, y)
    obj$cv_results_ <- found$results
    obj$best_index_ <- best
    obj$best_params_ <- found$candidates[[best]]
    obj$best_score_ <- found$results$mean_test_score[best]
    obj$n_splits_ <- length(get_folds())
    obj$best_estimator_ <- fitted
    obj$classes_ <- fitted$classes_
    set_methods()
    invisible(obj)
  }
  best <- function() {
    if (is.null(obj$cv_results_)) stop("Call fit first", call. = FALSE)
    if (!refit) stop("Prediction needs refit = TRUE", call. = FALSE)
    obj$best_estimator_
  }
  obj$predict <- function(X) best()$predict(X)
  obj$score <- function(X, y) score(best(), as_rows(X), y)
  set_methods <- function() {
    offer_methods(obj, obj$best_estimator_ %||% estimator, function(method) {
      force(method)
      function(X) best()[[method]](X)
    }, c("predict_proba", "predict_log_proba", "decision_function",
         "score_samples", "transform", "inverse_transform"))
  }
  set_methods()
  obj
}

# Every combination, in scikit-learn's order: parameters sorted by name, with the
# last one varying fastest. The order decides ties.
expand_grid <- function(param_grid) {
  fail <- function() {
    stop("param_grid must be a named list of candidate values, or a list of ",
         "such lists", call. = FALSE)
  }
  if (!is.list(param_grid) || !length(param_grid)) fail()
  if (is.null(names(param_grid))) {
    return(do.call(c, lapply(param_grid, function(grid) {
      if (is.null(names(grid))) fail()
      expand_grid(grid)
    })))
  }
  keys <- sort(names(named_params(param_grid)), method = "radix")
  values <- lapply(param_grid[keys], function(v) {
    if (!length(v) || !(is.atomic(v) || is.list(v))) fail()
    as.list(v)
  })
  picks <- rev(expand.grid(rev(lapply(values, seq_along))))
  lapply(seq_len(nrow(picks)), function(i) {
    stats::setNames(lapply(seq_along(keys), function(k) {
      values[[k]][[picks[i, k]]]
    }), keys)
  })
}

search_results <- function(candidates, test, train) {
  keys <- unique(unlist(lapply(candidates, names)))
  params <- lapply(keys, function(key) {
    has <- vapply(candidates, function(p) key %in% names(p), NA)
    values <- lapply(candidates[has], `[[`, key)
    simple <- all(vapply(values, function(v) is.atomic(v) && length(v) == 1, NA))
    values <- if (simple) unlist(values) else vapply(values, param_label, "")
    values[match(seq_along(candidates), which(has))]
  })
  names(params) <- paste0("param_", keys)
  summarise <- function(scores, set) {
    colnames(scores) <- paste0("split", seq_len(ncol(scores)) - 1, "_", set,
                               "_score")
    mean <- apply(scores, 1, numpy_mean)
    sd <- sqrt(apply((scores - mean)^2, 1, numpy_mean))
    out <- data.frame(scores, mean, sd)
    names(out)[ncol(scores) + 1:2] <- paste0(c("mean_", "std_"), set, "_score")
    out
  }
  out <- summarise(test, "test")
  mean <- out$mean_test_score
  mean[is.na(mean)] <- if (all(is.na(mean))) 0 else min(mean, na.rm = TRUE) - 1
  out$rank_test_score <- as.integer(rank(-mean, ties.method = "min"))
  if (!is.null(train)) out <- cbind(out, summarise(train, "train"))
  cbind(data.frame(params, stringsAsFactors = FALSE, check.names = FALSE), out)
}

# mean() sums in extended precision; NumPy sums doubles, eight interleaved
# partial sums at a time. Candidates whose fold scores are the same numbers in a
# different order can tie in one and not in the other, which would change the
# winner.
numpy_mean <- function(x) {
  add <- function(v) Reduce(`+`, v)
  n <- length(x)
  whole <- n - n %% 8
  if (whole == 0) return(add(x) / n)
  r <- apply(matrix(x[seq_len(whole)], 8), 1, add)
  total <- ((r[1] + r[2]) + (r[3] + r[4])) + ((r[5] + r[6]) + (r[7] + r[8]))
  add(c(total, x[-seq_len(whole)])) / n
}

#' @export
print.sklearnR_search <- function(x, ...) {
  n <- if (x$name == "RandomizedSearchCV") x$n_iter else
    length(expand_grid(x$param_grid))
  cat(x$name, "over", n, "candidates\n")
  cat("  estimator: ")
  print(x$estimator)
  if (!is.null(x$best_params_)) {
    shown <- vapply(x$best_params_, param_label, "")
    cat("  best: ", paste(names(shown), shown, sep = " = ", collapse = ", "),
        " (mean score ", format(x$best_score_, digits = 4), ")\n", sep = "")
  }
  invisible(x)
}

# lapply(), or parallel::mclapply() over n_jobs forked processes
run_jobs <- function(x, fun, n_jobs) {
  cores <- if (is.null(n_jobs)) 1L else {
    if (!is.numeric(n_jobs) || length(n_jobs) != 1 || n_jobs == 0 ||
        n_jobs != floor(n_jobs)) {
      stop("n_jobs must be NULL, a positive whole number or -1", call. = FALSE)
    }
    if (n_jobs < 0) max(1L, parallel::detectCores() + 1L + n_jobs) else
      as.integer(n_jobs)
  }
  if (cores <= 1 || length(x) < 2 || .Platform$OS.type != "unix") {
    return(lapply(x, fun))
  }
  out <- parallel::mclapply(x, fun, mc.cores = min(cores, length(x)))
  bad <- vapply(out, inherits, NA, "try-error")
  if (any(bad)) stop(attr(out[[which(bad)[1]]], "condition")) # nocov
  out
}
