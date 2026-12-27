#' Linear models fitted by stochastic gradient descent
#'
#' `SGDClassifier`, `SGDRegressor` and `SGDOneClassSVM` follow
#' `sklearn.linear_model` of the same names. They visit the rows one at a time,
#' take a gradient step on the loss of that row and shrink the weights by the
#' penalty, epoch after epoch, until the objective stops improving.
#'
#' The loop is scikit-learn's own, step for step: the same learning-rate
#' schedules (including how `"optimal"` picks its starting point), weight
#' scaling, truncated-gradient L1 penalty, averaging, class weights, stopping
#' rule and `t_` counter. Random numbers are drawn as scikit-learn draws them:
#' with a whole-number `random_state` the rows are shuffled in the same order
#' every epoch and the early-stopping validation set holds the same rows, so
#' fits agree with scikit-learn's whether shuffled or not. With
#' `random_state = NULL` a seed is drawn from R's generator, so [set.seed()]
#' applies.
#'
#' * `SGDClassifier` fits one binary model per class against the rest (a
#'   single model for two classes). Losses `"hinge"` (a linear SVM),
#'   `"log_loss"` (logistic regression), `"modified_huber"`, `"squared_hinge"`,
#'   `"perceptron"` and the regression losses below. `$predict_proba()` is
#'   available for `"log_loss"` and `"modified_huber"`.
#' * `SGDRegressor` has losses `"squared_error"`, `"huber"`,
#'   `"epsilon_insensitive"` and `"squared_epsilon_insensitive"`.
#' * `SGDOneClassSVM` is a linear one-class SVM: `$predict()` gives 1 for
#'   inliers and -1 for outliers.
#'
#' The passive-aggressive algorithms are `learning_rate = "pa1"` or `"pa2"`
#' with `loss = "hinge"` (classifier) or `"epsilon_insensitive"` (regressor);
#' `eta0` is then the aggressiveness `C`. scikit-learn 1.10 offers them this way
#' in place of the removed `PassiveAggressiveClassifier` and
#' `PassiveAggressiveRegressor`, which corresponded to
#' `penalty = NULL, learning_rate = "pa1", eta0 = 1`.
#'
#' Two scikit-learn behaviours are kept on purpose so that results agree. The
#' early-stopping score is computed from the weights before their running
#' scale is applied, and for `loss = "log_loss"` it compares predictions of -1
#' and 1 with targets of 0 and 1. With `average` and `$partial_fit()`, the
#' intercept that a later call starts from is the one scikit-learn keeps.
#'
#' Not supported: sample weights, `coef_init` and `intercept_init` (use
#' `warm_start = TRUE`), sparse input, `n_jobs` and `verbose`.
#'
#' @section Construction:
#' `SGDClassifier$new(loss = "hinge", penalty = "l2", alpha = 1e-4,
#' l1_ratio = 0.15, fit_intercept = TRUE, max_iter = 1000, tol = 1e-3,
#' shuffle = TRUE, epsilon = 0.1, random_state = NULL,
#' learning_rate = "optimal", eta0 = 0.01, power_t = 0.5,
#' early_stopping = FALSE, validation_fraction = 0.1, n_iter_no_change = 5,
#' class_weight = NULL, warm_start = FALSE, average = FALSE)`
#'
#' `SGDRegressor$new(loss = "squared_error", penalty = "l2", alpha = 1e-4,
#' l1_ratio = 0.15, fit_intercept = TRUE, max_iter = 1000, tol = 1e-3,
#' shuffle = TRUE, epsilon = 0.1, random_state = NULL,
#' learning_rate = "invscaling", eta0 = 0.01, power_t = 0.25,
#' early_stopping = FALSE, validation_fraction = 0.1, n_iter_no_change = 5,
#' warm_start = FALSE, average = FALSE)`
#'
#' `SGDOneClassSVM$new(nu = 0.5, fit_intercept = TRUE, max_iter = 1000,
#' tol = 1e-3, shuffle = TRUE, random_state = NULL, learning_rate = "optimal",
#' eta0 = 0.01, power_t = 0.5, warm_start = FALSE, average = FALSE)`
#'
#' * `penalty`: `"l2"`, `"l1"`, `"elasticnet"` or `NULL`.
#' * `learning_rate`: `"optimal"` (\eqn{1 / (\alpha (t_0 + t))}),
#'   `"constant"` (`eta0`), `"invscaling"` (`eta0 / t^power_t`), `"adaptive"`
#'   (`eta0`, divided by 5 whenever the objective stalls), or `"pa1"` and
#'   `"pa2"` as above.
#' * `tol = NULL` runs all `max_iter` epochs.
#' * `average`: `TRUE` averages the weights over all updates, a whole number
#'   starts averaging after that many updates.
#' * `class_weight`: `NULL`, `"balanced"` or a named vector of weights by
#'   class.
#' * `random_state`: `NULL` or a whole number from 0 to 2^32 - 1, used as
#'   NumPy's seed.
#'
#' @section Methods:
#' `$fit(X, y)`, `$partial_fit(X, y, classes = NULL)` (one epoch over the rows
#' given, continuing from the current model; `classes` is needed on the first
#' call), `$predict(X)`, `$decision_function(X)`, `$score(X, y)`,
#' `$set_params(...)` and `$clone()`. `SGDClassifier` also has
#' `$predict_proba(X)` and `$predict_log_proba(X)` for the two losses above.
#' `SGDRegressor` has `$partial_fit(X, y)`. `SGDOneClassSVM` has `$fit(X)`,
#' `$partial_fit(X)`, `$predict(X)`, `$fit_predict(X)`,
#' `$decision_function(X)` and `$score_samples(X)`.
#'
#' @section Fitted attributes:
#' `coef_` (one row per binary model for the classifier), `intercept_` (or
#' `offset_` for the one-class SVM), `n_iter_` (epochs of the last fit, the
#' most over the binary models), `t_` (updates made plus one, counted over all
#' rows), `n_features_in_`, `feature_names_in_` and, for the classifier,
#' `classes_`.
#'
#' @format NULL
#' @usage NULL
#' @name sgd
#' @examples
#' X <- scale(iris[1:4])
#' m <- SGDClassifier$new(loss = "log_loss", random_state = 0)$fit(X, iris$Species)
#' m$score(X, iris$Species)
#' head(m$predict_proba(X), 3)
#'
#' r <- SGDRegressor$new(random_state = 0)$fit(scale(mtcars[-1]), mtcars$mpg)
#' r$score(scale(mtcars[-1]), mtcars$mpg)
NULL

sgd_classifier_losses <- c("hinge", "log_loss", "modified_huber",
                           "squared_hinge", "perceptron", "squared_error",
                           "huber", "epsilon_insensitive",
                           "squared_epsilon_insensitive")
sgd_regressor_losses <- c("squared_error", "huber", "epsilon_insensitive",
                          "squared_epsilon_insensitive")

sgd_choice <- function(x, what, choices) {
  if (!is.character(x) || length(x) != 1 || !x %in% choices) {
    stop(what, " must be one of: ", paste0('"', choices, '"', collapse = ", "),
         call. = FALSE)
  }
  x
}

sgd_number <- function(x, what, low = 0, open = FALSE, high = Inf) {
  ok <- is.numeric(x) && length(x) == 1 && !is.na(x) && x <= high &&
    (if (open) x > low else x >= low)
  if (!ok) stop(what, " is out of range", call. = FALSE)
  x
}

# Check the settings and return them in the form sgd_plain() takes
sgd_settings <- function(params, kind, partial = FALSE) {
  losses <- switch(kind, classifier = sgd_classifier_losses,
                   regressor = sgd_regressor_losses, one_class = "hinge")
  loss <- if (kind == "one_class") "hinge" else
    sgd_choice(params$loss, "loss", losses)
  penalty <- if (kind == "one_class") "l2" else if (is.null(params$penalty)) {
    "none"
  } else sgd_choice(params$penalty, "penalty", c("l2", "l1", "elasticnet"))
  alpha <- if (kind == "one_class") {
    sgd_number(params$nu, "nu", 0, open = TRUE, high = 1)
  } else sgd_number(params$alpha, "alpha")
  l1_ratio <- if (kind == "one_class") 0 else params$l1_ratio
  if (penalty == "elasticnet" && is.null(l1_ratio)) {
    stop("l1_ratio must be set when penalty is 'elasticnet'", call. = FALSE)
  }
  if (is.null(l1_ratio)) l1_ratio <- 0
  sgd_number(l1_ratio, "l1_ratio", 0, high = 1)
  rates <- names(sgd_learning_rates)
  if (kind == "one_class") rates <- setdiff(rates, c("pa1", "pa2"))
  rate <- sgd_choice(params$learning_rate, "learning_rate", rates)
  if (rate == "optimal" && alpha == 0) {
    stop("alpha must be > 0 since learning_rate is 'optimal'", call. = FALSE)
  }
  if (rate %in% c("pa1", "pa2")) {
    needed <- if (kind == "classifier") "hinge" else "epsilon_insensitive"
    if (loss != needed) {
      stop("Learning rate '", rate, "' only works with loss '", needed, "'",
           call. = FALSE)
    }
  }
  stopifnot(is_flag(params$fit_intercept), is_flag(params$shuffle),
            is_flag(params$warm_start))
  if (!is_count(params$max_iter)) {
    stop("max_iter must be a whole number of at least 1", call. = FALSE)
  }
  tol <- if (is.null(params$tol)) -Inf else sgd_number(params$tol, "tol")
  sgd_number(params$eta0, "eta0", 0, open = TRUE)
  sgd_number(params$power_t, "power_t")
  average <- params$average
  if (is.logical(average) && is_flag(average)) average <- as.numeric(average)
  if (!is.numeric(average) || length(average) != 1 || is.na(average) ||
      average < 0 || average != floor(average) ||
      (!is.logical(params$average) && average == 0)) {
    stop("average must be TRUE, FALSE or a whole number of at least 1",
         call. = FALSE)
  }
  early <- if (kind == "one_class") FALSE else params$early_stopping
  if (kind != "one_class") {
    stopifnot(is_flag(early))
    sgd_number(params$validation_fraction, "validation_fraction", 0,
               open = TRUE, high = 1)
    if (params$validation_fraction == 1) {
      stop("validation_fraction must be below 1", call. = FALSE)
    }
    if (!is_count(params$n_iter_no_change)) {
      stop("n_iter_no_change must be a whole number of at least 1",
           call. = FALSE)
    }
    sgd_number(params$epsilon, "epsilon")
  }
  if (partial && early) {
    stop("early_stopping should be FALSE with partial_fit", call. = FALSE)
  }
  list(loss = loss, penalty = penalty, alpha = alpha, l1_ratio = l1_ratio,
       learning_rate = rate, tol = tol, average = average,
       early_stopping = early,
       epsilon = if (kind == "one_class") 0.1 else params$epsilon,
       n_iter_no_change = if (kind == "one_class") 5 else
         params$n_iter_no_change)
}

sgd_warn_max_iter <- function(params, n_iter) {
  if (!is.null(params$tol) && n_iter == params$max_iter) {
    warning("Maximum number of iteration reached before convergence. ",
            "Consider increasing max_iter to improve the fit.", call. = FALSE)
  }
}

# Weights by class as compute_class_weight() gives them
sgd_class_weights <- function(class_weight, classes, code) {
  k <- length(classes)
  if (is.null(class_weight)) return(rep(1, k))
  if (identical(class_weight, "balanced")) {
    counts <- tabulate(code, k)
    if (any(counts == 0)) {
      stop("class_weight = 'balanced' needs every class in y", call. = FALSE)
    }
    return(length(code) / (k * counts))
  }
  if (!is.numeric(class_weight) || is.null(names(class_weight)) ||
      any(!names(class_weight) %in% as.character(classes))) {
    stop("class_weight must be NULL, 'balanced' or a vector named by class",
         call. = FALSE)
  }
  w <- rep(1, k)
  w[match(names(class_weight), as.character(classes))] <- class_weight
  w
}

# The row order of one epoch, or NULL when not shuffling
sgd_order <- function(shuffle, n, seed) {
  if (shuffle) sgd_shuffle_permutation(n, seed) else NULL
}

# Store fitted attributes after removing the old ones
sgd_store <- function(obj, fitted) {
  rm(list = grep("_$", ls(obj), value = TRUE), envir = obj)
  list2env(fitted, envir = obj)
  invisible(obj)
}

# Validate X against a fitted model when there is one, else take it as is
sgd_input <- function(obj, check, X, first) {
  if (first) features(X) else check(X)
}

# Classifier -----------------------------------------------------------------

#' @rdname sgd
#' @format NULL
#' @usage NULL
#' @export
SGDClassifier <- list(new = function(loss = "hinge", penalty = "l2",
                                     alpha = 1e-4, l1_ratio = 0.15,
                                     fit_intercept = TRUE, max_iter = 1000,
                                     tol = 1e-3, shuffle = TRUE, epsilon = 0.1,
                                     random_state = NULL,
                                     learning_rate = "optimal", eta0 = 0.01,
                                     power_t = 0.5, early_stopping = FALSE,
                                     validation_fraction = 0.1,
                                     n_iter_no_change = 5, class_weight = NULL,
                                     warm_start = FALSE, average = FALSE) {
  new_estimator(
    "SGDClassifier", "classifier",
    list(loss = loss, penalty = penalty, alpha = alpha, l1_ratio = l1_ratio,
         fit_intercept = fit_intercept, max_iter = max_iter, tol = tol,
         shuffle = shuffle, epsilon = epsilon, random_state = random_state,
         learning_rate = learning_rate, eta0 = eta0, power_t = power_t,
         early_stopping = early_stopping,
         validation_fraction = validation_fraction,
         n_iter_no_change = n_iter_no_change, class_weight = class_weight,
         warm_start = warm_start, average = average),
    fit = function(X, y, params) stop("internal", call. = FALSE),
    decision_function = linear_decision,
    extra = sgd_classifier_methods
  )
})

sgd_classifier_methods <- function(obj, check) {
  obj$fit <- function(X, y) {
    X <- features(X)
    check_target(X, y)
    classes <- class_labels(y)
    if (length(classes) < 2) {
      stop("A classifier needs at least two classes", call. = FALSE)
    }
    s <- sgd_settings(obj$params, "classifier")
    warm <- isTRUE(obj$params$warm_start) && !is.null(obj$coef_)
    init <- if (warm) list(coef = obj$coef_, intercept = obj$intercept_)
    if (warm && !identical(dim(init$coef),
                           c(if (length(classes) > 2) length(classes) else 1L,
                             ncol(X)))) {
      stop("The warm start coefficients do not match the data", call. = FALSE)
    }
    state <- sgd_classifier_allocate(length(classes), ncol(X), s$average, init)
    state$t <- 1
    res <- sgd_classifier_epochs(X, y, classes, state, obj$params, s,
                                 obj$params$max_iter)
    sgd_warn_max_iter(obj$params, res$n_iter)
    sgd_classifier_save(obj, res, classes, X)
  }
  obj$partial_fit <- function(X, y, classes = NULL) {
    first <- is.null(obj$classes_)
    X <- sgd_input(obj, check, X, first)
    check_target(X, y)
    s <- sgd_settings(obj$params, "classifier", partial = TRUE)
    if (first) {
      if (identical(obj$params$class_weight, "balanced")) {
        stop("class_weight = 'balanced' is not supported by partial_fit; ",
             "pass weights by class instead", call. = FALSE)
      }
      if (is.null(classes)) {
        stop("classes must be given on the first call to partial_fit",
             call. = FALSE)
      }
      classes <- class_labels(classes)
      if (length(classes) < 2) {
        stop("A classifier needs at least two classes", call. = FALSE)
      }
    } else {
      if (!is.null(classes) &&
          !identical(as.character(class_labels(classes)),
                     as.character(obj$classes_))) {
        stop("classes do not match those of the first call", call. = FALSE)
      }
      classes <- obj$classes_
    }
    state <- if (first) {
      sgd_classifier_allocate(length(classes), ncol(X), s$average, NULL)
    } else obj$.sgd
    if (first) state$t <- 1
    res <- sgd_classifier_epochs(X, y, classes, state, obj$params, s, 1)
    sgd_classifier_save(obj, res, classes, X)
  }
  obj$predict_proba <- function(X) {
    loss <- obj$params$loss
    if (!loss %in% c("log_loss", "modified_huber")) {
      stop("Probability estimates are not available for loss = '", loss,
           "'", call. = FALSE)
    }
    X <- check(X)
    d <- as.matrix(linear_decision(obj, X))
    if (loss == "log_loss") {
      prob <- 1 / (1 + exp(-d))
      prob <- if (ncol(d) == 1) cbind(1 - prob, prob) else prob / rowSums(prob)
    } else {
      prob <- (pmin(pmax(d, -1), 1) + 1) / 2
      if (ncol(d) == 1) {
        prob <- cbind(1 - prob, prob)
      } else {
        total <- rowSums(prob)
        zero <- total == 0
        prob[zero, ] <- 1
        total[zero] <- ncol(prob)
        prob <- prob / total
      }
    }
    dimnames(prob) <- list(rownames(X), obj$classes_)
    prob
  }
  obj$predict_log_proba <- function(X) log(obj$predict_proba(X))
}

# Fresh parameter memory; `init` holds warm-start coefficients
sgd_classifier_allocate <- function(k, p, average, init) {
  rows <- if (k > 2) k else 1
  coef <- if (is.null(init)) matrix(0, rows, p) else unname(init$coef)
  intercept <- if (is.null(init)) numeric(rows) else unname(init$intercept)
  list(coef = coef, intercept = intercept,
       avg_coef = if (average > 0) matrix(0, rows, p),
       avg_intercept = if (average > 0) numeric(rows),
       # which array the public intercept_ is, as scikit-learn aliases them
       alias = "standard")
}

sgd_classifier_epochs <- function(X, y, classes, state, params, s, max_iter) {
  code <- match(as.character(y), as.character(classes))
  if (anyNA(code)) stop("y holds a label not in classes", call. = FALSE)
  k <- length(classes)
  n <- nrow(X)
  cw <- sgd_class_weights(params$class_weight, classes, code)
  seed <- sgd_seed(params$random_state)
  loss <- sgd_loss(s$loss, s$epsilon)
  encode01 <- s$loss == "log_loss"
  Xt <- t(X)
  dimnames(Xt) <- NULL
  averaging <- s$average > 0
  binary <- function(i, pos_weight, neg_weight, seed, valid) {
    yi <- ifelse(code == i, 1, if (encode01) 0 else -1)
    if (is.null(valid)) {
      valid <- if (s$early_stopping) {
        sgd_validation_mask(yi, params$validation_fraction, seed, TRUE)
      } else logical(n)
    }
    stream <- sgd_numpy_stream(seed)
    stream$randint(1, sgd_max_int)               # the dataset's own seed
    shuffle_seed <- stream$randint(0, sgd_max_int)
    row <- if (k > 2) i else 1
    fit <- list(w = state$coef[row, ], b = state$intercept[row])
    if (averaging) {
      fit$aw <- state$avg_coef[row, ]
      fit$ab <- state$avg_intercept[row]
    }
    score <- NULL
    if (s$early_stopping) {
      Xv <- X[valid, , drop = FALSE]
      yv <- yi[valid]
      score <- function(w, b) {
        mean(ifelse(drop(Xv %*% w) + b > 0, 1, -1) == yv)
      }
    }
    sgd_plain(fit, loss, s$penalty, s$alpha, s$l1_ratio, Xt, yi, valid, score,
              s$n_iter_no_change, max_iter, s$tol, params$fit_intercept,
              sgd_order(params$shuffle, n, shuffle_seed), pos_weight,
              neg_weight, s$learning_rate, params$eta0, params$power_t,
              FALSE, state$t, s$average)
  }
  if (k == 2) {
    fits <- list(binary(2, cw[2], cw[1], seed, NULL))
  } else {
    valid <- if (s$early_stopping) {
      sgd_validation_mask(code, params$validation_fraction, seed, TRUE)
    } else logical(n)
    seeds <- sgd_numpy_stream(seed)$randint(0, sgd_max_int, k)
    fits <- lapply(seq_len(k), function(i) {
      binary(i, cw[i], 1, seeds[i], valid)
    })
  }
  n_iter <- max(vapply(fits, `[[`, 0, "n_iter"))
  for (row in seq_along(fits)) {
    state$coef[row, ] <- fits[[row]]$w
    if (averaging) {
      state$avg_coef[row, ] <- fits[[row]]$aw
      state$avg_intercept[row] <- fits[[row]]$ab
    }
  }
  b <- vapply(fits, `[[`, 0, "b")
  state$t <- state$t + n_iter * n
  if (!averaging) {
    state$intercept <- b
  } else if (k > 2) {
    # scikit-learn writes the new intercepts into whichever array intercept_
    # currently is
    if (state$alias == "average") state$avg_intercept <- b else
      state$intercept <- b
  }
  public <- list(coef = state$coef, intercept = state$intercept)
  if (averaging) {
    if (s$average <= state$t - 1) {
      public <- list(coef = state$avg_coef, intercept = state$avg_intercept)
      state$alias <- "average"
    } else {
      if (k == 2) state$intercept <- b
      public$intercept <- state$intercept
    }
  }
  list(state = state, public = public, n_iter = n_iter)
}

sgd_classifier_save <- function(obj, res, classes, X) {
  coef <- res$public$coef
  colnames(coef) <- colnames(X)
  sgd_store(obj, list(coef_ = coef, intercept_ = res$public$intercept,
                      n_iter_ = res$n_iter, t_ = res$state$t,
                      classes_ = classes, n_features_in_ = ncol(X),
                      feature_names_in_ = colnames(X)))
  obj$.sgd <- res$state
  invisible(obj)
}

# Regressor ------------------------------------------------------------------

#' @rdname sgd
#' @format NULL
#' @usage NULL
#' @export
SGDRegressor <- list(new = function(loss = "squared_error", penalty = "l2",
                                    alpha = 1e-4, l1_ratio = 0.15,
                                    fit_intercept = TRUE, max_iter = 1000,
                                    tol = 1e-3, shuffle = TRUE, epsilon = 0.1,
                                    random_state = NULL,
                                    learning_rate = "invscaling", eta0 = 0.01,
                                    power_t = 0.25, early_stopping = FALSE,
                                    validation_fraction = 0.1,
                                    n_iter_no_change = 5, warm_start = FALSE,
                                    average = FALSE) {
  new_estimator(
    "SGDRegressor", "regressor",
    list(loss = loss, penalty = penalty, alpha = alpha, l1_ratio = l1_ratio,
         fit_intercept = fit_intercept, max_iter = max_iter, tol = tol,
         shuffle = shuffle, epsilon = epsilon, random_state = random_state,
         learning_rate = learning_rate, eta0 = eta0, power_t = power_t,
         early_stopping = early_stopping,
         validation_fraction = validation_fraction,
         n_iter_no_change = n_iter_no_change, warm_start = warm_start,
         average = average),
    fit = function(X, y, params) stop("internal", call. = FALSE),
    predict = linear_predict,
    extra = sgd_regressor_methods
  )
})

sgd_regressor_methods <- function(obj, check) {
  run <- function(X, y, max_iter, fresh, s) {
    state <- if (fresh) {
      list(coef = numeric(ncol(X)), intercept = 0,
           avg_coef = if (s$average > 0) numeric(ncol(X)),
           avg_intercept = if (s$average > 0) 0, t = 1)
    } else obj$.sgd
    res <- sgd_regressor_epochs(X, y, state, obj$params, s, max_iter)
    coef <- stats::setNames(res$public$coef, colnames(X))
    sgd_store(obj, list(coef_ = coef, intercept_ = res$public$intercept,
                        n_iter_ = res$n_iter, t_ = res$state$t,
                        n_features_in_ = ncol(X),
                        feature_names_in_ = colnames(X)))
    obj$.sgd <- res$state
    invisible(obj)
  }
  obj$fit <- function(X, y) {
    X <- features(X)
    check_target(X, y)
    check_numeric_target(y)
    s <- sgd_settings(obj$params, "regressor")
    warm <- isTRUE(obj$params$warm_start) && !is.null(obj$coef_)
    if (warm && length(obj$coef_) != ncol(X)) {
      stop("The warm start coefficients do not match the data", call. = FALSE)
    }
    if (warm) {
      obj$.sgd$t <- 1
      if (s$average > 0 && is.null(obj$.sgd$avg_coef)) {
        obj$.sgd$avg_coef <- numeric(ncol(X))
        obj$.sgd$avg_intercept <- 0
      }
    }
    run(X, y, obj$params$max_iter, !warm, s)
    sgd_warn_max_iter(obj$params, obj$n_iter_)
    invisible(obj)
  }
  obj$partial_fit <- function(X, y) {
    first <- is.null(obj$coef_)
    X <- sgd_input(obj, check, X, first)
    check_target(X, y)
    check_numeric_target(y)
    s <- sgd_settings(obj$params, "regressor", partial = TRUE)
    if (!first && s$average > 0 && is.null(obj$.sgd$avg_coef)) {
      obj$.sgd$avg_coef <- numeric(ncol(X))
      obj$.sgd$avg_intercept <- 0
    }
    run(X, y, 1, first, s)
  }
}

sgd_regressor_epochs <- function(X, y, state, params, s, max_iter) {
  n <- nrow(X)
  seed <- sgd_seed(params$random_state)
  valid <- if (s$early_stopping) {
    sgd_validation_mask(y, params$validation_fraction, seed, FALSE)
  } else logical(n)
  stream <- sgd_numpy_stream(seed)
  shuffle_seed <- stream$randint(0, sgd_max_int)
  averaging <- s$average > 0
  fit <- list(w = state$coef, b = state$intercept)
  if (averaging) {
    fit$aw <- state$avg_coef
    fit$ab <- state$avg_intercept
  }
  score <- NULL
  if (s$early_stopping) {
    Xv <- X[valid, , drop = FALSE]
    yv <- y[valid]
    score <- function(w, b) r2_score(yv, drop(Xv %*% w) + b)
  }
  Xt <- t(X)
  dimnames(Xt) <- NULL
  out <- sgd_plain(fit, sgd_loss(s$loss, s$epsilon), s$penalty, s$alpha,
                   s$l1_ratio, Xt, as.numeric(y), valid, score,
                   s$n_iter_no_change, max_iter, s$tol, params$fit_intercept,
                   sgd_order(params$shuffle, n, shuffle_seed), 1, 1,
                   s$learning_rate, params$eta0, params$power_t, FALSE,
                   state$t, s$average)
  sgd_linear_result(state, out, s$average, n)
}

# Update the state after one call of sgd_plain() for a single linear model
sgd_linear_result <- function(state, out, average, n) {
  state$coef <- out$w
  state$intercept <- out$b
  state$t <- state$t + out$n_iter * n
  public <- list(coef = out$w, intercept = out$b)
  if (average > 0) {
    state$avg_coef <- out$aw
    state$avg_intercept <- out$ab
    if (average <= state$t - 1) public <- list(coef = out$aw,
                                               intercept = out$ab)
  }
  list(state = state, public = public, n_iter = out$n_iter)
}

# One-class SVM ----------------------------------------------------------------

#' @rdname sgd
#' @format NULL
#' @usage NULL
#' @export
SGDOneClassSVM <- list(new = function(nu = 0.5, fit_intercept = TRUE,
                                      max_iter = 1000, tol = 1e-3,
                                      shuffle = TRUE, random_state = NULL,
                                      learning_rate = "optimal", eta0 = 0.01,
                                      power_t = 0.5, warm_start = FALSE,
                                      average = FALSE) {
  new_estimator(
    "SGDOneClassSVM", "unsupervised",
    list(nu = nu, fit_intercept = fit_intercept, max_iter = max_iter,
         tol = tol, shuffle = shuffle, random_state = random_state,
         learning_rate = learning_rate, eta0 = eta0, power_t = power_t,
         warm_start = warm_start, average = average),
    fit = function(X, y, params) stop("internal", call. = FALSE),
    extra = sgd_one_class_methods
  )
})

sgd_one_class_methods <- function(obj, check) {
  run <- function(X, max_iter, state, s) {
    n <- nrow(X)
    seed <- sgd_seed(obj$params$random_state)
    shuffle_seed <- sgd_numpy_stream(seed)$randint(0, sgd_max_int)
    fit <- list(w = state$coef, b = state$intercept)
    if (s$average > 0) {
      fit$aw <- state$avg_coef
      fit$ab <- state$avg_intercept
    }
    Xt <- t(X)
    dimnames(Xt) <- NULL
    out <- sgd_plain(fit, sgd_loss("hinge"), "l2", s$alpha, 0, Xt, rep(1, n),
                     logical(n), NULL, 5, max_iter, s$tol,
                     obj$params$fit_intercept,
                     sgd_order(obj$params$shuffle, n, shuffle_seed), 1, 1,
                     s$learning_rate, obj$params$eta0, obj$params$power_t,
                     TRUE, state$t, s$average)
    res <- sgd_linear_result(state, out, s$average, n)
    sgd_store(obj, list(coef_ = stats::setNames(res$public$coef, colnames(X)),
                        offset_ = 1 - res$public$intercept,
                        n_iter_ = res$n_iter, t_ = res$state$t,
                        n_features_in_ = ncol(X),
                        feature_names_in_ = colnames(X)))
    obj$.sgd <- res$state
    invisible(obj)
  }
  fresh <- function(p, s, coef = numeric(p), offset = 0) {
    list(coef = unname(coef), intercept = 1 - offset,
         avg_coef = if (s$average > 0) numeric(p),
         avg_intercept = if (s$average > 0) 0, t = 1)
  }
  obj$fit <- function(X, y = NULL) {
    X <- features(X)
    s <- sgd_settings(obj$params, "one_class")
    warm <- isTRUE(obj$params$warm_start) && !is.null(obj$coef_)
    if (warm && length(obj$coef_) != ncol(X)) {
      stop("The warm start coefficients do not match the data", call. = FALSE)
    }
    state <- if (warm) fresh(ncol(X), s, obj$coef_, obj$offset_) else
      fresh(ncol(X), s)
    run(X, obj$params$max_iter, state, s)
    sgd_warn_max_iter(obj$params, obj$n_iter_)
    invisible(obj)
  }
  obj$partial_fit <- function(X, y = NULL) {
    first <- is.null(obj$coef_)
    X <- sgd_input(obj, check, X, first)
    s <- sgd_settings(obj$params, "one_class", partial = TRUE)
    state <- if (first) fresh(ncol(X), s) else obj$.sgd
    if (!first && s$average > 0 && is.null(state$avg_coef)) {
      state$avg_coef <- numeric(ncol(X))
      state$avg_intercept <- 0
    }
    run(X, 1, state, s)
  }
  obj$decision_function <- function(X) {
    drop(check(X) %*% obj$coef_) - obj$offset_
  }
  obj$score_samples <- function(X) obj$decision_function(X) + obj$offset_
  obj$predict <- function(X) ifelse(obj$decision_function(X) >= 0, 1L, -1L)
  obj$fit_predict <- function(X, y = NULL) obj$fit(X)$predict(X)
}
