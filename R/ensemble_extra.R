#' Extremely randomised trees
#'
#' Ensembles of extra trees, following `sklearn.ensemble.ExtraTreesClassifier`
#' and `ExtraTreesRegressor`: each tree sees every row (no bootstrap) and
#' splits at random thresholds. They agree with scikit-learn statistically.
#'
#' @section Construction:
#' `ExtraTreesClassifier$new(n_estimators = 100, criterion = "gini",
#' max_depth = NULL, min_samples_split = 2, min_samples_leaf = 1,
#' max_features = "sqrt", bootstrap = FALSE, random_state = NULL)`
#'
#' `ExtraTreesRegressor$new(n_estimators = 100, criterion = "squared_error",
#' max_depth = NULL, min_samples_split = 2, min_samples_leaf = 1,
#' max_features = 1, bootstrap = FALSE, random_state = NULL)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
#' `$clone()` and, for the classifier, `$predict_proba(X)`.
#'
#' @section Fitted attributes:
#' `estimators_`, `feature_importances_`, `n_features_in_`,
#' `feature_names_in_` and, for the classifier, `classes_`.
#'
#' @format NULL
#' @usage NULL
#' @name extra_trees
#' @examples
#' m <- ExtraTreesClassifier$new(n_estimators = 50, random_state = 1)
#' m$fit(iris[1:4], iris$Species)$score(iris[1:4], iris$Species)
NULL

new_tree_ensemble <- function(name, kind, params, splitter) {
  regression <- kind == "regressor"
  new_estimator(
    name, kind, params,
    weighted = TRUE,
    fit = function(X, y, params, sample_weight = NULL) {
      stopifnot(is_count(params$n_estimators), is_flag(params$bootstrap))
      tp <- tree_params_check(c(params, list(min_impurity_decrease = 0)),
                              regression)
      codes <- if (regression) y else as.integer(y)
      trees <- with_seed(params$random_state, lapply(
        seq_len(params$n_estimators), function(b) {
          w <- if (params$bootstrap) {
            tabulate(sample.int(nrow(X), replace = TRUE), nrow(X))
          } else rep(1, nrow(X))
          if (!is.null(sample_weight)) w <- w * sample_weight
          keep <- w > 0
          grow_tree(X[keep, , drop = FALSE], codes[keep], w[keep], tp,
                    regression, if (regression) 0 else nlevels(y), splitter)
        }))
      imp <- Reduce(`+`, lapply(trees, `[[`, "importances")) / length(trees)
      list(estimators_ = trees,
           feature_importances_ = stats::setNames(imp / sum(imp), colnames(X)))
    },
    predict = if (regression) function(self, X) {
      rowMeans(vapply(self$estimators_, function(t) {
        t$value[tree_apply(t, X), 1]
      }, numeric(nrow(X))) |> matrix(nrow(X)))
    },
    predict_proba = if (!regression) function(self, X) {
      Reduce(`+`, lapply(self$estimators_, function(t) {
        t$value[tree_apply(t, X), , drop = FALSE]
      })) / length(self$estimators_)
    },
    extra = tree_ensemble_methods
  )
}

#' @rdname extra_trees
#' @format NULL
#' @usage NULL
#' @export
ExtraTreesClassifier <- list(new = function(n_estimators = 100,
                                            criterion = "gini",
                                            max_depth = NULL,
                                            min_samples_split = 2,
                                            min_samples_leaf = 1,
                                            max_features = "sqrt",
                                            bootstrap = FALSE,
                                            random_state = NULL) {
  new_tree_ensemble("ExtraTreesClassifier", "classifier",
                    list(n_estimators = n_estimators, criterion = criterion,
                         max_depth = max_depth,
                         min_samples_split = min_samples_split,
                         min_samples_leaf = min_samples_leaf,
                         max_features = max_features, bootstrap = bootstrap,
                         random_state = random_state), "random")
})

#' @rdname extra_trees
#' @format NULL
#' @usage NULL
#' @export
ExtraTreesRegressor <- list(new = function(n_estimators = 100,
                                           criterion = "squared_error",
                                           max_depth = NULL,
                                           min_samples_split = 2,
                                           min_samples_leaf = 1,
                                           max_features = 1,
                                           bootstrap = FALSE,
                                           random_state = NULL) {
  new_tree_ensemble("ExtraTreesRegressor", "regressor",
                    list(n_estimators = n_estimators, criterion = criterion,
                         max_depth = max_depth,
                         min_samples_split = min_samples_split,
                         min_samples_leaf = min_samples_leaf,
                         max_features = max_features, bootstrap = bootstrap,
                         random_state = random_state), "random")
})

#' Gradient boosting
#'
#' Gradient-boosted regression trees, following
#' `sklearn.ensemble.GradientBoostingRegressor` (squared error) and
#' `GradientBoostingClassifier` (log loss, one tree per class and stage for
#' more than two classes). Each stage fits a tree to the negative gradient and,
#' for classification, replaces the leaf values by a Newton step, as
#' scikit-learn does. With `subsample = 1` the only randomness is the order in
#' which features are examined, so results match scikit-learn whenever no two
#' splits tie exactly.
#'
#' @section Construction:
#' `GradientBoostingRegressor$new(learning_rate = 0.1, n_estimators = 100,
#' subsample = 1, criterion = "friedman_mse", min_samples_split = 2,
#' min_samples_leaf = 1, max_depth = 3, max_features = NULL,
#' random_state = NULL)`
#'
#' `GradientBoostingClassifier$new(...)` with the same arguments.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
#' `$clone()`; the classifier also has `$predict_proba(X)` and
#' `$decision_function(X)`.
#'
#' @section Fitted attributes:
#' `estimators_` (a list of stages, each a list of trees), `init_`,
#' `feature_importances_`, `train_score_`, `n_estimators_`,
#' `n_features_in_`, `feature_names_in_` and, for the classifier,
#' `classes_`.
#'
#' @format NULL
#' @usage NULL
#' @name gradient_boosting
#' @examples
#' gb <- GradientBoostingRegressor$new(n_estimators = 50)$fit(mtcars[-1], mtcars$mpg)
#' gb$score(mtcars[-1], mtcars$mpg)
NULL

gb_params <- function(learning_rate, n_estimators, subsample, criterion,
                      min_samples_split, min_samples_leaf, max_depth,
                      max_features, random_state) {
  list(learning_rate = learning_rate, n_estimators = n_estimators,
       subsample = subsample, criterion = criterion,
       min_samples_split = min_samples_split,
       min_samples_leaf = min_samples_leaf, max_depth = max_depth,
       max_features = max_features, random_state = random_state)
}

gb_fit <- function(X, y, params, classify) {
  check_positive(params$learning_rate, "learning_rate")
  stopifnot(is_count(params$n_estimators), params$subsample > 0,
            params$subsample <= 1)
  tp <- tree_params_check(c(params[c("criterion", "min_samples_split",
                                     "min_samples_leaf", "max_depth",
                                     "max_features")],
                            list(min_impurity_decrease = 0)), TRUE)
  n <- nrow(X)
  lr <- params$learning_rate
  if (classify) {
    k <- nlevels(y)
    Y <- stats::model.matrix(~ y - 1)
    prior <- colMeans(Y)
    if (k == 2) {
      init <- log(prior[2] / prior[1])
      Fm <- matrix(init, n, 1)
    } else {
      init <- log(prior) - mean(log(prior))
      Fm <- matrix(init, n, k, byrow = TRUE)
    }
  } else {
    init <- mean(y)
    Fm <- matrix(init, n, 1)
  }
  stages <- vector("list", params$n_estimators)
  scores <- numeric(params$n_estimators)
  imp <- numeric(ncol(X))
  with_seed(params$random_state, {
    for (m in seq_len(params$n_estimators)) {
      rows <- if (params$subsample < 1) {
        sort(sample.int(n, max(1, floor(params$subsample * n))))
      } else seq_len(n)
      trees <- list()
      if (classify && k > 2) {
        P <- softmax(Fm)
        for (j in seq_len(k)) {
          r <- Y[, j] - P[, j]
          t <- grow_tree(X[rows, , drop = FALSE], r[rows], rep(1, length(rows)),
                         tp, TRUE)
          t <- newton_leaves(t, X[rows, , drop = FALSE], r[rows],
                             P[rows, j] * (1 - P[rows, j]), (k - 1) / k)
          Fm[, j] <- Fm[, j] + lr * t$value[tree_apply(t, X), 1]
          trees[[j]] <- t
        }
        scores[m] <- -mean(log(pmax(softmax(Fm)[cbind(seq_len(n),
                                                      as.integer(y))], 1e-300)))
      } else {
        if (classify) {
          p <- stats::plogis(Fm[, 1])
          r <- Y[, 2] - p
        } else {
          r <- y - Fm[, 1]
        }
        t <- grow_tree(X[rows, , drop = FALSE], r[rows], rep(1, length(rows)),
                       tp, TRUE)
        if (classify) {
          t <- newton_leaves(t, X[rows, , drop = FALSE], r[rows],
                             p[rows] * (1 - p[rows]), 1)
        }
        Fm[, 1] <- Fm[, 1] + lr * t$value[tree_apply(t, X), 1]
        trees[[1]] <- t
        scores[m] <- if (classify) {
          eta <- Fm[, 1]
          mean(pmax(eta, 0) + log1p(exp(-abs(eta))) - Y[, 2] * eta)
        } else mean((y - Fm[, 1])^2)
      }
      for (t in trees) if (length(t$feature) > 1) imp <- imp + t$raw_importances
      stages[[m]] <- trees
    }
  })
  list(estimators_ = stages, init_ = init, train_score_ = scores,
       n_estimators_ = params$n_estimators,
       feature_importances_ = stats::setNames(
         if (sum(imp) > 0) imp / sum(imp) else imp, colnames(X)))
}

newton_leaves <- function(tree, X, r, hess, scale) {
  leaf <- tree_apply(tree, X)
  for (id in unique(leaf)) {
    i <- leaf == id
    den <- sum(hess[i])
    tree$value[id, 1] <- if (abs(den) < 1e-150) 0 else scale * sum(r[i]) / den
  }
  tree
}

gb_raw <- function(self, X) {
  k <- length(self$estimators_[[1]])
  Fm <- matrix(self$init_, nrow(X), length(self$init_), byrow = TRUE)
  lr <- self$params$learning_rate
  for (stage in self$estimators_) for (j in seq_len(k)) {
    t <- stage[[j]]
    Fm[, j] <- Fm[, j] + lr * t$value[tree_apply(t, X), 1]
  }
  Fm
}

#' @rdname gradient_boosting
#' @format NULL
#' @usage NULL
#' @export
GradientBoostingRegressor <- list(new = function(learning_rate = 0.1,
                                                 n_estimators = 100,
                                                 subsample = 1,
                                                 criterion = "friedman_mse",
                                                 min_samples_split = 2,
                                                 min_samples_leaf = 1,
                                                 max_depth = 3,
                                                 max_features = NULL,
                                                 random_state = NULL) {
  new_estimator(
    "GradientBoostingRegressor", "regressor",
    gb_params(learning_rate, n_estimators, subsample, criterion,
              min_samples_split, min_samples_leaf, max_depth, max_features,
              random_state),
    fit = function(X, y, params) gb_fit(X, y, params, FALSE),
    predict = function(self, X) gb_raw(self, X)[, 1],
    extra = function(obj, check) gb_staged_methods(obj, check, FALSE)
  )
})

#' @rdname gradient_boosting
#' @format NULL
#' @usage NULL
#' @export
GradientBoostingClassifier <- list(new = function(learning_rate = 0.1,
                                                  n_estimators = 100,
                                                  subsample = 1,
                                                  criterion = "friedman_mse",
                                                  min_samples_split = 2,
                                                  min_samples_leaf = 1,
                                                  max_depth = 3,
                                                  max_features = NULL,
                                                  random_state = NULL) {
  new_estimator(
    "GradientBoostingClassifier", "classifier",
    gb_params(learning_rate, n_estimators, subsample, criterion,
              min_samples_split, min_samples_leaf, max_depth, max_features,
              random_state),
    fit = function(X, y, params) gb_fit(X, y, params, TRUE),
    decision_function = function(self, X) {
      Fm <- gb_raw(self, X)
      if (ncol(Fm) == 1) Fm[, 1] else Fm
    },
    predict_proba = function(self, X) {
      Fm <- gb_raw(self, X)
      if (ncol(Fm) == 1) {
        return(cbind(stats::plogis(-Fm[, 1]), stats::plogis(Fm[, 1])))
      }
      softmax(Fm)
    },
    extra = function(obj, check) gb_staged_methods(obj, check, TRUE)
  )
})

#' AdaBoost
#'
#' The SAMME boosting algorithm of `sklearn.ensemble.AdaBoostClassifier`, on
#' decision trees (stumps by default). Rows are reweighted after each round,
#' and trees are grown on the weighted rows, so the ensemble matches
#' scikit-learn's whenever the trees do.
#'
#' @section Construction:
#' `AdaBoostClassifier$new(estimator = NULL, n_estimators = 50,
#' learning_rate = 1, random_state = NULL)`
#'
#' `estimator` is `NULL` (a tree of depth 1) or a [DecisionTreeClassifier].
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`, `$decision_function(X)`,
#' `$score(X, y)`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `estimators_`, `estimator_weights_`, `estimator_errors_`,
#' `feature_importances_`, `classes_`, `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' ada <- AdaBoostClassifier$new(n_estimators = 20)$fit(iris[1:4], iris$Species)
#' ada$score(iris[1:4], iris$Species)
AdaBoostClassifier <- list(new = function(estimator = NULL, n_estimators = 50,
                                          learning_rate = 1,
                                          random_state = NULL) {
  new_estimator(
    "AdaBoostClassifier", "classifier",
    list(estimator = estimator, n_estimators = n_estimators,
         learning_rate = learning_rate, random_state = random_state),
    fit = function(X, y, params) {
      base <- if (is.null(params$estimator)) {
        DecisionTreeClassifier$new(max_depth = 1)
      } else params$estimator
      if (!inherits(base, "sklearnR_estimator") ||
          !base$name %in% c("DecisionTreeClassifier", "ExtraTreeClassifier")) {
        stop("estimator must be NULL or a DecisionTreeClassifier",
             call. = FALSE)
      }
      check_positive(params$learning_rate, "learning_rate")
      stopifnot(is_count(params$n_estimators))
      tp <- tree_params_check(base$params, FALSE)
      splitter <- if (base$name == "ExtraTreeClassifier") "random" else "best"
      k <- nlevels(y)
      codes <- as.integer(y)
      w <- rep(1 / nrow(X), nrow(X))
      trees <- list()
      weights <- numeric(params$n_estimators)
      errors <- rep(1, params$n_estimators)
      with_seed(params$random_state, {
        for (m in seq_len(params$n_estimators)) {
          w <- pmax(w, .Machine$double.eps)
          t <- grow_tree(X, codes, w, tp, FALSE, k, splitter)
          pred <- max.col(t$value[tree_apply(t, X), , drop = FALSE],
                          ties.method = "first")
          wrong <- pred != codes
          err <- sum(w * wrong) / sum(w)
          if (err <= 0) {
            trees[[m]] <- t
            weights[m] <- 1
            errors[m] <- 0
            break
          }
          if (err >= 1 - 1 / k) {
            if (!length(trees)) {
              stop("The base classifier is worse than random", call. = FALSE)
            }
            break
          }
          alpha <- params$learning_rate * (log((1 - err) / err) + log(k - 1))
          trees[[m]] <- t
          weights[m] <- alpha
          errors[m] <- err
          if (m < params$n_estimators) {
            w <- exp(log(w) + alpha * wrong * (w > 0))
            total <- sum(w)
            if (!is.finite(total) || total <= 0) break
            w <- w / total
          }
        }
      })
      used <- weights[seq_along(trees)]
      imp <- Reduce(`+`, Map(function(t, a) a * t$importances, trees, used)) /
        sum(used)
      list(estimators_ = trees, estimator_weights_ = weights,
           estimator_errors_ = errors,
           feature_importances_ = stats::setNames(imp, colnames(X)))
    },
    decision_function = function(self, X) ada_decision(self, X),
    predict_proba = function(self, X) {
      d <- ada_decision(self, X)
      k <- length(self$classes_)
      if (k == 2) return(softmax(cbind(-d, d) / 2))
      softmax(d / (k - 1))
    },
    extra = function(obj, check) {
      obj$staged_decision_function <- function(X) {
        ada_stages(obj, check(X))
      }
      staged_class_methods(obj, ada_proba)
      add_staged_score(obj, accuracy_score)
    }
  )
})

ada_decision <- function(self, X) {
  stages <- ada_stages(self, X)
  stages[[length(stages)]]
}

# The decision values after each stage
ada_stages <- function(self, X) {
  if (is.null(self$estimators_)) stop("Call fit first", call. = FALSE)
  k <- length(self$classes_)
  w <- self$estimator_weights_[seq_along(self$estimators_)]
  total <- matrix(0, nrow(X), k)
  lapply(seq_along(self$estimators_), function(m) {
    t <- self$estimators_[[m]]
    pred <- max.col(t$value[tree_apply(t, X), , drop = FALSE],
                    ties.method = "first")
    hit <- outer(pred, seq_len(k), "==")
    total <<- total + ifelse(hit, w[m], -w[m] / (k - 1))
    now <- total / sum(w[seq_len(m)])
    if (k == 2) now[, 2] - now[, 1] else now
  })
}

#' Bagging
#'
#' Bootstrap aggregation of any estimator, following
#' `sklearn.ensemble.BaggingClassifier` and `BaggingRegressor`. Each copy is
#' fitted on a resample of the rows. The classifier averages the copies'
#' probabilities when they have `$predict_proba()` and their votes otherwise.
#' Results agree with scikit-learn statistically.
#'
#' @section Construction:
#' `BaggingClassifier$new(estimator = NULL, n_estimators = 10,
#' max_samples = 1, bootstrap = TRUE, random_state = NULL)`
#'
#' `BaggingRegressor$new(...)` with the same arguments. `estimator = NULL`
#' means a decision tree.
#'
#' * `max_samples`: rows drawn for each copy, as a fraction of the rows in
#'   (0, 1] or a whole number from 2 up.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
#' `$clone()` and, for the classifier, `$predict_proba(X)` and, when the copies
#' have it, `$decision_function(X)` (the average of theirs).
#'
#' @section Fitted attributes:
#' `estimators_`, `estimators_samples_`, `n_features_in_`,
#' `feature_names_in_` and, for the classifier, `classes_`.
#'
#' @format NULL
#' @usage NULL
#' @name bagging
#' @examples
#' bag <- BaggingRegressor$new(random_state = 3)$fit(mtcars[-1], mtcars$mpg)
#' bag$score(mtcars[-1], mtcars$mpg)
NULL

new_bagging <- function(name, kind, params) {
  classify <- kind == "classifier"
  new_estimator(
    name, kind, params,
    fit = function(X, y, params) {
      base <- params$estimator
      if (is.null(base)) {
        base <- if (classify) DecisionTreeClassifier$new() else
          DecisionTreeRegressor$new()
      }
      stopifnot(is_count(params$n_estimators), is_flag(params$bootstrap))
      n <- nrow(X)
      m <- params$max_samples
      size <- if (is.numeric(m) && m <= 1 && m > 0 && !is.integer(m)) {
        max(1, floor(m * n))
      } else if (is_count(m) && m <= n) m else
        stop("max_samples must be a fraction in (0, 1] or a row count",
             call. = FALSE)
      draws <- list()
      models <- with_seed(params$random_state, lapply(
        seq_len(params$n_estimators), function(b) {
          rows <- sample.int(n, size, replace = params$bootstrap)
          draws[[b]] <<- rows
          fit_y <- y[rows]
          if (classify) {
            fit_y <- factor(as.character(fit_y), levels = levels(y))
          }
          model <- base$clone()
          seed <- sample.int(.Machine$integer.max, 1)
          if ("random_state" %in% names(model$params)) {
            model$set_params(random_state = seed)
          }
          model$fit(X[rows, , drop = FALSE], fit_y)
        }))
      list(estimators_ = models, estimators_samples_ = draws)
    },
    predict = if (!classify) function(self, X) {
      rowMeans(matrix(vapply(self$estimators_, function(m) m$predict(X),
                             numeric(nrow(X))), nrow(X)))
    },
    predict_proba = if (classify) function(self, X) {
      Reduce(`+`, lapply(self$estimators_, function(m) {
        aligned_proba(m, X, self$classes_)
      })) / length(self$estimators_)
    },
    extra = if (classify) function(obj, check) {
      method_if(obj, "decision_function", function() {
        model <- if (is.null(obj$estimators_)) obj$params$estimator else
          obj$estimators_[[1]]
        is.function(model$decision_function)
      }, function(X) {
        X <- check(X)
        Reduce(`+`, lapply(obj$estimators_, function(m) {
          if (length(m$classes_) != length(obj$classes_)) {
            stop("decision_function needs every class in every resample; ",
                 "use a larger max_samples", call. = FALSE)
          }
          m$decision_function(X)
        })) / length(obj$estimators_)
      })
    }
  )
}

# Class probabilities of a fitted classifier, in the order of `classes`
aligned_proba <- function(model, X, classes) {
  out <- matrix(0, nrow(X), length(classes))
  colnames(out) <- as.character(classes)
  if (is.function(model$predict_proba)) {
    p <- model$predict_proba(X)
    out[, as.character(model$classes_)] <- p
  } else {
    pred <- as.character(model$predict(X))
    out[cbind(seq_len(nrow(X)), match(pred, as.character(classes)))] <- 1
  }
  out
}

#' @rdname bagging
#' @format NULL
#' @usage NULL
#' @export
BaggingClassifier <- list(new = function(estimator = NULL, n_estimators = 10,
                                         max_samples = 1, bootstrap = TRUE,
                                         random_state = NULL) {
  new_bagging("BaggingClassifier", "classifier",
              list(estimator = estimator, n_estimators = n_estimators,
                   max_samples = max_samples, bootstrap = bootstrap,
                   random_state = random_state))
})

#' @rdname bagging
#' @format NULL
#' @usage NULL
#' @export
BaggingRegressor <- list(new = function(estimator = NULL, n_estimators = 10,
                                        max_samples = 1, bootstrap = TRUE,
                                        random_state = NULL) {
  new_bagging("BaggingRegressor", "regressor",
              list(estimator = estimator, n_estimators = n_estimators,
                   max_samples = max_samples, bootstrap = bootstrap,
                   random_state = random_state))
})

#' Voting and stacking ensembles
#'
#' Combine several fitted models, following `sklearn.ensemble.VotingClassifier`,
#' `VotingRegressor`, `StackingClassifier` and `StackingRegressor`.
#'
#' * Voting: `voting = "hard"` takes the weighted majority of predicted
#'   classes (ties go to the first class); `"soft"` averages probabilities.
#'   The regressor averages predictions.
#' * Stacking: each model's out-of-fold predictions, from `cv` folds as in
#'   [cross_val_score()], train `final_estimator`; the models are then refitted
#'   on all rows. Classifiers contribute probabilities (the second class only
#'   for two classes), decision values or predictions, in that order of
#'   preference, as scikit-learn's `stack_method = "auto"`.
#'
#' @section Construction:
#' `VotingClassifier$new(estimators, voting = "hard", weights = NULL,
#' flatten_transform = TRUE)`
#'
#' `VotingRegressor$new(estimators, weights = NULL)`
#'
#' `StackingClassifier$new(estimators, final_estimator = NULL, cv = 5,
#' passthrough = FALSE)` (final model `LogisticRegression$new()` by default)
#'
#' `StackingRegressor$new(estimators, final_estimator = NULL, cv = 5,
#' passthrough = FALSE)` (final model `RidgeCV$new()` by default)
#'
#' `estimators` is a named list of unfitted models. `flatten_transform` only
#' affects `$transform()` with soft voting.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
#' `$clone()`, `$transform(X)`, `$fit_transform(X, y)` and, for soft voting and
#' stacking classifiers, `$predict_proba(X)`.
#'
#' `$transform(X)` gives the stacked features for stacking and each model's
#' predictions, one column per model, for `VotingRegressor`. For
#' `VotingClassifier` it gives each model's predicted class, as its position in
#' `classes_` counted from 0, with hard voting; and each model's probabilities
#' with soft voting, side by side or, with `flatten_transform = FALSE`, in an
#' array of models by rows by classes.
#'
#' @section Fitted attributes:
#' `estimators_` (fitted, by name), `final_estimator_` (stacking),
#' `n_features_in_`, `feature_names_in_` and, for classifiers, `classes_`.
#'
#' @format NULL
#' @usage NULL
#' @name voting_stacking
#' @examples
#' vote <- VotingClassifier$new(list(
#'   lr = LogisticRegression$new(), nb = GaussianNB$new()), voting = "soft")
#' vote$fit(iris[1:4], iris$Species)$score(iris[1:4], iris$Species)
NULL

check_members <- function(estimators) {
  if (!is.list(estimators) || !length(estimators) ||
      is.null(names(estimators)) || !all(nzchar(names(estimators))) ||
      !all(vapply(estimators, inherits, TRUE, "sklearnR_estimator") |
           vapply(estimators, inherits, TRUE, "sklearnR_pipeline"))) {
    stop("estimators must be a named list of estimators", call. = FALSE)
  }
}

member_weights <- function(weights, k) {
  if (is.null(weights)) return(rep(1, k))
  if (length(weights) != k) stop("Give one weight per estimator", call. = FALSE)
  weights
}

fit_members <- function(estimators, X, y) {
  lapply(estimators, function(e) e$clone()$fit(X, y))
}

#' @rdname voting_stacking
#' @format NULL
#' @usage NULL
#' @export
VotingClassifier <- list(new = function(estimators, voting = "hard",
                                        weights = NULL,
                                        flatten_transform = TRUE) {
  new_estimator(
    "VotingClassifier", "classifier",
    list(estimators = estimators, voting = voting, weights = weights,
         flatten_transform = flatten_transform),
    fit = function(X, y, params) {
      check_members(params$estimators)
      stopifnot(is_flag(params$flatten_transform))
      stopifnot(params$voting %in% c("hard", "soft"))
      list(estimators_ = fit_members(params$estimators, X, y))
    },
    predict = function(self, X) {
      w <- member_weights(self$params$weights, length(self$estimators_))
      if (self$params$voting == "soft") {
        return(max.col(self$predict_proba(X), ties.method = "first"))
      }
      votes <- matrix(0, nrow(X), length(self$classes_))
      for (m in seq_along(self$estimators_)) {
        pred <- as.character(self$estimators_[[m]]$predict(X))
        idx <- match(pred, as.character(self$classes_))
        votes[cbind(seq_len(nrow(X)), idx)] <-
          votes[cbind(seq_len(nrow(X)), idx)] + w[m]
      }
      max.col(votes, ties.method = "first")
    },
    extra = function(obj, check) {
      obj$predict_proba <- function(X) {
        if (obj$params$voting != "soft") {
          stop("predict_proba needs voting = \"soft\"", call. = FALSE)
        }
        X <- check(X)
        w <- member_weights(obj$params$weights, length(obj$estimators_))
        p <- Reduce(`+`, Map(function(m, wt) wt * aligned_proba(m, X,
                                                                obj$classes_),
                             obj$estimators_, w)) / sum(w)
        dimnames(p) <- list(NULL, obj$classes_)
        p
      }
      soft <- function() obj$params$voting == "soft"
      obj$transform <- function(X) {
        X <- check(X)
        if (!soft()) {
          out <- lapply(obj$estimators_, function(m) {
            match(as.character(m$predict(X)), as.character(obj$classes_)) - 1
          })
          return(voting_columns(obj, do.call(cbind, out)))
        }
        each <- lapply(obj$estimators_, function(m) {
          if (!is.function(m$predict_proba)) {
            stop(m$name, " has no predict_proba()", call. = FALSE)
          }
          unname(m$predict_proba(X))
        })
        if (obj$params$flatten_transform) {
          return(voting_columns(obj, do.call(cbind, each)))
        }
        aperm(array(unlist(each), c(nrow(X), length(obj$classes_),
                                    length(each))), c(3, 1, 2))
      }
      set_names_out(obj, function(names) {
        if (soft() && !obj$params$flatten_transform) {
          stop("There are no feature names with flatten_transform = FALSE",
               call. = FALSE)
        }
        voting_names(obj, if (soft()) length(obj$classes_))
      })
      add_fit_transform(obj)
    },
    input = identity_input
  )
})

# scikit-learn's names for the columns of a voting ensemble's transform()
voting_names <- function(obj, classes = NULL) {
  names <- paste0(tolower(obj$name), "_", names(obj$estimators_))
  if (is.null(classes)) return(names)
  paste0(rep(names, each = classes), seq_len(classes) - 1)
}

# The stacked columns and, with passthrough, the original features
stack_names <- function(obj, input_names) {
  out <- output_names(obj, obj$n_stacked_)
  if (obj$params$passthrough) c(out, input_names) else out
}

voting_columns <- function(obj, out) {
  colnames(out) <- obj$get_feature_names_out()
  out
}

# Meta-estimators pass rows through untouched, so each member checks them
identity_input <- function(X) check_names(as_rows(X))

#' @rdname voting_stacking
#' @format NULL
#' @usage NULL
#' @export
VotingRegressor <- list(new = function(estimators, weights = NULL) {
  new_estimator(
    "VotingRegressor", "regressor",
    list(estimators = estimators, weights = weights),
    fit = function(X, y, params) {
      check_members(params$estimators)
      list(estimators_ = fit_members(params$estimators, X, y))
    },
    predict = function(self, X) {
      w <- member_weights(self$params$weights, length(self$estimators_))
      P <- vapply(self$estimators_, function(m) m$predict(X), numeric(nrow(X)))
      drop(matrix(P, nrow(X)) %*% w) / sum(w)
    },
    extra = function(obj, check) {
      obj$transform <- function(X) {
        X <- check(X)
        voting_columns(obj, do.call(cbind, lapply(obj$estimators_, function(m) {
          m$predict(X)
        })))
      }
      set_names_out(obj, function(names) voting_names(obj))
      add_fit_transform(obj)
    },
    input = identity_input
  )
})

stack_features <- function(model, X, classes) {
  if (is.null(classes)) return(matrix(model$predict(X), ncol = 1))
  if (is.function(model$predict_proba)) {
    p <- tryCatch(aligned_proba(model, X, classes), error = function(e) NULL)
    if (!is.null(p)) {
      return(if (length(classes) == 2) p[, 2, drop = FALSE] else p)
    }
  }
  if (is.function(model$decision_function)) {
    return(as.matrix(model$decision_function(X)))
  }
  pred <- model$predict(X)
  matrix(match(as.character(pred), as.character(classes)) - 1, ncol = 1)
}

# The original features after the stacked ones, which need names of their own
pass_through <- function(S, X) {
  X <- as.matrix(X)
  colnames(X) <- feature_labels(X)
  cbind(S, X)
}

new_stacking <- function(name, kind, params) {
  classify <- kind == "classifier"
  stacked <- function(models, X, classes, passthrough) {
    S <- do.call(cbind, lapply(models, function(m) {
      stack_features(m, X, classes)
    }))
    colnames(S) <- paste0("stack", seq_len(ncol(S)))
    if (passthrough) S <- pass_through(S, X)
    S
  }
  new_estimator(
    name, kind, params,
    fit = function(X, y, params) {
      check_members(params$estimators)
      final <- params$final_estimator
      if (is.null(final)) {
        final <- if (classify) LogisticRegression$new() else RidgeCV$new()
      }
      classes <- if (classify) class_labels(y)
      folds <- make_folds(params$cv, classify, X, y)
      oof <- lapply(params$estimators, function(e) {
        out <- NULL
        for (fold in folds) {
          m <- e$clone()$fit(X[fold$train, , drop = FALSE], y[fold$train])
          f <- stack_features(m, X[fold$test, , drop = FALSE], classes)
          if (is.null(out)) out <- matrix(NA_real_, nrow(X), ncol(f))
          out[fold$test, ] <- f
        }
        out
      })
      S <- do.call(cbind, oof)
      colnames(S) <- paste0("stack", seq_len(ncol(S)))
      if (params$passthrough) S <- pass_through(S, X)
      list(estimators_ = fit_members(params$estimators, X, y),
           final_estimator_ = final$clone()$fit(S, y),
           n_stacked_ = sum(vapply(oof, ncol, 0)))
    },
    predict = function(self, X) {
      S <- stacked(self$estimators_, X, if (classify) self$classes_,
                   self$params$passthrough)
      p <- self$final_estimator_$predict(S)
      if (classify) match(as.character(p), as.character(self$classes_)) else p
    },
    extra = function(obj, check) {
      obj$transform <- function(X) {
        stacked(obj$estimators_, check(X), if (classify) obj$classes_,
                obj$params$passthrough)
      }
      add_fit_transform(obj)
      set_names_out(obj, function(names) stack_names(obj, names))
      if (classify) {
        method_if(obj, "decision_function", function() {
          final <- obj$final_estimator_ %||% obj$params$final_estimator %||%
            LogisticRegression$new()
          is.function(final$decision_function)
        }, function(X) {
          X <- check(X)
          obj$final_estimator_$decision_function(obj$transform(X))
        })
        obj$predict_proba <- function(X) {
          p <- aligned_proba(obj$final_estimator_, obj$transform(X),
                             obj$classes_)
          dimnames(p) <- list(NULL, obj$classes_)
          p
        }
      }
    },
    input = identity_input
  )
}

#' @rdname voting_stacking
#' @format NULL
#' @usage NULL
#' @export
StackingClassifier <- list(new = function(estimators, final_estimator = NULL,
                                          cv = 5, passthrough = FALSE) {
  new_stacking("StackingClassifier", "classifier",
               list(estimators = estimators, final_estimator = final_estimator,
                    cv = cv, passthrough = passthrough))
})

#' @rdname voting_stacking
#' @format NULL
#' @usage NULL
#' @export
StackingRegressor <- list(new = function(estimators, final_estimator = NULL,
                                         cv = 5, passthrough = FALSE) {
  new_stacking("StackingRegressor", "regressor",
               list(estimators = estimators, final_estimator = final_estimator,
                    cv = cv, passthrough = passthrough))
})

#' Ridge regression with built-in cross-validation
#'
#' Chooses the penalty of [Ridge] by efficient leave-one-out cross-validation,
#' following `sklearn.linear_model.RidgeCV` with its default `cv = NULL`.
#'
#' @section Construction:
#' `RidgeCV$new(alphas = c(0.1, 1, 10), fit_intercept = TRUE)`
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `alpha_`, `best_score_` (negative mean squared leave-one-out error),
#' `coef_`, `intercept_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' RidgeCV$new(alphas = 10^(-2:3))$fit(mtcars[-1], mtcars$mpg)$alpha_
RidgeCV <- list(new = function(alphas = c(0.1, 1, 10), fit_intercept = TRUE) {
  new_estimator(
    "RidgeCV", "regressor", list(alphas = alphas, fit_intercept = fit_intercept),
    fit = function(X, y, params) {
      stopifnot(is.numeric(params$alphas), length(params$alphas) >= 1,
                all(params$alphas > 0), is_flag(params$fit_intercept))
      d <- centre(X, y, params$fit_intercept)
      s <- svd(d$X)
      n <- nrow(X)
      uty <- drop(crossprod(s$u, d$y))
      errors <- vapply(params$alphas, function(a) {
        f <- s$d^2 / (s$d^2 + a)
        fitted <- drop(s$u %*% (f * uty))
        h <- rowSums(sweep(s$u^2, 2, f, "*"))
        if (params$fit_intercept) h <- h + 1 / n
        mean(((d$y - fitted) / (1 - h))^2)
      }, 0)
      best <- which.min(errors)
      s2 <- ridge_solve(X, y, params$alphas[best], params$fit_intercept)
      list(alpha_ = params$alphas[best], best_score_ = -errors[best],
           coef_ = stats::setNames(drop(s2$coef), colnames(X)),
           intercept_ = s2$intercept)
    },
    predict = linear_predict
  )
})
