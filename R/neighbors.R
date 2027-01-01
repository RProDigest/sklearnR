# Pairwise distances between the rows of A and B
pairwise_distances <- function(A, B, metric = "euclidean", p = 2) {
  if (metric == "minkowski" && p == 2) metric <- "euclidean"
  if (metric == "minkowski" && p == 1) metric <- "manhattan"
  switch(metric,
    euclidean = {
      d <- outer(rowSums(A^2), rowSums(B^2), "+") - 2 * tcrossprod(A, B)
      sqrt(pmax(d, 0))
    },
    sqeuclidean = pmax(outer(rowSums(A^2), rowSums(B^2), "+") -
                         2 * tcrossprod(A, B), 0),
    manhattan = , cityblock = , l1 =
      apply(B, 1, function(b) rowSums(abs(sweep(A, 2, b)))) |>
      matrix(nrow(A), nrow(B)),
    chebyshev = apply(B, 1, function(b) apply(abs(sweep(A, 2, b)), 1, max)) |>
      matrix(nrow(A), nrow(B)),
    minkowski = apply(B, 1, function(b) rowSums(abs(sweep(A, 2, b))^p)^(1 / p)) |>
      matrix(nrow(A), nrow(B)),
    cosine = {
      na <- sqrt(rowSums(A^2))
      nb <- sqrt(rowSums(B^2))
      pmax(1 - tcrossprod(A, B) / outer(na, nb), 0)
    },
    stop("Unknown metric '", metric, "'", call. = FALSE)
  )
}

# Indices and distances of the k nearest training rows, ties by row order
nearest <- function(D, k) {
  idx <- t(apply(D, 1, function(d) order(d, seq_along(d))[seq_len(k)]))
  if (k == 1) idx <- matrix(idx, ncol = 1)
  dist <- matrix(D[cbind(rep(seq_len(nrow(D)), k), as.vector(idx))], nrow(D))
  list(index = idx, distance = dist)
}

neighbour_weights <- function(dist, weights) {
  if (is.function(weights)) return(weights(dist))
  if (identical(weights, "uniform")) return(matrix(1, nrow(dist), ncol(dist)))
  if (!identical(weights, "distance")) {
    stop("weights must be \"uniform\", \"distance\" or a function",
         call. = FALSE)
  }
  w <- 1 / dist
  zero <- dist == 0
  rows <- rowSums(zero) > 0
  w[rows, ] <- zero[rows, ] * 1
  w
}

neighbour_params <- function(params) {
  stopifnot(params$metric %in% c("minkowski", "euclidean", "manhattan",
                                 "chebyshev", "cosine", "sqeuclidean"))
}

#' Nearest-neighbour models
#'
#' Classification and regression from nearby training rows, following
#' `sklearn.neighbors`. Distances are computed by brute force, which suits the
#' moderate data sizes R users usually fit in memory. Ties in distance are
#' broken by training row order.
#'
#' * `KNeighborsClassifier` and `KNeighborsRegressor` use the `n_neighbors`
#'   closest rows.
#' * `RadiusNeighborsClassifier` and `RadiusNeighborsRegressor` use every row
#'   within `radius`. A classifier row with no neighbours is an error unless
#'   `outlier_label` is given; a regressor returns `NaN` for it.
#' * `NearestCentroid` assigns each row to the class with the closest mean.
#' * `NearestNeighbors` only finds neighbours, through `$kneighbors()` and
#'   `$radius_neighbors()`.
#'
#' @section Construction:
#' `KNeighborsClassifier$new(n_neighbors = 5, weights = "uniform", p = 2,
#' metric = "minkowski")`
#'
#' `KNeighborsRegressor$new(n_neighbors = 5, weights = "uniform", p = 2,
#' metric = "minkowski")`
#'
#' `RadiusNeighborsClassifier$new(radius = 1, weights = "uniform", p = 2,
#' metric = "minkowski", outlier_label = NULL)`
#'
#' `RadiusNeighborsRegressor$new(radius = 1, weights = "uniform", p = 2,
#' metric = "minkowski")`
#'
#' `NearestCentroid$new(metric = "euclidean")`
#'
#' `NearestNeighbors$new(n_neighbors = 5, radius = 1, p = 2,
#' metric = "minkowski")`
#'
#' * `weights`: `"uniform"`, `"distance"` (inverse distance; rows at distance
#'   zero take all the weight) or a function of a distance matrix.
#' * `metric`: `"minkowski"` (with power `p`), `"euclidean"`, `"manhattan"`,
#'   `"chebyshev"`, `"cosine"` or `"sqeuclidean"`.
#'
#' @section Methods:
#' `$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
#' `$clone()`; `$predict_proba(X)` for the neighbour classifiers and, with the
#' Euclidean metric, `NearestCentroid`, which then also has
#' `$decision_function(X)`. These two scale each feature by its spread within
#' the classes and `$predict(X)` does not, as in scikit-learn, so they can
#' favour different classes;
#' `$kneighbors(X = NULL, n_neighbors = NULL)` (a list of `distances` and
#' 1-based `indices`; with no `X` each training row's own neighbours,
#' excluding itself) for the k-neighbour models and `NearestNeighbors`,
#' which also has `$radius_neighbors(X = NULL, radius = NULL)`.
#'
#' @section Fitted attributes:
#' `n_samples_fit_`, `classes_` (classifiers), `centroids_` and
#' `within_class_std_dev_` (`NearestCentroid`), `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name neighbors
#' @examples
#' knn <- KNeighborsClassifier$new(n_neighbors = 3)$fit(iris[1:4], iris$Species)
#' knn$predict(iris[c(1, 51, 101), 1:4])
#' knn$kneighbors(iris[1, 1:4], 2)
NULL

knn_extra <- function(obj, check) {
  obj$kneighbors <- function(X = NULL, n_neighbors = NULL) {
    k <- if (is.null(n_neighbors)) obj$params$n_neighbors else n_neighbors
    if (is.null(X)) {
      D <- neighbour_distances(obj, obj$fit_X_)
      diag(D) <- Inf
    } else {
      D <- neighbour_distances(obj, check(X))
    }
    stopifnot(is_count(k), k <= obj$n_samples_fit_)
    nn <- nearest(D, k)
    list(distances = nn$distance, indices = nn$index)
  }
  obj$radius_neighbors <- function(X = NULL, radius = NULL) {
    r <- if (is.null(radius)) obj$params$radius else radius
    self <- is.null(X)
    D <- neighbour_distances(obj, if (self) obj$fit_X_ else check(X))
    if (self) diag(D) <- Inf
    idx <- lapply(seq_len(nrow(D)), function(i) {
      j <- which(D[i, ] <= r)
      j[order(D[i, j])]
    })
    list(distances = lapply(seq_along(idx), function(i) D[i, idx[[i]]]),
         indices = idx)
  }
  neighbour_graph_methods(obj)
}

neighbour_distances <- function(self, X) {
  pairwise_distances(X, self$fit_X_, self$params$metric, self$params$p)
}

store_training <- function(X, y, params) {
  neighbour_params(params)
  list(fit_X_ = X, fit_y_ = y, n_samples_fit_ = nrow(X))
}

knn_votes <- function(self, X) {
  nn <- nearest(neighbour_distances(self, X), self$params$n_neighbors)
  w <- neighbour_weights(nn$distance, self$params$weights)
  codes <- matrix(as.integer(self$fit_y_)[nn$index], nrow(X))
  k <- nlevels(self$fit_y_)
  votes <- vapply(seq_len(k), function(c) rowSums(w * (codes == c)),
                  numeric(nrow(X)))
  if (nrow(X) == 1) votes <- matrix(votes, 1)
  votes
}

#' @rdname neighbors
#' @format NULL
#' @usage NULL
#' @export
KNeighborsClassifier <- list(new = function(n_neighbors = 5,
                                            weights = "uniform", p = 2,
                                            metric = "minkowski") {
  new_estimator(
    "KNeighborsClassifier", "classifier",
    list(n_neighbors = n_neighbors, weights = weights, p = p, metric = metric),
    fit = function(X, y, params) {
      stopifnot(is_count(params$n_neighbors), params$n_neighbors <= nrow(X))
      store_training(X, y, params)
    },
    predict_proba = function(self, X) {
      v <- knn_votes(self, X)
      v / rowSums(v)
    },
    extra = knn_extra
  )
})

#' @rdname neighbors
#' @format NULL
#' @usage NULL
#' @export
KNeighborsRegressor <- list(new = function(n_neighbors = 5,
                                           weights = "uniform", p = 2,
                                           metric = "minkowski") {
  new_estimator(
    "KNeighborsRegressor", "regressor",
    list(n_neighbors = n_neighbors, weights = weights, p = p, metric = metric),
    fit = function(X, y, params) {
      stopifnot(is_count(params$n_neighbors), params$n_neighbors <= nrow(X))
      store_training(X, y, params)
    },
    predict = function(self, X) {
      nn <- nearest(neighbour_distances(self, X), self$params$n_neighbors)
      w <- neighbour_weights(nn$distance, self$params$weights)
      values <- matrix(self$fit_y_[nn$index], nrow(X))
      rowSums(w * values) / rowSums(w)
    },
    extra = knn_extra
  )
})

within_radius <- function(self, X) {
  D <- neighbour_distances(self, X)
  inside <- D <= self$params$radius
  w <- neighbour_weights(D, self$params$weights)
  w[!inside] <- 0
  if (identical(self$params$weights, "distance")) {
    zero <- D == 0 & inside
    rows <- rowSums(zero) > 0
    w[rows, ] <- zero[rows, ] * 1
  }
  list(w = w, any = rowSums(inside) > 0)
}

#' @rdname neighbors
#' @format NULL
#' @usage NULL
#' @export
RadiusNeighborsClassifier <- list(new = function(radius = 1,
                                                 weights = "uniform", p = 2,
                                                 metric = "minkowski",
                                                 outlier_label = NULL) {
  new_estimator(
    "RadiusNeighborsClassifier", "classifier",
    list(radius = radius, weights = weights, p = p, metric = metric,
         outlier_label = outlier_label),
    fit = function(X, y, params) {
      check_positive(params$radius, "radius")
      store_training(X, y, params)
    },
    predict_proba = function(self, X) {
      r <- within_radius(self, X)
      codes <- as.integer(self$fit_y_)
      votes <- vapply(seq_len(nlevels(self$fit_y_)), function(c) {
        rowSums(r$w[, codes == c, drop = FALSE])
      }, numeric(nrow(X)))
      if (nrow(X) == 1) votes <- matrix(votes, 1)
      if (any(!r$any)) {
        label <- self$params$outlier_label
        if (is.null(label)) {
          stop("No neighbours found within radius for some rows; give ",
               "outlier_label or a larger radius", call. = FALSE)
        }
        votes[!r$any, ] <- 0
        hit <- match(as.character(label), levels(self$fit_y_))
        if (!is.na(hit)) votes[!r$any, hit] <- 1
      }
      out <- votes / rowSums(votes)
      out[!is.finite(out)] <- 0
      out
    },
    predict = function(self, X) {
      p <- self$predict_proba(X)
      max.col(p, ties.method = "first")
    },
    extra = function(obj, check) knn_extra(obj, check)
  )
})

#' @rdname neighbors
#' @format NULL
#' @usage NULL
#' @export
RadiusNeighborsRegressor <- list(new = function(radius = 1,
                                                weights = "uniform", p = 2,
                                                metric = "minkowski") {
  new_estimator(
    "RadiusNeighborsRegressor", "regressor",
    list(radius = radius, weights = weights, p = p, metric = metric),
    fit = function(X, y, params) {
      check_positive(params$radius, "radius")
      store_training(X, y, params)
    },
    predict = function(self, X) {
      r <- within_radius(self, X)
      out <- drop(r$w %*% self$fit_y_) / rowSums(r$w)
      out[!r$any] <- NaN
      out
    },
    extra = knn_extra
  )
})

#' @rdname neighbors
#' @format NULL
#' @usage NULL
#' @export
NearestCentroid <- list(new = function(metric = "euclidean") {
  new_estimator(
    "NearestCentroid", "classifier", list(metric = metric),
    fit = function(X, y, params) {
      stopifnot(params$metric %in% c("euclidean", "manhattan"))
      centroids <- if (params$metric == "euclidean") class_means(X, y) else
        t(vapply(levels(y), function(k) {
          apply(X[y == k, , drop = FALSE], 2, stats::median)
        }, numeric(ncol(X))))
      spread <- colSums((X - centroids[as.integer(y), , drop = FALSE])^2)
      list(centroids_ = centroids,
           within_class_std_dev_ = sqrt(spread / (nrow(X) - nlevels(y))))
    },
    predict = function(self, X) {
      D <- pairwise_distances(X, self$centroids_, self$params$metric)
      max.col(-D, ties.method = "first")
    },
    extra = function(obj, check) {
      # discriminant scores with equal priors; unlike predict(), they scale
      # each feature by its spread within the classes, as scikit-learn does
      scores <- function(X) {
        X <- check(X)
        s <- obj$within_class_std_dev_
        s[s == 0] <- 1
        D <- pairwise_distances(sweep(X, 2, s, "/"),
                                sweep(obj$centroids_, 2, s, "/"), "sqeuclidean")
        d <- -D - 2 * log(length(obj$classes_))
        dimnames(d) <- list(rownames(X), obj$classes_)
        d
      }
      euclidean <- function() identical(obj$params$metric, "euclidean")
      method_if(obj, "decision_function", euclidean, function(X) {
        d <- scores(X)
        if (ncol(d) == 2) d[, 2] - d[, 1] else d
      })
      method_if(obj, "predict_proba", euclidean, function(X) softmax(scores(X)))
      method_if(obj, "predict_log_proba", euclidean,
                function(X) log_softmax(scores(X)))
    }
  )
})

#' @rdname neighbors
#' @format NULL
#' @usage NULL
#' @export
NearestNeighbors <- list(new = function(n_neighbors = 5, radius = 1, p = 2,
                                        metric = "minkowski") {
  new_estimator(
    "NearestNeighbors", "unsupervised",
    list(n_neighbors = n_neighbors, radius = radius, p = p, metric = metric),
    fit = function(X, y, params) store_training(X, NULL, params),
    extra = knn_extra
  )
})
