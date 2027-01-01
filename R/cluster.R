# Clustering in the manner of sklearn.cluster. Labels count from 0, as in
# scikit-learn, and -1 marks noise.

nearest_centre <- function(X, centres) {
  D <- pairwise_distances(X, centres, "sqeuclidean")
  list(label = max.col(-D, ties.method = "first"),
       distance = D[cbind(seq_len(nrow(X)), max.col(-D, ties.method = "first"))])
}

kmeans_pp <- function(X, k) {
  n <- nrow(X)
  trials <- 2 + floor(log(k))
  centres <- matrix(0, k, ncol(X))
  first <- sample.int(n, 1)
  centres[1, ] <- X[first, ]
  closest <- pairwise_distances(X, X[first, , drop = FALSE], "sqeuclidean")[, 1]
  pot <- sum(closest)
  for (c in seq_len(k)[-1]) {
    if (pot <= 0) {
      cand <- sample.int(n, trials, replace = TRUE)
    } else {
      cand <- findInterval(stats::runif(trials) * pot, cumsum(closest)) + 1
      cand <- pmin(cand, n)
    }
    D <- pairwise_distances(X[cand, , drop = FALSE], X, "sqeuclidean")
    D <- pmin(D, matrix(closest, nrow(D), n, byrow = TRUE))
    pots <- rowSums(D)
    best <- which.min(pots)
    centres[c, ] <- X[cand[best], ]
    closest <- D[best, ]
    pot <- pots[best]
  }
  centres
}

lloyd <- function(X, centres, max_iter, tol) {
  k <- nrow(centres)
  labels <- NULL
  it <- 0
  for (it in seq_len(max_iter)) {
    a <- nearest_centre(X, centres)
    new <- centres
    for (c in seq_len(k)) {
      rows <- a$label == c
      if (any(rows)) new[c, ] <- colMeans(X[rows, , drop = FALSE])
    }
    empty <- setdiff(seq_len(k), unique(a$label))
    if (length(empty)) {
      far <- order(-a$distance)[seq_along(empty)]
      new[empty, ] <- X[far, ]
    }
    shift <- sum((new - centres)^2)
    same <- !is.null(labels) && identical(labels, a$label)
    centres <- new
    labels <- a$label
    if (same || shift <= tol) break
  }
  a <- nearest_centre(X, centres)
  list(centres = centres, labels = a$label, inertia = sum(a$distance),
       n_iter = it)
}

#' K-means clustering
#'
#' K-means by Lloyd's algorithm with k-means++ seeding, following
#' `sklearn.cluster.KMeans`, and its variants `MiniBatchKMeans` (updates from
#' random batches) and `BisectingKMeans` (repeatedly splits the cluster with
#' the largest inertia in two). Seeding and batches use R's generator, so
#' clusterings match scikit-learn's up to the numbering of clusters on
#' well-separated data, and exactly when `init` is a matrix of starting
#' centres.
#'
#' @section Construction:
#' `KMeans$new(n_clusters = 8, init = "k-means++", n_init = "auto",
#' max_iter = 300, tol = 1e-4, random_state = NULL)`
#'
#' `MiniBatchKMeans$new(n_clusters = 8, init = "k-means++", max_iter = 100,
#' batch_size = 1024, n_init = "auto", random_state = NULL, tol = 0,
#' max_no_improvement = 10)`
#'
#' `BisectingKMeans$new(n_clusters = 8, init = "random", n_init = 1,
#' random_state = NULL, max_iter = 300, tol = 1e-4)`
#'
#' * `init`: `"k-means++"`, `"random"` (rows chosen at random) or a matrix
#'   with one starting centre per row.
#' * `n_init`: runs from different seeds, keeping the lowest inertia.
#'   `"auto"` means 1 for k-means++ or a matrix and 10 for `"random"`.
#' * `tol`: convergence threshold on the squared shift of the centres, relative
#'   to the mean feature variance, as in scikit-learn.
#'
#' @section Methods:
#' `$fit(X)`, `$fit_predict(X)`, `$predict(X)`, `$transform(X)` (distances
#' to each centre), `$fit_transform(X)`, `$score(X)` (minus the inertia),
#' `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `cluster_centers_`, `labels_` (from 0), `inertia_`, `n_iter_`,
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name kmeans
#' @examples
#' km <- KMeans$new(n_clusters = 3, random_state = 0)$fit(iris[1:4])
#' table(km$labels_, iris$Species)
NULL

# One step of mini-batch k-means per call, as scikit-learn's partial_fit()
mini_batch_methods <- function(obj, check) {
  obj$partial_fit <- function(X, y = NULL) {
    X <- batch_input(obj, check, X)
    params <- obj$params
    k <- params$n_clusters
    stopifnot(is_count(k), is_count(params$batch_size))
    with_seed(params$random_state, {
      if (is.null(obj$cluster_centers_)) {
        if (k > nrow(X)) {
          stop("The first batch needs at least n_clusters rows", call. = FALSE)
        }
        obj$cluster_centers_ <- unname(initial_centres(X, k, params$init))
        obj$.counts <- numeric(k)
        obj$.since <- 0
        obj$n_steps_ <- 0
      }
      centres <- obj$cluster_centers_
      counts <- obj$.counts
      obj$.since <- obj$.since + min(params$batch_size, nrow(X))
      reassign <- any(counts == 0) || obj$.since >= 10 * k
      if (reassign) obj$.since <- 0
      label <- nearest_centre(X, centres)$label
      for (c in unique(label)) {
        rows <- X[label == c, , drop = FALSE]
        centres[c, ] <- (centres[c, ] * counts[c] + colSums(rows)) /
          (counts[c] + nrow(rows))
        counts[c] <- counts[c] + nrow(rows)
      }
      # clusters with very few rows start again from a row of this batch
      few <- counts < 0.01 * max(counts)
      if (reassign && any(few)) {
        most <- floor(0.5 * nrow(X))
        if (sum(few) > most) few[-order(counts)[seq_len(most)]] <- FALSE
        centres[few, ] <- X[sample.int(nrow(X), sum(few)), ]
        counts[few] <- min(counts[!few])
      }
    })
    colnames(centres) <- colnames(X)
    a <- nearest_centre(X, centres)
    obj$cluster_centers_ <- centres
    obj$.counts <- counts
    obj$labels_ <- a$label - 1L
    obj$inertia_ <- sum(a$distance)
    obj$n_steps_ <- obj$n_steps_ + 1
    invisible(obj)
  }
}

kmeans_estimator <- function(name, params, fit, extra = NULL) {
  new_estimator(
    name, "clusterer", params, fit = fit,
    predict = function(self, X) {
      nearest_centre(X, self$cluster_centers_)$label - 1L
    },
    transform = function(self, X) pairwise_distances(X, self$cluster_centers_),
    extra = function(obj, check) {
      obj$score <- function(X, y = NULL) {
        -sum(nearest_centre(check(X), obj$cluster_centers_)$distance)
      }
      if (!is.null(extra)) extra(obj, check)
    }
  )
}

initial_centres <- function(X, k, init) {
  if (is.matrix(init) || is.data.frame(init)) {
    init <- as.matrix(init)
    if (!identical(dim(init), c(as.integer(k), ncol(X)))) {
      stop("init must have one row per cluster and one column per feature",
           call. = FALSE)
    }
    return(init)
  }
  if (identical(init, "k-means++")) return(kmeans_pp(X, k))
  if (identical(init, "random")) {
    return(X[sample.int(nrow(X), k), , drop = FALSE])
  }
  stop("init must be \"k-means++\", \"random\" or a matrix", call. = FALSE)
}

run_count <- function(n_init, init) {
  if (identical(n_init, "auto")) {
    return(if (identical(init, "random")) 10 else 1)
  }
  stopifnot(is_count(n_init))
  if (is.matrix(init) || is.data.frame(init)) 1 else n_init
}

kmeans_best <- function(X, params) {
  k <- params$n_clusters
  stopifnot(is_count(k), k <= nrow(X), is_count(params$max_iter))
  tol <- params$tol * mean(apply(X, 2, function(v) mean((v - mean(v))^2)))
  runs <- run_count(params$n_init, params$init)
  with_seed(params$random_state, {
    best <- NULL
    for (r in seq_len(runs)) {
      fit <- lloyd(X, initial_centres(X, k, params$init), params$max_iter, tol)
      if (is.null(best) || fit$inertia < best$inertia) best <- fit
    }
    best
  })
}

#' @rdname kmeans
#' @format NULL
#' @usage NULL
#' @export
KMeans <- list(new = function(n_clusters = 8, init = "k-means++",
                              n_init = "auto", max_iter = 300, tol = 1e-4,
                              random_state = NULL) {
  kmeans_estimator(
    "KMeans",
    list(n_clusters = n_clusters, init = init, n_init = n_init,
         max_iter = max_iter, tol = tol, random_state = random_state),
    fit = function(X, y, params) {
      best <- kmeans_best(X, params)
      centres <- best$centres
      colnames(centres) <- colnames(X)
      list(cluster_centers_ = centres, labels_ = best$labels - 1L,
           inertia_ = best$inertia, n_iter_ = best$n_iter)
    }
  )
})

#' @rdname kmeans
#' @format NULL
#' @usage NULL
#' @export
MiniBatchKMeans <- list(new = function(n_clusters = 8, init = "k-means++",
                                       max_iter = 100, batch_size = 1024,
                                       n_init = "auto", random_state = NULL,
                                       tol = 0, max_no_improvement = 10) {
  kmeans_estimator(
    "MiniBatchKMeans",
    list(n_clusters = n_clusters, init = init, max_iter = max_iter,
         batch_size = batch_size, n_init = n_init, random_state = random_state,
         tol = tol, max_no_improvement = max_no_improvement),
    fit = function(X, y, params) {
      k <- params$n_clusters
      stopifnot(is_count(k), k <= nrow(X), is_count(params$batch_size))
      n <- nrow(X)
      batch <- min(params$batch_size, n)
      runs <- run_count(params$n_init, params$init)
      fit <- with_seed(params$random_state, {
        best <- NULL
        for (r in seq_len(runs)) {
          centres <- initial_centres(X, k, params$init)
          inertia <- sum(nearest_centre(X, centres)$distance)
          if (is.null(best) || inertia < best$inertia) {
            best <- list(centres = centres, inertia = inertia)
          }
        }
        centres <- best$centres
        counts <- numeric(k)
        steps <- ceiling(params$max_iter * n / batch)
        ewa <- NULL
        stale <- 0
        best_ewa <- Inf
        step <- 0
        for (step in seq_len(steps)) {
          rows <- sample.int(n, batch, replace = TRUE)
          a <- nearest_centre(X[rows, , drop = FALSE], centres)
          old <- centres
          for (c in unique(a$label)) {
            members <- rows[a$label == c]
            counts[c] <- counts[c] + length(members)
            centres[c, ] <- centres[c, ] +
              (colSums(X[members, , drop = FALSE]) -
                 length(members) * centres[c, ]) / counts[c]
          }
          cost <- mean(a$distance)
          alpha <- min(1, 2 * batch / (n + 1))
          ewa <- if (is.null(ewa)) cost else ewa * (1 - alpha) + cost * alpha
          if (params$tol > 0 &&
              sum((centres - old)^2) / k <= params$tol * mean(apply(X, 2, stats::var))) {
            break
          }
          if (ewa < best_ewa) {
            best_ewa <- ewa
            stale <- 0
          } else {
            stale <- stale + 1
            if (!is.null(params$max_no_improvement) &&
                stale >= params$max_no_improvement) break
          }
        }
        list(centres = centres, n_iter = ceiling(step * batch / n),
             n_steps = step, counts = counts)
      })
      a <- nearest_centre(X, fit$centres)
      centres <- fit$centres
      colnames(centres) <- colnames(X)
      list(cluster_centers_ = centres, labels_ = a$label - 1L,
           inertia_ = sum(a$distance), n_iter_ = fit$n_iter,
           n_steps_ = fit$n_steps, .counts = fit$counts, .since = 0)
    },
    extra = mini_batch_methods
  )
})

#' @rdname kmeans
#' @format NULL
#' @usage NULL
#' @export
BisectingKMeans <- list(new = function(n_clusters = 8, init = "random",
                                       n_init = 1, random_state = NULL,
                                       max_iter = 300, tol = 1e-4) {
  kmeans_estimator(
    "BisectingKMeans",
    list(n_clusters = n_clusters, init = init, n_init = n_init,
         random_state = random_state, max_iter = max_iter, tol = tol),
    fit = function(X, y, params) {
      k <- params$n_clusters
      stopifnot(is_count(k), k <= nrow(X), !is.matrix(params$init))
      labels <- rep(1L, nrow(X))
      tol <- params$tol * mean(apply(X, 2, function(v) mean((v - mean(v))^2)))
      sse <- function(rows) sum(sweep(X[rows, , drop = FALSE], 2,
                                      colMeans(X[rows, , drop = FALSE]))^2)
      with_seed(params$random_state, {
        while (max(labels) < k) {
          scores <- vapply(seq_len(max(labels)), function(c) {
            rows <- which(labels == c)
            if (length(rows) < 2) -Inf else sse(rows)
          }, 0)
          target <- which.max(scores)
          rows <- which(labels == target)
          Xc <- X[rows, , drop = FALSE]
          best <- NULL
          for (r in seq_len(params$n_init)) {
            fit <- lloyd(Xc, initial_centres(Xc, 2, params$init),
                         params$max_iter, tol)
            if (is.null(best) || fit$inertia < best$inertia) best <- fit
          }
          labels[rows[best$labels == 2]] <- max(labels) + 1L
        }
      })
      centres <- t(vapply(seq_len(k), function(c) {
        colMeans(X[labels == c, , drop = FALSE])
      }, numeric(ncol(X))))
      if (ncol(X) == 1) centres <- matrix(centres, ncol = 1)
      colnames(centres) <- colnames(X)
      a <- nearest_centre(X, centres)
      list(cluster_centers_ = centres, labels_ = labels - 1L,
           inertia_ = sum(a$distance))
    }
  )
})

#' Density-based clustering with DBSCAN
#'
#' DBSCAN as in `sklearn.cluster.DBSCAN`: core rows have at least
#' `min_samples` rows (themselves included) within `eps`, clusters grow from
#' core rows in row order, and rows reached by no cluster are noise (-1). The
#' labels are the same as scikit-learn's.
#'
#' @section Construction:
#' `DBSCAN$new(eps = 0.5, min_samples = 5, metric = "euclidean", p = NULL)`
#'
#' @section Methods:
#' `$fit(X)`, `$fit_predict(X)`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `labels_`, `core_sample_indices_` (1-based rows), `components_` (the core
#' rows), `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' db <- DBSCAN$new(eps = 0.5, min_samples = 5)$fit(iris[1:4])
#' table(db$labels_)
DBSCAN <- list(new = function(eps = 0.5, min_samples = 5,
                              metric = "euclidean", p = NULL) {
  new_estimator(
    "DBSCAN", "clusterer",
    list(eps = eps, min_samples = min_samples, metric = metric, p = p),
    fit = function(X, y, params) {
      check_positive(params$eps, "eps")
      stopifnot(is_count(params$min_samples))
      D <- pairwise_distances(X, X, params$metric,
                              if (is.null(params$p)) 2 else params$p)
      hood <- lapply(seq_len(nrow(X)), function(i) which(D[i, ] <= params$eps))
      core <- lengths(hood) >= params$min_samples
      labels <- rep(-1L, nrow(X))
      label <- 0L
      for (i in seq_len(nrow(X))) {
        if (labels[i] != -1L || !core[i]) next
        stack <- i
        while (length(stack)) {
          j <- stack[length(stack)]
          stack <- stack[-length(stack)]
          if (labels[j] == -1L) {
            labels[j] <- label
            if (core[j]) {
              nb <- hood[[j]]
              stack <- c(stack, nb[labels[nb] == -1L])
            }
          }
        }
        label <- label + 1L
      }
      list(labels_ = labels, core_sample_indices_ = which(core),
           components_ = X[core, , drop = FALSE])
    }
  )
})

#' Mean shift clustering
#'
#' Mean shift with a flat kernel, following `sklearn.cluster.MeanShift`: every
#' row starts a climb to the mean of its neighbours within `bandwidth`, centres
#' closer than `bandwidth` to a denser one are merged, and rows join the
#' nearest centre. With `bandwidth = NULL` it is estimated as
#' `sklearn.cluster.estimate_bandwidth()` does, from the 30% quantile of
#' neighbour distances.
#'
#' @section Construction:
#' `MeanShift$new(bandwidth = NULL, cluster_all = TRUE, max_iter = 300)`
#'
#' @section Methods:
#' `$fit(X)`, `$fit_predict(X)`, `$predict(X)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `cluster_centers_`, `labels_`, `bandwidth_`, `n_iter_`, `n_features_in_`
#' and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' ms <- MeanShift$new()$fit(iris[1:4])
#' table(ms$labels_, iris$Species)
MeanShift <- list(new = function(bandwidth = NULL, cluster_all = TRUE,
                                 max_iter = 300) {
  new_estimator(
    "MeanShift", "clusterer",
    list(bandwidth = bandwidth, cluster_all = cluster_all, max_iter = max_iter),
    fit = function(X, y, params) {
      h <- params$bandwidth
      if (is.null(h)) h <- estimate_bandwidth(X)
      check_positive(h, "bandwidth")
      centres <- list()
      intensity <- numeric()
      iters <- 0
      for (i in seq_len(nrow(X))) {
        m <- X[i, ]
        done <- 0
        within <- integer()
        repeat {
          d <- sqrt(colSums((t(X) - m)^2))
          within <- which(d <= h)
          if (!length(within)) break
          old <- m
          m <- colMeans(X[within, , drop = FALSE])
          if (sqrt(sum((m - old)^2)) <= 1e-3 * h || done == params$max_iter) {
            break
          }
          done <- done + 1
        }
        iters <- max(iters, done)
        if (length(within)) {
          key <- paste(format(m, digits = 17), collapse = ",")
          centres[[key]] <- m
          intensity[key] <- length(within)
        }
      }
      if (!length(centres)) {
        stop("No row was within bandwidth of any seed", call. = FALSE)
      }
      C <- do.call(rbind, centres)
      ord <- do.call(order, c(list(-intensity),
                              lapply(seq_len(ncol(C)), function(j) -C[, j])))
      C <- C[ord, , drop = FALSE]
      keep <- rep(TRUE, nrow(C))
      for (i in seq_len(nrow(C))) {
        if (!keep[i]) next
        d <- sqrt(colSums((t(C) - C[i, ])^2))
        keep[d <= h] <- FALSE
        keep[i] <- TRUE
      }
      C <- C[keep, , drop = FALSE]
      rownames(C) <- NULL
      colnames(C) <- colnames(X)
      a <- nearest_centre(X, C)
      labels <- a$label - 1L
      if (!params$cluster_all) labels[sqrt(a$distance) > h] <- -1L
      list(cluster_centers_ = C, labels_ = labels, bandwidth_ = h,
           n_iter_ = iters)
    },
    predict = function(self, X) nearest_centre(X, self$cluster_centers_)$label - 1L
  )
})

#' Estimate a mean shift bandwidth
#'
#' The mean, over rows, of the distance to the furthest of the nearest
#' `quantile` share of rows (the row itself included), as
#' `sklearn.cluster.estimate_bandwidth()` computes it.
#'
#' @param X Numeric features.
#' @param quantile Share of rows counted as neighbours, in (0, 1].
#' @return One positive number.
#' @export
#' @examples
#' estimate_bandwidth(iris[1:4])
estimate_bandwidth <- function(X, quantile = 0.3) {
  X <- features(X)
  stopifnot(is.numeric(quantile), quantile > 0, quantile <= 1)
  k <- max(1, floor(nrow(X) * quantile))
  D <- pairwise_distances(X, X)
  mean(apply(D, 1, function(d) sort(d)[k]))
}

#' Affinity propagation
#'
#' Clustering by passing responsibility and availability messages between
#' rows, following `sklearn.cluster.AffinityPropagation`. Similarities are
#' negative squared Euclidean distances and the default preference is their
#' median. scikit-learn adds tiny random noise to the similarities to break
#' ties; here the noise comes from R's generator, which changes nothing unless
#' rows tie exactly.
#'
#' @section Construction:
#' `AffinityPropagation$new(damping = 0.5, max_iter = 200,
#' convergence_iter = 15, preference = NULL, random_state = NULL)`
#'
#' @section Methods:
#' `$fit(X)`, `$fit_predict(X)`, `$predict(X)`, `$set_params(...)` and
#' `$clone()`.
#'
#' @section Fitted attributes:
#' `cluster_centers_indices_` (1-based rows), `cluster_centers_`, `labels_`,
#' `affinity_matrix_`, `n_iter_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' ap <- AffinityPropagation$new(random_state = 0)$fit(scale(mtcars))
#' ap$labels_
AffinityPropagation <- list(new = function(damping = 0.5, max_iter = 200,
                                           convergence_iter = 15,
                                           preference = NULL,
                                           random_state = NULL) {
  new_estimator(
    "AffinityPropagation", "clusterer",
    list(damping = damping, max_iter = max_iter,
         convergence_iter = convergence_iter, preference = preference,
         random_state = random_state),
    fit = function(X, y, params) {
      lam <- params$damping
      stopifnot(lam >= 0.5, lam < 1, is_count(params$max_iter),
                is_count(params$convergence_iter))
      n <- nrow(X)
      S <- -pairwise_distances(X, X, "sqeuclidean")
      affinity <- S
      pref <- if (is.null(params$preference)) stats::median(S) else
        params$preference
      diag(S) <- pref
      tiny <- .Machine$double.xmin
      S <- S + with_seed(params$random_state,
                         (.Machine$double.eps * S + tiny * 100) *
                           matrix(stats::rnorm(n * n), n))
      A <- R <- matrix(0, n, n)
      e <- matrix(0, n, params$convergence_iter)
      it <- 0
      converged <- FALSE
      for (it in seq_len(params$max_iter)) {
        AS <- A + S
        top <- max.col(AS, ties.method = "first")
        first <- AS[cbind(seq_len(n), top)]
        AS[cbind(seq_len(n), top)] <- -Inf
        second <- apply(AS, 1, max)
        Rn <- S - first
        Rn[cbind(seq_len(n), top)] <- S[cbind(seq_len(n), top)] - second
        R <- lam * R + (1 - lam) * Rn
        Rp <- pmax(R, 0)
        diag(Rp) <- diag(R)
        An <- matrix(colSums(Rp), n, n, byrow = TRUE) - Rp
        dA <- diag(An)
        An <- pmin(An, 0)
        diag(An) <- dA
        A <- lam * A + (1 - lam) * An
        E <- (diag(A) + diag(R)) > 0
        e[, (it - 1) %% params$convergence_iter + 1] <- E
        K <- sum(E)
        if (it > params$convergence_iter) {
          se <- rowSums(e)
          unconverged <- sum((se == params$convergence_iter) + (se == 0)) != n
          if ((!unconverged && K > 0) || it == params$max_iter) {
            converged <- !unconverged && K > 0
            break
          }
        }
      }
      I <- which((diag(A) + diag(R)) > 0)
      if (length(I)) {
        c <- max.col(S[, I, drop = FALSE], ties.method = "first")
        c[I] <- seq_along(I)
        for (k in seq_along(I)) {
          ii <- which(c == k)
          j <- which.max(colSums(S[ii, ii, drop = FALSE]))
          I[k] <- ii[j]
        }
        c <- max.col(S[, I, drop = FALSE], ties.method = "first")
        c[I] <- seq_along(I)
        lab <- I[c]
        centres_idx <- sort(unique(lab))
        labels <- match(lab, centres_idx) - 1L
      } else {
        warning("Affinity propagation did not converge; labels are -1",
                call. = FALSE)
        centres_idx <- integer()
        labels <- rep(-1L, n)
      }
      if (!converged && length(I)) {
        warning("Affinity propagation did not converge; increase max_iter",
                call. = FALSE)
      }
      list(cluster_centers_indices_ = centres_idx,
           cluster_centers_ = X[centres_idx, , drop = FALSE],
           labels_ = labels, affinity_matrix_ = affinity, n_iter_ = it)
    },
    predict = function(self, X) {
      if (!length(self$cluster_centers_indices_)) return(rep(-1L, nrow(X)))
      nearest_centre(X, self$cluster_centers_)$label - 1L
    }
  )
})

#' Hierarchical clustering
#'
#' Agglomerative clustering of rows, and feature agglomeration of columns,
#' following `sklearn.cluster.AgglomerativeClustering` and
#' `FeatureAgglomeration`. The merge tree comes from [stats::hclust()]
#' (`"ward"` is Ward's minimum variance method, `"ward.D2"` in R), so the
#' clusters are scikit-learn's; only the numbers given to them can differ.
#'
#' @section Construction:
#' `AgglomerativeClustering$new(n_clusters = 2, metric = "euclidean",
#' linkage = "ward", distance_threshold = NULL)`
#'
#' `FeatureAgglomeration$new(n_clusters = 2, metric = "euclidean",
#' linkage = "ward", pooling_func = mean, distance_threshold = NULL)`
#'
#' * `linkage`: `"ward"`, `"complete"`, `"average"` or `"single"`. Ward needs
#'   Euclidean distances.
#' * `metric`: `"euclidean"`, `"manhattan"`, `"cosine"` or the other metrics
#'   of [NearestNeighbors].
#' * `distance_threshold`: cut the tree at this merge height instead of at a
#'   number of clusters; set `n_clusters = NULL` with it.
#'
#' @section Methods:
#' `$fit(X)`, `$fit_predict(X)`, `$set_params(...)` and `$clone()`;
#' `FeatureAgglomeration` has `$transform(X)` (pooled features) and
#' `$fit_transform(X)` instead of `$fit_predict()`.
#'
#' @section Fitted attributes:
#' `labels_`, `n_clusters_`, `n_leaves_`, `hclust_` (the [stats::hclust()]
#' tree), `distances_` (merge heights), `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name agglomerative
#' @examples
#' hc <- AgglomerativeClustering$new(n_clusters = 3)$fit(iris[1:4])
#' table(hc$labels_, iris$Species)
NULL

agglomerate <- function(X, params) {
  linkage <- params$linkage
  method <- c(ward = "ward.D2", complete = "complete", average = "average",
              single = "single")[linkage]
  if (is.na(method)) {
    stop("linkage must be \"ward\", \"complete\", \"average\" or \"single\"",
         call. = FALSE)
  }
  if (linkage == "ward" && params$metric != "euclidean") {
    stop("Ward linkage needs metric = \"euclidean\"", call. = FALSE)
  }
  if (is.null(params$n_clusters) == is.null(params$distance_threshold)) {
    stop("Give exactly one of n_clusters and distance_threshold",
         call. = FALSE)
  }
  D <- pairwise_distances(X, X, params$metric)
  tree <- stats::hclust(stats::as.dist(D), method = unname(method))
  groups <- if (!is.null(params$n_clusters)) {
    stopifnot(is_count(params$n_clusters), params$n_clusters <= nrow(X))
    stats::cutree(tree, k = params$n_clusters)
  } else {
    stats::cutree(tree, h = params$distance_threshold)
  }
  # Number clusters by when they last merged, largest height first, as
  # scikit-learn's tree cut tends to; the partition is what matters
  labels <- match(groups, unique(groups)) - 1L
  list(labels_ = labels, n_clusters_ = length(unique(labels)),
       n_leaves_ = nrow(X), hclust_ = tree, distances_ = tree$height)
}

#' @rdname agglomerative
#' @format NULL
#' @usage NULL
#' @export
AgglomerativeClustering <- list(new = function(n_clusters = 2,
                                               metric = "euclidean",
                                               linkage = "ward",
                                               distance_threshold = NULL) {
  new_estimator(
    "AgglomerativeClustering", "clusterer",
    list(n_clusters = n_clusters, metric = metric, linkage = linkage,
         distance_threshold = distance_threshold),
    fit = function(X, y, params) agglomerate(X, params)
  )
})

#' @rdname agglomerative
#' @format NULL
#' @usage NULL
#' @export
FeatureAgglomeration <- list(new = function(n_clusters = 2,
                                            metric = "euclidean",
                                            linkage = "ward",
                                            pooling_func = mean,
                                            distance_threshold = NULL) {
  new_estimator(
    "FeatureAgglomeration", "transformer",
    list(n_clusters = n_clusters, metric = metric, linkage = linkage,
         pooling_func = pooling_func, distance_threshold = distance_threshold),
    fit = function(X, y, params) agglomerate(t(X), params),
    transform = function(self, X) {
      out <- vapply(sort(unique(self$labels_)), function(c) {
        apply(X[, self$labels_ == c, drop = FALSE], 1,
              self$params$pooling_func)
      }, numeric(nrow(X)))
      matrix(out, nrow(X))
    },
    extra = function(obj, check) {
      # every feature gets the pooled value of its cluster
      obj$inverse_transform <- function(X) {
        force(X)                       # which may fit this very object
        need_fit(obj)
        X <- transformed_rows(X, obj$n_clusters_)
        out <- X[, match(obj$labels_, sort(unique(obj$labels_))), drop = FALSE]
        colnames(out) <- obj$feature_names_in_
        out
      }
    }
  )
})

#' Spectral clustering
#'
#' Clusters the rows of a spectral embedding of an affinity graph, following
#' `sklearn.cluster.SpectralClustering` with `assign_labels = "kmeans"`: the
#' eigenvectors of the normalised graph Laplacian with the smallest
#' eigenvalues, scaled by the inverse square root of the degrees, are
#' clustered by [KMeans] with 10 starts. Eigenvectors come from a full
#' eigendecomposition, which suits up to a few thousand rows.
#'
#' @section Construction:
#' `SpectralClustering$new(n_clusters = 8, affinity = "rbf", gamma = 1,
#' n_neighbors = 10, n_init = 10, random_state = NULL)`
#'
#' * `affinity`: `"rbf"` (\eqn{\exp(-\gamma||x - x'||^2)}),
#'   `"nearest_neighbors"` (a symmetrised k-nearest-neighbour graph) or
#'   `"precomputed"` (X is the affinity matrix).
#'
#' @section Methods:
#' `$fit(X)`, `$fit_predict(X)`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `labels_`, `affinity_matrix_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' sc <- SpectralClustering$new(n_clusters = 3, random_state = 0)
#' table(sc$fit_predict(iris[1:4]), iris$Species)
SpectralClustering <- list(new = function(n_clusters = 8, affinity = "rbf",
                                          gamma = 1, n_neighbors = 10,
                                          n_init = 10, random_state = NULL) {
  new_estimator(
    "SpectralClustering", "clusterer",
    list(n_clusters = n_clusters, affinity = affinity, gamma = gamma,
         n_neighbors = n_neighbors, n_init = n_init,
         random_state = random_state),
    fit = function(X, y, params) {
      k <- params$n_clusters
      stopifnot(is_count(k), k <= nrow(X))
      W <- switch(params$affinity,
        rbf = exp(-params$gamma * pairwise_distances(X, X, "sqeuclidean")),
        nearest_neighbors = {
          nn <- nearest(pairwise_distances(X, X), params$n_neighbors)
          G <- matrix(0, nrow(X), nrow(X))
          G[cbind(rep(seq_len(nrow(X)), params$n_neighbors),
                  as.vector(nn$index))] <- 1
          0.5 * (G + t(G))
        },
        precomputed = X,
        stop("affinity must be \"rbf\", \"nearest_neighbors\" or ",
             "\"precomputed\"", call. = FALSE))
      A <- W
      diag(A) <- 0
      deg <- rowSums(A)
      s <- ifelse(deg > 0, 1 / sqrt(deg), 0)
      L <- -A * outer(s, s)
      diag(L) <- ifelse(deg > 0, 1, 0)
      e <- eigen(L, symmetric = TRUE)
      take <- order(e$values)[seq_len(k)]
      maps <- e$vectors[, take, drop = FALSE] * s
      maps <- maps[, seq_len(k), drop = FALSE]
      flip <- sign(maps[cbind(apply(abs(maps), 2, which.max), seq_len(k))])
      maps <- sweep(maps, 2, flip, "*")
      colnames(maps) <- paste0("e", seq_len(k))
      km <- KMeans$new(n_clusters = k, n_init = params$n_init, init = "random",
                       random_state = params$random_state)$fit(maps)
      list(labels_ = km$labels_, affinity_matrix_ = W, embedding_ = maps)
    }
  )
})
