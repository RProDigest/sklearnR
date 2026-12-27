# Manifold learning (sklearn.manifold): shared helpers, Isomap, locally linear
# embedding and spectral embedding. MDS, ClassicalMDS, TSNE and
# trustworthiness() live in manifold_mds.R and manifold_tsne.R.

# Helpers ---------------------------------------------------------------------

mf_metrics <- c("minkowski", "euclidean", "manhattan", "chebyshev", "cosine",
                "sqeuclidean")

mf_check_metric <- function(metric, p = 2, precomputed = TRUE) {
  allowed <- c(mf_metrics, if (precomputed) "precomputed")
  if (!is.character(metric) || length(metric) != 1 || !metric %in% allowed) {
    stop("metric must be one of ", paste0("\"", allowed, "\"", collapse = ", "),
         call. = FALSE)
  }
  if (!is.numeric(p) || length(p) != 1 || !is.finite(p) || p < 1) {
    stop("p must be a number of at least 1", call. = FALSE)
  }
}

# Distances between the rows of A and B; the distance from a row to itself is
# exactly zero, as in scikit-learn
mf_distances <- function(A, B = NULL, metric = "euclidean", p = 2) {
  if (is.null(B)) {
    D <- pairwise_distances(A, A, metric, p)
    diag(D) <- 0
    return(D)
  }
  pairwise_distances(A, B, metric, p)
}

# A square matrix of dissimilarities given by the user
mf_square <- function(X, what = "precomputed distance matrix") {
  if (nrow(X) != ncol(X)) stop("A ", what, " must be square", call. = FALSE)
  if (any(X < 0)) stop("A ", what, " cannot hold negative values",
                       call. = FALSE)
  unname(X)
}

# scikit-learn's check_symmetric: allclose(X, t(X), atol = 1e-10)
mf_is_symmetric <- function(X) all(abs(X - t(X)) <= 1e-10 + 1e-5 * abs(t(X)))

mf_check_symmetric <- function(X, what = "dissimilarity matrix") {
  if (!mf_is_symmetric(X)) stop("The ", what, " must be symmetric",
                                call. = FALSE)
  X
}

mf_check_count <- function(x, name, most = Inf) {
  if (!is_count(x) || x > most) {
    stop(name, " must be a whole number from 1",
         if (is.finite(most)) paste(" to", most), call. = FALSE)
  }
}

# Each column signed so that its entry of largest absolute value is positive
# (scikit-learn's svd_flip on u)
mf_flip_columns <- function(U) {
  top <- max.col(t(abs(U)), ties.method = "first")
  s <- sign(U[cbind(top, seq_len(ncol(U)))])
  s[s == 0] <- 1
  sweep(U, 2, s, "*")
}

# Eigenvectors of a symmetric matrix for its smallest eigenvalues, ascending
mf_smallest <- function(M, k, skip = 0) {
  e <- eigen(M, symmetric = TRUE)
  n <- nrow(M)
  take <- n - skip - seq_len(k) + 1
  list(values = e$values[take], vectors = e$vectors[, take, drop = FALSE])
}

# Kernel PCA of a precomputed kernel, as sklearn.decomposition.KernelPCA with
# a dense solver: centre, keep the k largest eigenpairs, zero tiny or slightly
# negative eigenvalues, sign each eigenvector
mf_kernel_pca <- function(K, k) {
  rows <- colMeans(K)
  all <- mean(rows)
  Kc <- sweep(sweep(K, 2, rows), 1, rowMeans(K)) + all
  k <- min(k, nrow(K))
  e <- eigen((Kc + t(Kc)) / 2, symmetric = TRUE)
  values <- e$values[seq_len(k)]
  vectors <- e$vectors[, seq_len(k), drop = FALSE]
  top <- max(values)
  if (top < 0) stop("All kernel eigenvalues are negative", call. = FALSE)
  low <- min(values)
  if (low < -1e-5 * top && low < -1e-10) {
    stop("The kernel has significant negative eigenvalues among those kept; ",
         "choose fewer components", call. = FALSE)
  }
  values[values < 0 | values < 1e-12 * top] <- 0
  list(eigenvalues_ = values, eigenvectors_ = mf_flip_columns(vectors),
       K_fit_rows_ = rows, K_fit_all_ = all)
}

mf_kernel_pca_transform <- function(kpca, K) {
  Kc <- sweep(K, 2, kpca$K_fit_rows_) - rowMeans(K) + kpca$K_fit_all_
  keep <- kpca$eigenvalues_ > 0
  scaled <- kpca$eigenvectors_ * 0
  scaled[, keep] <- sweep(kpca$eigenvectors_[, keep, drop = FALSE], 2,
                          sqrt(kpca$eigenvalues_[keep]), "/")
  Kc %*% scaled
}

# Connected components of an undirected graph given as a logical adjacency
# matrix, numbered from 1 in order of each component's first row
mf_components <- function(A) {
  n <- nrow(A)
  label <- integer(n)
  current <- 0L
  for (start in seq_len(n)) {
    if (label[start]) next
    current <- current + 1L
    frontier <- start
    label[start] <- current
    while (length(frontier)) {
      reached <- which(colSums(A[frontier, , drop = FALSE]) > 0 & !label)
      label[reached] <- current
      frontier <- reached
    }
  }
  label
}

# All shortest path lengths in a weighted undirected graph (Inf = no edge)
mf_shortest_paths <- function(G) {
  diag(G) <- 0
  for (k in seq_len(nrow(G))) {
    G <- pmin(G, outer(G[, k], G[k, ], "+"))
  }
  G
}

mf_embedding_names <- function(E, prefix) {
  E <- unname(as.matrix(E))
  colnames(E) <- paste0(prefix, seq_len(ncol(E)))
  E
}

mf_eigen_solver <- function(value, allowed) {
  if (!(is.null(value) && "NULL" %in% allowed) &&
      !(is.character(value) && length(value) == 1 && value %in% allowed)) {
    stop("eigen_solver must be ",
         paste0(ifelse(allowed == "NULL", "NULL", paste0("\"", allowed, "\"")),
                collapse = ", "), call. = FALSE)
  }
}

# Isomap ----------------------------------------------------------------------

#' Isomap embedding
#'
#' Non-linear dimensionality reduction by isometric mapping, following
#' `sklearn.manifold.Isomap`: a neighbour graph is built, geodesic distances
#' are the shortest paths through it, and kernel PCA of
#' \eqn{-\frac12 D^2} gives the embedding. Distances are computed by brute
#' force, shortest paths by the Floyd-Warshall algorithm, and the kernel is
#' decomposed with a full (dense) eigendecomposition, which suits up to a few
#' thousand rows. When the neighbour graph falls apart, the closest pair of
#' rows between every two pieces is joined with a warning, as in
#' scikit-learn.
#'
#' @section Construction:
#' `Isomap$new(n_neighbors = 5, radius = NULL, n_components = 2,
#' eigen_solver = "auto", path_method = "auto", metric = "minkowski", p = 2)`
#'
#' * `n_neighbors` or `radius` (give exactly one; set the other to `NULL`):
#'   each row is joined to its `n_neighbors` nearest rows, or to every row
#'   within `radius`.
#' * `eigen_solver`: `"auto"`, `"dense"` or `"arpack"`. Every value uses a
#'   dense eigendecomposition; scikit-learn's `"arpack"` (chosen by `"auto"`
#'   above 200 rows) converges to the same components.
#' * `path_method`: `"auto"`, `"FW"` or `"D"`; every value gives the exact
#'   shortest paths (computed by Floyd-Warshall).
#' * `metric`: `"minkowski"` (with power `p`), `"euclidean"`, `"manhattan"`,
#'   `"chebyshev"`, `"cosine"`, `"sqeuclidean"` or `"precomputed"` (X is a
#'   square distance matrix, and `$transform()` takes distances from new rows
#'   to the training rows).
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)` (places new rows by linking them into the
#' geodesic graph of the training rows), `$fit_transform(X)`,
#' `$reconstruction_error()`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `embedding_`, `dist_matrix_` (geodesic distances between training rows),
#' `kernel_pca_` (a list with `eigenvalues_` and `eigenvectors_` of the
#' centred kernel, as scikit-learn's KernelPCA stores them, and the centring
#' terms `K_fit_rows_` and `K_fit_all_`), `nbrs_` (a
#' fitted [NearestNeighbors] on the training rows; `NULL` for a precomputed
#' metric), `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' cars <- scale(mtcars)
#' iso <- Isomap$new(n_neighbors = 6)$fit(cars[-(1:3), ])
#' head(iso$embedding_)
#' iso$reconstruction_error()
#' iso$transform(cars[1:3, ])
Isomap <- list(new = function(n_neighbors = 5, radius = NULL, n_components = 2,
                              eigen_solver = "auto", path_method = "auto",
                              metric = "minkowski", p = 2) {
  new_estimator(
    "Isomap", "transformer",
    list(n_neighbors = n_neighbors, radius = radius,
         n_components = n_components, eigen_solver = eigen_solver,
         path_method = path_method, metric = metric, p = p),
    fit = function(X, y, params) {
      mf_check_metric(params$metric, params$p)
      mf_eigen_solver(params$eigen_solver, c("auto", "dense", "arpack"))
      if (!(is.character(params$path_method) &&
            length(params$path_method) == 1 &&
            params$path_method %in% c("auto", "FW", "D"))) {
        stop("path_method must be \"auto\", \"FW\" or \"D\"", call. = FALSE)
      }
      k <- params$n_neighbors
      r <- params$radius
      if (!is.null(k) && !is.null(r)) {
        stop("Give n_neighbors or radius, not both (set the other to NULL)",
             call. = FALSE)
      }
      if (is.null(k) && is.null(r)) {
        stop("Give n_neighbors or radius", call. = FALSE)
      }
      n <- nrow(X)
      mf_check_count(params$n_components, "n_components", n)
      pre <- identical(params$metric, "precomputed")
      D <- if (pre) mf_square(X) else
        mf_distances(X, NULL, params$metric, params$p)
      away <- D
      diag(away) <- Inf
      G <- matrix(Inf, n, n)
      if (!is.null(k)) {
        mf_check_count(k, "n_neighbors", n - 1)
        nn <- nearest(away, k)
        G[cbind(rep(seq_len(n), k), as.vector(nn$index))] <- nn$distance
      } else {
        if (!is.numeric(r) || length(r) != 1 || !is.finite(r) || r < 0) {
          stop("radius must be a non-negative number", call. = FALSE)
        }
        G[away <= r] <- away[away <= r]
      }
      G <- pmin(G, t(G))
      label <- mf_components(is.finite(G))
      if (max(label) > 1) {
        warning("The neighbour graph has ", max(label), " connected ",
                "components; joining them at their closest rows. Use more ",
                "neighbours to avoid this.", call. = FALSE)
        for (i in seq_len(max(label))) {
          for (j in seq_len(i - 1)) {
            a <- which(label == i)
            b <- which(label == j)
            Dij <- D[a, b, drop = FALSE]
            first <- which(t(Dij) == min(Dij))[1] - 1  # row-major order
            ia <- a[first %/% length(b) + 1]
            jb <- b[first %% length(b) + 1]
            G[ia, jb] <- G[jb, ia] <- D[ia, jb]
          }
        }
      }
      geodesic <- mf_shortest_paths(G)
      kpca <- mf_kernel_pca(-0.5 * geodesic^2, params$n_components)
      embedding <- sweep(kpca$eigenvectors_, 2, sqrt(kpca$eigenvalues_), "*")
      nbrs <- NULL
      if (!pre) {
        nbrs <- NearestNeighbors$new(
          n_neighbors = if (is.null(k)) 5 else k,
          radius = if (is.null(r)) 1 else r, p = params$p,
          metric = params$metric)$fit(X)
      }
      list(embedding_ = mf_embedding_names(embedding, "isomap"),
           dist_matrix_ = geodesic,
           kernel_pca_ = kpca,
           nbrs_ = nbrs)
    },
    transform = function(self, X) {
      D <- if (is.null(self$nbrs_)) X else neighbour_distances(self$nbrs_, X)
      k <- self$params$n_neighbors
      geo <- self$dist_matrix_
      GX <- t(vapply(seq_len(nrow(D)), function(i) {
        if (!is.null(k)) {
          near <- order(D[i, ], seq_len(ncol(D)))[seq_len(k)]
        } else {
          near <- which(D[i, ] <= self$params$radius)
          if (!length(near)) {
            stop("Row ", i, " has no training row within radius",
                 call. = FALSE)
          }
        }
        apply(geo[near, , drop = FALSE] + D[i, near], 2, min)
      }, numeric(ncol(geo))))
      if (ncol(geo) == 1) GX <- t(GX)
      out <- mf_kernel_pca_transform(self$kernel_pca_, -0.5 * GX^2)
      mf_embedding_names(out, "isomap")
    },
    extra = function(obj, check) {
      obj$reconstruction_error <- function() {
        if (is.null(obj$embedding_)) stop("Call fit first", call. = FALSE)
        K <- -0.5 * obj$dist_matrix_^2
        Kc <- sweep(sweep(K, 2, colMeans(K)), 1, rowMeans(K)) + mean(K)
        sqrt(sum(Kc^2) - sum(obj$kernel_pca_$eigenvalues_^2)) / nrow(K)
      }
    }
  )
})

# Locally linear embedding ----------------------------------------------------

# Weights that rebuild each row of X from its neighbours (rows of Y)
mf_barycenter <- function(X, Y, index, reg) {
  k <- ncol(index)
  t(vapply(seq_len(nrow(X)), function(i) {
    C <- sweep(Y[index[i, ], , drop = FALSE], 2, X[i, ])
    G <- tcrossprod(C)
    trace <- sum(diag(G))
    diag(G) <- diag(G) + if (trace > 0) reg * trace else reg
    w <- solve(G, rep(1, k))
    w / sum(w)
  }, numeric(k))) |> matrix(nrow(X), k)
}

# Indices of each training row's k nearest other rows (ties by row order)
mf_neighbours_of_rows <- function(X, k) {
  D <- mf_distances(X)
  diag(D) <- -Inf          # each row comes first, then is dropped
  nearest(D, k + 1)$index[, -1, drop = FALSE]
}

# The local tangent basis of a neighbourhood: its top left singular vectors
mf_local_basis <- function(Gi, d) {
  if (nrow(Gi) > ncol(Gi)) {
    svd(Gi, nu = d, nv = 0)$u
  } else {
    eigen(tcrossprod(Gi), symmetric = TRUE)$vectors[, seq_len(d), drop = FALSE]
  }
}

mf_lle_matrix <- function(X, k, d, params) {
  N <- nrow(X)
  nb <- mf_neighbours_of_rows(X, k)
  M <- matrix(0, N, N)
  method <- params$method
  if (method == "standard") {
    W <- matrix(0, N, N)
    W[cbind(rep(seq_len(N), k), as.vector(nb))] <-
      mf_barycenter(X, X, nb, params$reg)
    M <- crossprod(W) - W - t(W)
    diag(M) <- diag(M) + 1
  } else if (method == "hessian") {
    dp <- d * (d + 1) / 2
    if (k <= d + dp) {
      stop("method = \"hessian\" needs n_neighbors greater than ",
           "n_components * (n_components + 3) / 2", call. = FALSE)
    }
    for (i in seq_len(N)) {
      Gi <- sweep(X[nb[i, ], , drop = FALSE], 2, colMeans(X[nb[i, ], ,
                                                              drop = FALSE]))
      U <- mf_local_basis(Gi, d)
      Yi <- matrix(1, k, 1 + d + dp)
      Yi[, 1 + seq_len(d)] <- U
      j <- 1 + d
      for (a in seq_len(d)) {
        cols <- a:d
        Yi[, j + seq_along(cols)] <- U[, a] * U[, cols, drop = FALSE]
        j <- j + length(cols)
      }
      q <- qr(Yi)
      if (q$rank < ncol(Yi) || any(q$pivot != seq_len(ncol(Yi)))) {
        stop("A neighbourhood is degenerate for method = \"hessian\"; ",
             "use more neighbours", call. = FALSE)
      }
      w <- qr.Q(q, complete = TRUE)[, -seq_len(d + 1), drop = FALSE]
      S <- colSums(w)
      S[abs(S) < params$hessian_tol] <- 1
      w <- sweep(w, 2, S, "/")
      M[nb[i, ], nb[i, ]] <- M[nb[i, ], nb[i, ]] + tcrossprod(w)
    }
  } else if (method == "modified") {
    if (k < d) {
      stop("method = \"modified\" needs n_neighbors of at least n_components",
           call. = FALSE)
    }
    nev <- min(ncol(X), k)
    V <- vector("list", N)
    evals <- matrix(0, N, nev)
    for (i in seq_len(N)) {
      Xn <- sweep(X[nb[i, ], , drop = FALSE], 2, X[i, ])
      if (k > ncol(X)) {
        s <- svd(Xn, nu = k, nv = 0)
        V[[i]] <- s$u
        evals[i, ] <- s$d[seq_len(nev)]^2
      } else {
        e <- eigen(tcrossprod(Xn), symmetric = TRUE)
        V[[i]] <- e$vectors
        evals[i, ] <- e$values
      }
    }
    reg <- 1e-3 * rowSums(evals)
    w_reg <- t(vapply(seq_len(N), function(i) {
      tmp <- colSums(V[[i]])
      tmp[seq_len(nev)] <- tmp[seq_len(nev)] / (evals[i, ] + reg[i])
      if (k > nev) tmp[-seq_len(nev)] <- tmp[-seq_len(nev)] / reg[i]
      w <- drop(V[[i]] %*% tmp)
      w / sum(w)
    }, numeric(k))) |> matrix(N, k)
    rho <- rowSums(evals[, -seq_len(d), drop = FALSE]) /
      rowSums(evals[, seq_len(d), drop = FALSE])
    eta <- stats::median(rho)
    cum <- t(apply(evals, 1, cumsum)) |> matrix(N, nev)
    s_range <- vapply(seq_len(N), function(i) {
      ratio <- cum[i, nev] / cum[i, -nev] - 1
      sum(rev(ratio) < eta)
    }, 0) + k - nev
    for (i in seq_len(N)) {
      s <- s_range[i]
      Vi <- V[[i]][, (k - s + 1):k, drop = FALSE]
      sums <- colSums(Vi)
      alpha <- sqrt(sum(sums^2)) / sqrt(s)
      h <- alpha - sums
      norm_h <- sqrt(sum(h^2))
      h <- if (norm_h < params$modified_tol) h * 0 else h / norm_h
      Wi <- Vi - 2 * tcrossprod(Vi %*% h, h) + (1 - alpha) * w_reg[i, ]
      idx <- nb[i, ]
      M[idx, idx] <- M[idx, idx] + tcrossprod(Wi)
      row_sums <- rowSums(Wi)
      M[i, idx] <- M[i, idx] - row_sums
      M[idx, i] <- M[idx, i] - row_sums
      M[i, i] <- M[i, i] + s
    }
  } else {
    for (i in seq_len(N)) {
      Xi <- X[nb[i, ], , drop = FALSE]
      Xi <- sweep(Xi, 2, colMeans(Xi))
      Gi <- cbind(1 / sqrt(k), mf_local_basis(Xi, d))
      idx <- nb[i, ]
      M[idx, idx] <- M[idx, idx] - tcrossprod(Gi)
      diag(M)[idx] <- diag(M)[idx] + 1
    }
  }
  M
}

#' Locally linear embedding
#'
#' Embeds rows so that each stays the same combination of its neighbours,
#' following `sklearn.manifold.LocallyLinearEmbedding`. Four methods are
#' available: `"standard"` LLE, Hessian eigenmapping (`"hessian"`), modified
#' LLE with several weight vectors per neighbourhood (`"modified"`) and local
#' tangent space alignment (`"ltsa"`). Neighbours are found by brute-force
#' Euclidean distance, and the embedding is the bottom of the spectrum of the
#' alignment matrix, computed by a full (dense) eigendecomposition, which
#' suits up to a few thousand rows. As in scikit-learn, the sign of each
#' embedding coordinate is arbitrary.
#'
#' @section Construction:
#' `LocallyLinearEmbedding$new(n_neighbors = 5, n_components = 2,
#' reg = 0.001, eigen_solver = "auto", method = "standard",
#' hessian_tol = 1e-4, modified_tol = 1e-12)`
#'
#' * `reg`: regularisation of the local Gram matrices, relative to their
#'   trace.
#' * `eigen_solver`: `"auto"`, `"dense"` or `"arpack"`. Every value uses a
#'   dense eigendecomposition; scikit-learn's `"arpack"` (chosen by `"auto"`
#'   above 200 rows) finds the same null space up to its tolerance.
#' * `hessian_tol`, `modified_tol`: tolerances of the Hessian and modified
#'   methods. Hessian eigenmapping needs `n_neighbors` greater than
#'   `n_components * (n_components + 3) / 2`.
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)` (rebuilds new rows from their training
#' neighbours with barycentre weights, as scikit-learn does for every
#' method), `$fit_transform(X)`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `embedding_`, `reconstruction_error_` (sum of the eigenvalues kept),
#' `nbrs_` (a fitted [NearestNeighbors]), `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' lle <- LocallyLinearEmbedding$new(n_neighbors = 12)$fit(scale(mtcars))
#' head(lle$embedding_)
#' lle$reconstruction_error_
#' ltsa <- LocallyLinearEmbedding$new(n_neighbors = 12, method = "ltsa")
#' head(ltsa$fit_transform(scale(mtcars)))
LocallyLinearEmbedding <- list(new = function(n_neighbors = 5,
                                              n_components = 2, reg = 0.001,
                                              eigen_solver = "auto",
                                              method = "standard",
                                              hessian_tol = 1e-4,
                                              modified_tol = 1e-12) {
  new_estimator(
    "LocallyLinearEmbedding", "transformer",
    list(n_neighbors = n_neighbors, n_components = n_components, reg = reg,
         eigen_solver = eigen_solver, method = method,
         hessian_tol = hessian_tol, modified_tol = modified_tol),
    fit = function(X, y, params) {
      mf_eigen_solver(params$eigen_solver, c("auto", "dense", "arpack"))
      if (!(is.character(params$method) && length(params$method) == 1 &&
            params$method %in% c("standard", "hessian", "modified", "ltsa"))) {
        stop("method must be \"standard\", \"hessian\", \"modified\" or ",
             "\"ltsa\"", call. = FALSE)
      }
      for (name in c("reg", "hessian_tol", "modified_tol")) {
        v <- params[[name]]
        if (!is.numeric(v) || length(v) != 1 || !is.finite(v) || v < 0) {
          stop(name, " must be a non-negative number", call. = FALSE)
        }
      }
      k <- params$n_neighbors
      d <- params$n_components
      mf_check_count(k, "n_neighbors")
      mf_check_count(d, "n_components")
      if (d > ncol(X)) {
        stop("n_components cannot exceed the number of features",
             call. = FALSE)
      }
      if (k >= nrow(X)) {
        stop("n_neighbors must be less than the number of rows",
             call. = FALSE)
      }
      M <- mf_lle_matrix(X, k, d, params)
      bottom <- mf_smallest((M + t(M)) / 2, d, skip = 1)
      o <- order(abs(bottom$values))
      list(embedding_ = mf_embedding_names(bottom$vectors[, o, drop = FALSE],
                                           "lle"),
           reconstruction_error_ = sum(bottom$values),
           nbrs_ = NearestNeighbors$new(n_neighbors = k)$fit(X))
    },
    transform = function(self, X) {
      Y <- self$nbrs_$fit_X_
      k <- self$params$n_neighbors
      index <- nearest(pairwise_distances(X, Y), k)$index
      w <- mf_barycenter(X, Y, index, self$params$reg)
      out <- t(vapply(seq_len(nrow(X)), function(i) {
        drop(w[i, ] %*% self$embedding_[index[i, ], , drop = FALSE])
      }, numeric(ncol(self$embedding_))))
      if (ncol(self$embedding_) == 1) out <- t(out)
      mf_embedding_names(out, "lle")
    }
  )
})

# Spectral embedding ----------------------------------------------------------

#' Spectral embedding
#'
#' Laplacian eigenmaps, following `sklearn.manifold.SpectralEmbedding`: the
#' rows are placed by the eigenvectors of the normalised graph Laplacian of
#' an affinity matrix with the smallest eigenvalues (after the trivial one),
#' scaled by the inverse square root of the degrees. Eigenvectors come from a
#' full (dense) eigendecomposition, which suits up to a few thousand rows, and
#' each is signed so that its entry of largest absolute value is positive, as
#' in scikit-learn.
#'
#' @section Construction:
#' `SpectralEmbedding$new(n_components = 2, affinity = "nearest_neighbors",
#' gamma = NULL, eigen_solver = NULL, n_neighbors = NULL)`
#'
#' * `affinity`: `"nearest_neighbors"` (a symmetrised graph joining each row
#'   to its `n_neighbors` nearest rows, itself included; `NULL` takes
#'   `max(floor(n / 10), 1)`), `"rbf"` (\eqn{\exp(-\gamma||x - x'||^2)},
#'   `gamma = NULL` meaning one over the number of features), `"precomputed"`
#'   (X is the affinity matrix), `"precomputed_nearest_neighbors"` (X is a
#'   distance matrix, turned into a nearest-neighbour graph) or a function
#'   of X returning an affinity matrix.
#' * `eigen_solver`: `NULL`, `"arpack"` or `"lobpcg"`; every value uses a
#'   dense eigendecomposition, which gives scikit-learn's ARPACK result
#'   (`"amg"` is not available).
#'
#' @section Methods:
#' `$fit(X)`, `$fit_transform(X)`, `$set_params(...)` and `$clone()`. As in
#' scikit-learn there is no `$transform()` for new rows.
#'
#' @section Fitted attributes:
#' `embedding_`, `affinity_matrix_`, `n_neighbors_` (nearest-neighbour
#' affinity), `gamma_` (rbf affinity), `n_features_in_` and
#' `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' se <- SpectralEmbedding$new(n_neighbors = 6)
#' head(se$fit_transform(scale(mtcars)))
SpectralEmbedding <- list(new = function(n_components = 2,
                                         affinity = "nearest_neighbors",
                                         gamma = NULL, eigen_solver = NULL,
                                         n_neighbors = NULL) {
  new_estimator(
    "SpectralEmbedding", "unsupervised",
    list(n_components = n_components, affinity = affinity, gamma = gamma,
         eigen_solver = eigen_solver, n_neighbors = n_neighbors),
    fit = function(X, y, params) {
      mf_eigen_solver(params$eigen_solver, c("NULL", "arpack", "lobpcg"))
      n <- nrow(X)
      if (n < 2) stop("SpectralEmbedding needs at least two rows",
                      call. = FALSE)
      d <- params$n_components
      mf_check_count(d, "n_components", n - 1)
      out <- list()
      knn_graph <- function(D) {
        k <- params$n_neighbors
        if (is.null(k)) k <- max(floor(n / 10), 1)
        mf_check_count(k, "n_neighbors", n)
        idx <- nearest(D, k)$index
        A <- matrix(0, n, n)
        A[cbind(rep(seq_len(n), k), as.vector(idx))] <- 1
        list(A = 0.5 * (A + t(A)), k = k)
      }
      aff <- params$affinity
      if (is.function(aff)) {
        W <- as.matrix(aff(X))
      } else if (!(is.character(aff) && length(aff) == 1)) {
        stop("affinity must be a string or a function", call. = FALSE)
      } else if (aff == "nearest_neighbors") {
        g <- knn_graph(mf_distances(X))
        W <- g$A
        out$n_neighbors_ <- g$k
      } else if (aff == "precomputed_nearest_neighbors") {
        W <- knn_graph(mf_square(X))$A
      } else if (aff == "rbf") {
        gamma <- params$gamma
        if (is.null(gamma)) gamma <- 1 / ncol(X)
        if (!is.numeric(gamma) || length(gamma) != 1 || gamma < 0) {
          stop("gamma must be NULL or a non-negative number", call. = FALSE)
        }
        W <- exp(-gamma * mf_distances(X, NULL, "sqeuclidean"))
        out$gamma_ <- gamma
      } else if (aff == "precomputed") {
        W <- unname(X)
      } else {
        stop("affinity must be \"nearest_neighbors\", \"rbf\", ",
             "\"precomputed\", \"precomputed_nearest_neighbors\" or a ",
             "function", call. = FALSE)
      }
      if (!is.numeric(W) || !identical(dim(W), c(n, n)) ||
          any(!is.finite(W))) {
        stop("The affinity matrix must be a finite square matrix with one ",
             "row per sample", call. = FALSE)
      }
      if (!mf_is_symmetric(W)) {
        warning("The affinity matrix is not symmetric; using (W + t(W)) / 2",
                call. = FALSE)
        W <- 0.5 * (W + t(W))
      }
      A <- W
      diag(A) <- 0
      if (length(unique(mf_components(A != 0))) > 1) {
        warning("The affinity graph is not fully connected; the spectral ",
                "embedding may not work as expected", call. = FALSE)
      }
      deg <- sqrt(colSums(A))
      deg[deg == 0] <- 1
      L <- -A / outer(deg, deg)
      diag(L) <- 1
      bottom <- mf_smallest(L, d + 1)
      maps <- bottom$vectors / deg
      top <- max.col(t(abs(maps)), ties.method = "first")
      maps <- sweep(maps, 2, sign(maps[cbind(top, seq_len(d + 1))]), "*")
      c(list(embedding_ = mf_embedding_names(maps[, -1, drop = FALSE],
                                             "spectral"),
             affinity_matrix_ = W), out)
    },
    extra = function(obj, check) {
      obj$fit_transform <- function(X, y = NULL) obj$fit(X)$embedding_
    }
  )
})
