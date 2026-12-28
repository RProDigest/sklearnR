#' Nearest-neighbour graphs as transformers
#'
#' Follow `sklearn.neighbors.KNeighborsTransformer` and
#' `RadiusNeighborsTransformer`: `$transform(X)` gives a sparse matrix with one
#' row per row of `X` and one column per training row, holding the distance
#' (`mode = "distance"`) or a 1 (`mode = "connectivity"`) for each neighbour.
#' They let a pipeline compute neighbours once and pass them to an estimator
#' that takes a precomputed graph.
#'
#' As in scikit-learn, each row counts as its own neighbour, so with
#' `mode = "distance"` the k-neighbours graph holds `n_neighbors + 1` entries
#' per row (the extra one is the zero distance of a training row to itself).
#'
#' The result is a `dgCMatrix` from the 'Matrix' package, which must be
#' installed. Zero distances are stored, so `Matrix::summary()` lists every
#' neighbour.
#'
#' @section Construction:
#' `KNeighborsTransformer$new(mode = "distance", n_neighbors = 5,
#' metric = "minkowski", p = 2, n_jobs = NULL)`
#'
#' `RadiusNeighborsTransformer$new(mode = "distance", radius = 1,
#' metric = "minkowski", p = 2, n_jobs = NULL)`
#'
#' `metric` is one of the metrics of [KNeighborsClassifier]. `n_jobs` is
#' accepted for compatibility; distances are computed in one process.
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$kneighbors()`,
#' `$radius_neighbors()`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `n_samples_fit_`, `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @name neighbors_transformers
#' @examples
#' if (requireNamespace("Matrix", quietly = TRUE)) {
#'   g <- KNeighborsTransformer$new(n_neighbors = 2)$fit_transform(iris[1:6, 1:4])
#'   g
#'   RadiusNeighborsTransformer$new(radius = 0.3)$fit_transform(iris[1:6, 1:4])
#' }
NULL

need_matrix <- function() {
  if (!requireNamespace("Matrix", quietly = TRUE)) {
    stop("This needs the 'Matrix' package: install.packages(\"Matrix\")",
         call. = FALSE)
  }
}

# A sparse graph from neighbour lists, keeping stored zeros
neighbour_graph <- function(rows, cols, values, n_rows, n_cols) {
  need_matrix()
  m <- Matrix::sparseMatrix(i = rows, j = cols, x = values,
                            dims = c(n_rows, n_cols), repr = "C")
  methods::as(m, "generalMatrix")
}

check_mode <- function(mode) {
  if (!identical(mode, "distance") && !identical(mode, "connectivity")) {
    stop("mode must be \"distance\" or \"connectivity\"", call. = FALSE)
  }
}

#' @rdname neighbors_transformers
#' @format NULL
#' @usage NULL
#' @export
KNeighborsTransformer <- list(new = function(mode = "distance",
                                             n_neighbors = 5,
                                             metric = "minkowski", p = 2,
                                             n_jobs = NULL) {
  new_estimator(
    "KNeighborsTransformer", "transformer",
    list(mode = mode, n_neighbors = n_neighbors, metric = metric, p = p,
         n_jobs = n_jobs),
    fit = function(X, y, params) {
      check_mode(params$mode)
      stopifnot(is_count(params$n_neighbors))
      store_training(X, NULL, params)
    },
    transform = function(self, X) {
      k <- self$params$n_neighbors + (self$params$mode == "distance")
      if (k > self$n_samples_fit_) {
        stop("n_neighbors must be below the number of training rows",
             call. = FALSE)
      }
      nn <- nearest(neighbour_distances(self, X), k)
      values <- if (self$params$mode == "distance") as.vector(t(nn$distance))
        else rep(1, nrow(X) * k)
      neighbour_graph(rep(seq_len(nrow(X)), each = k), as.vector(t(nn$index)),
                      values, nrow(X), self$n_samples_fit_)
    },
    extra = knn_extra
  )
})

#' @rdname neighbors_transformers
#' @format NULL
#' @usage NULL
#' @export
RadiusNeighborsTransformer <- list(new = function(mode = "distance",
                                                  radius = 1,
                                                  metric = "minkowski", p = 2,
                                                  n_jobs = NULL) {
  new_estimator(
    "RadiusNeighborsTransformer", "transformer",
    list(mode = mode, radius = radius, metric = metric, p = p,
         n_jobs = n_jobs),
    fit = function(X, y, params) {
      check_mode(params$mode)
      check_positive(params$radius, "radius", zero = TRUE)
      store_training(X, NULL, params)
    },
    transform = function(self, X) {
      D <- neighbour_distances(self, X)
      hit <- which(D <= self$params$radius, arr.ind = TRUE)
      hit <- hit[order(hit[, 1], D[hit], hit[, 2]), , drop = FALSE]
      values <- if (self$params$mode == "distance") D[hit] else
        rep(1, nrow(hit))
      neighbour_graph(hit[, 1], hit[, 2], values, nrow(X),
                      self$n_samples_fit_)
    },
    extra = knn_extra
  )
})

#' Neighbourhood components analysis
#'
#' Learns a linear map that makes nearest-neighbour classification work well,
#' following `sklearn.neighbors.NeighborhoodComponentsAnalysis`: it maximises
#' the expected number of rows whose stochastic nearest neighbour has the same
#' class, with L-BFGS-B (the same port of SciPy's routine that [MLPClassifier]
#' uses). Started from the same matrix, the map matches scikit-learn's.
#'
#' @section Construction:
#' `NeighborhoodComponentsAnalysis$new(n_components = NULL, init = "auto",
#' warm_start = FALSE, max_iter = 50, tol = 1e-5, random_state = NULL)`
#'
#' * `init`: `"auto"`, `"pca"`, `"lda"`, `"identity"`, `"random"` or a matrix
#'   with `n_components` rows and one column per feature. `"auto"` chooses
#'   `"lda"` when `n_components` is at most the number of classes minus one,
#'   `"pca"` when it is below the number of features and `"identity"`
#'   otherwise, as scikit-learn does. The PCA start uses sklearnR's [PCA] and
#'   the LDA start the discriminant directions (eigenvectors of the inverse
#'   within-class scatter times the between-class scatter), so they can
#'   differ from scikit-learn's in sign or scale and lead to another optimum;
#'   `"identity"` and a given matrix match it exactly.
#'
#' @section Methods:
#' `$fit(X, y)`, `$transform(X)`, `$fit_transform(X, y)`,
#' `$get_feature_names_out()`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `components_` (the map, one row per output dimension), `n_iter_`,
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' nca <- NeighborhoodComponentsAnalysis$new(n_components = 2, init = "identity",
#'                                           random_state = 0)
#' Z <- nca$fit_transform(scale(iris[1:4]), iris$Species)
#' head(Z)
NeighborhoodComponentsAnalysis <- list(new = function(n_components = NULL,
                                                      init = "auto",
                                                      warm_start = FALSE,
                                                      max_iter = 50,
                                                      tol = 1e-5,
                                                      random_state = NULL) {
  new_estimator(
    "NeighborhoodComponentsAnalysis", "transformer",
    list(n_components = n_components, init = init, warm_start = warm_start,
         max_iter = max_iter, tol = tol, random_state = random_state),
    fit = function(X, y, params) {
      if (is.null(y)) stop("NCA needs class labels y", call. = FALSE)
      check_target(X, y)
      y <- factor(y, levels = class_labels(y))
      stopifnot(is_count(params$max_iter), is.numeric(params$tol),
                is_flag(params$warm_start))
      p <- ncol(X)
      k <- params$n_components %||% p
      if (!is_count(k) || k > p) {
        stop("n_components must be a whole number from 1 to ", p,
             call. = FALSE)
      }
      L <- nca_init(X, y, k, params)
      same <- outer(as.integer(y), as.integer(y), "==")
      fg <- function(theta) {
        A <- matrix(theta, k, p, byrow = TRUE)
        r <- nca_loss_grad(A, X, same)
        list(f = -r$loss, g = -as.vector(t(r$gradient)))
      }
      res <- with_seed(params$random_state, mlp_lbfgs(
        fg, as.vector(t(L)), params$max_iter, 15000, params$tol,
        ftol = params$tol))
      A <- matrix(res$x, k, p, byrow = TRUE)
      colnames(A) <- colnames(X)
      list(components_ = A, n_iter_ = min(res$nit, params$max_iter))
    },
    transform = function(self, X) {
      Z <- X %*% t(self$components_)
      colnames(Z) <- paste0("neighborhoodcomponentsanalysis",
                            seq_len(ncol(Z)) - 1)
      Z
    },
    extra = function(obj, check) {
      fit_from_scratch <- obj$fit
      obj$fit <- function(X, y = NULL, sample_weight = NULL) {
        # warm_start starts from the last fitted map
        if (isTRUE(obj$params$warm_start) && !is.null(obj$components_)) {
          init <- obj$params$init
          obj$params$init <- unname(obj$components_)
          on.exit(obj$params$init <- init)
        }
        fit_from_scratch(X, y, sample_weight)
      }
      obj$get_feature_names_out <- function(input_features = NULL) {
        if (is.null(obj$components_)) stop("Call fit first", call. = FALSE)
        paste0("neighborhoodcomponentsanalysis",
               seq_len(nrow(obj$components_)) - 1)
      }
    }
  )
})

nca_loss_grad <- function(A, X, same) {
  Z <- X %*% t(A)
  sq <- rowSums(Z^2)
  D <- pmax(outer(sq, sq, "+") - 2 * tcrossprod(Z), 0)
  diag(D) <- Inf
  E <- -D
  E <- exp(E - apply(E, 1, max))
  P <- E / rowSums(E)
  M <- P * same
  pi <- rowSums(M)
  W <- M - P * pi
  S <- W + t(W)
  diag(S) <- -colSums(W)
  list(loss = sum(pi), gradient = 2 * crossprod(Z, S) %*% X)
}

nca_init <- function(X, y, k, params) {
  init <- params$init
  p <- ncol(X)
  if (is.matrix(init) || (is.numeric(init) && !is.character(init))) {
    init <- as.matrix(init)
    if (!identical(dim(init), c(as.integer(k), p))) {
      stop("init must have n_components rows and one column per feature",
           call. = FALSE)
    }
    return(unname(init))
  }
  if (identical(init, "auto")) {
    init <- if (k <= min(nlevels(y) - 1, p)) "lda" else if (k < p) "pca" else
      "identity"
  }
  switch(init,
    identity = diag(1, k, p),
    random = with_seed(params$random_state,
                       matrix(stats::rnorm(k * p), k, p)),
    pca = unname(PCA$new(n_components = k)$fit(X)$components_),
    lda = {
      # discriminant directions: eigenvectors of within-class scatter
      # inverse times between-class scatter
      means <- rowsum(X, y) / as.vector(table(y))
      within <- crossprod(X - means[as.integer(y), , drop = FALSE]) / nrow(X)
      centred <- sweep(means, 2, colMeans(X))
      between <- crossprod(centred * sqrt(as.vector(table(y)) / nrow(X)))
      e <- eigen(solve(within + diag(1e-10, p), between))
      unname(t(Re(e$vectors[, seq_len(k), drop = FALSE])))
    },
    stop("init must be \"auto\", \"pca\", \"lda\", \"identity\", \"random\" ",
         "or a matrix", call. = FALSE))
}

#' Random trees embedding
#'
#' Follows `sklearn.ensemble.RandomTreesEmbedding`: grows completely random
#' trees (extra trees fitted to a uniform random target, one feature tried per
#' split) and codes each row by the leaf it reaches in every tree, as one-hot
#' columns. The result is a high-dimensional sparse representation for linear
#' models. The random stream is R's, so trees agree with scikit-learn's only
#' statistically.
#'
#' @section Construction:
#' `RandomTreesEmbedding$new(n_estimators = 100, max_depth = 5,
#' min_samples_split = 2, min_samples_leaf = 1, sparse_output = TRUE,
#' n_jobs = NULL, random_state = NULL)`
#'
#' With `sparse_output = TRUE` the output is a `dgCMatrix` (the 'Matrix'
#' package must be installed); otherwise a dense matrix. `n_jobs` is accepted
#' for compatibility; trees are grown one after another.
#'
#' @section Methods:
#' `$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$apply(X)` (the leaf of
#' each row in each tree, node numbers counting from 1),
#' `$get_feature_names_out()`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `estimators_`, `n_outputs_` (the number of output columns),
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' emb <- RandomTreesEmbedding$new(n_estimators = 5, max_depth = 2,
#'                                 sparse_output = FALSE, random_state = 0)
#' dim(emb$fit_transform(iris[1:4]))
RandomTreesEmbedding <- list(new = function(n_estimators = 100, max_depth = 5,
                                            min_samples_split = 2,
                                            min_samples_leaf = 1,
                                            sparse_output = TRUE,
                                            n_jobs = NULL,
                                            random_state = NULL) {
  new_estimator(
    "RandomTreesEmbedding", "transformer",
    list(n_estimators = n_estimators, max_depth = max_depth,
         min_samples_split = min_samples_split,
         min_samples_leaf = min_samples_leaf, sparse_output = sparse_output,
         n_jobs = n_jobs, random_state = random_state),
    weighted = TRUE,
    fit = function(X, y, params, sample_weight = NULL) {
      stopifnot(is_count(params$n_estimators), is_flag(params$sparse_output))
      if (params$sparse_output) need_matrix()
      tp <- tree_params_check(list(
        criterion = "squared_error", max_depth = params$max_depth,
        min_samples_split = params$min_samples_split,
        min_samples_leaf = params$min_samples_leaf, max_features = 1,
        min_impurity_decrease = 0), TRUE)
      w <- sample_weight %||% rep(1, nrow(X))
      trees <- with_seed(params$random_state, {
        target <- stats::runif(nrow(X))
        lapply(seq_len(params$n_estimators), function(b) {
          grow_tree(X, target, w, tp, TRUE, 0, "random")
        })
      })
      leaves <- lapply(trees, function(t) which(t$feature == 0))
      list(estimators_ = trees, leaves_ = leaves,
           n_outputs_ = sum(lengths(leaves)))
    },
    transform = function(self, X) {
      offsets <- c(0, cumsum(lengths(self$leaves_)))
      cols <- vapply(seq_along(self$estimators_), function(b) {
        offsets[b] + match(tree_apply(self$estimators_[[b]], X),
                           self$leaves_[[b]])
      }, numeric(nrow(X)))
      cols <- matrix(cols, nrow(X))
      rows <- rep(seq_len(nrow(X)), ncol(cols))
      if (self$params$sparse_output) {
        return(neighbour_graph(rows, as.vector(cols), rep(1, length(cols)),
                               nrow(X), self$n_outputs_))
      }
      out <- matrix(0, nrow(X), self$n_outputs_)
      out[cbind(rows, as.vector(cols))] <- 1
      colnames(out) <- embedding_names(self)
      out
    },
    extra = function(obj, check) {
      obj$apply <- function(X) {
        X <- check(X)
        vapply(obj$estimators_, function(t) tree_apply(t, X),
               integer(nrow(X))) |> matrix(nrow(X))
      }
      obj$get_feature_names_out <- function(input_features = NULL) {
        if (is.null(obj$estimators_)) stop("Call fit first", call. = FALSE)
        embedding_names(obj)
      }
    }
  )
})

embedding_names <- function(self) {
  unlist(lapply(seq_along(self$leaves_), function(b) {
    paste0("randomtreesembedding_", b - 1, "_", self$leaves_[[b]] - 1)
  }))
}
