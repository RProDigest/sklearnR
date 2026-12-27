# Birch in the manner of sklearn.cluster.Birch. The clustering feature (CF)
# tree is built from environments, so nodes are updated in place as in
# Python. Labels count from 0, as in scikit-learn.

#' Balanced iterative reducing and clustering using hierarchies (Birch)
#'
#' Birch as in `sklearn.cluster.Birch`: rows are read one at a time into a
#' tree of clustering features (count, linear sum and squared sum of the rows
#' a subcluster holds); a row joins its nearest leaf subcluster if the merged
#' radius stays within `threshold`, and nodes with more than
#' `branching_factor` subclusters split in two. The leaf subcluster centres
#' are then grouped by a final clustering. The tree, the centres and the
#' labels are scikit-learn's, since rows are read in the same order.
#'
#' @section Construction:
#' `Birch$new(threshold = 0.5, branching_factor = 50, n_clusters = 3,
#' compute_labels = TRUE)`
#'
#' * `n_clusters`: the final clustering of the subcluster centres. A whole
#'   number runs Ward agglomerative clustering (labels numbered as
#'   scikit-learn numbers them); `NULL` keeps every subcluster as its own
#'   cluster; a clusterer of this package (such as `KMeans$new(3)`) is fitted
#'   to the centres (a copy is fitted, so the one given stays unfitted).
#' * `compute_labels`: whether to label the training rows.
#'
#' @section Methods:
#' `$fit(X)`, `$fit_predict(X)`, `$partial_fit(X = NULL)` (add rows to the
#' tree; with no rows, only redo the final clustering, for instance after
#' `$set_params(n_clusters = ...)`), `$predict(X)` (the label of the nearest
#' subcluster centre), `$transform(X)` (distances to the subcluster centres),
#' `$fit_transform(X)`, `$set_params(...)` and `$clone()`.
#'
#' @section Fitted attributes:
#' `subcluster_centers_`, `subcluster_labels_` (from 0), `labels_` (from 0),
#' `root_` and `dummy_leaf_` (the CF tree, as environments),
#' `n_features_in_` and `feature_names_in_`.
#'
#' @format NULL
#' @usage NULL
#' @export
#' @examples
#' bi <- Birch$new(n_clusters = 3)$fit(iris[1:4])
#' table(bi$labels_, iris$Species)
#' nrow(bi$subcluster_centers_)
Birch <- list(new = function(threshold = 0.5, branching_factor = 50,
                             n_clusters = 3, compute_labels = TRUE) {
  new_estimator(
    "Birch", "clusterer",
    list(threshold = threshold, branching_factor = branching_factor,
         n_clusters = n_clusters, compute_labels = compute_labels),
    fit = function(X, y, params) {
      cm_birch_check(params)
      tree <- cm_birch_tree(params, ncol(X))
      tree <- cm_birch_insert(tree, X, params)
      c(tree, cm_birch_finish(tree, X, params, colnames(X)))
    },
    predict = function(self, X) cm_birch_predict(self, X),
    transform = function(self, X) {
      cm_dot_euclidean(X, self$subcluster_centers_)
    },
    extra = function(obj, check) {
      obj$partial_fit <- function(X = NULL, y = NULL) {
        if (is.null(X)) {
          if (is.null(obj$root_)) stop("Call fit first", call. = FALSE)
          cm_birch_check(obj$params)
          tree <- list(root_ = obj$root_, dummy_leaf_ = obj$dummy_leaf_)
          fitted <- cm_birch_finish(tree, NULL, obj$params,
                                    obj$feature_names_in_)
          list2env(fitted, envir = obj)
          return(invisible(obj))
        }
        if (is.null(obj$root_)) return(obj$fit(X))
        X <- check(X)
        cm_birch_check(obj$params)
        tree <- list(root_ = obj$root_, dummy_leaf_ = obj$dummy_leaf_)
        tree <- cm_birch_insert(tree, X, obj$params)
        fitted <- c(tree, cm_birch_finish(tree, X, obj$params,
                                          obj$feature_names_in_))
        list2env(fitted, envir = obj)
        invisible(obj)
      }
    }
  )
})

cm_birch_check <- function(params) {
  check_positive(params$threshold, "threshold")
  if (!is_count(params$branching_factor) || params$branching_factor < 2) {
    stop("branching_factor must be a whole number above 1", call. = FALSE)
  }
  k <- params$n_clusters
  if (!is.null(k) && !inherits(k, "sklearnR_estimator") && !is_count(k)) {
    stop("n_clusters must be a whole number, NULL or a clusterer",
         call. = FALSE)
  }
  if (inherits(k, "sklearnR_estimator") && k$kind != "clusterer") {
    stop("n_clusters must be a clusterer", call. = FALSE)
  }
  stopifnot(is_flag(params$compute_labels))
}

cm_cf_node <- function(is_leaf, d) {
  node <- new.env(parent = emptyenv())
  node$is_leaf <- is_leaf
  node$subclusters <- list()
  node$centroids <- matrix(0, 0, d)
  node$sq_norm <- numeric()
  node$prev_leaf <- NULL
  node$next_leaf <- NULL
  node
}

cm_cf_subcluster <- function(row = NULL) {
  sc <- new.env(parent = emptyenv())
  if (is.null(row)) {
    sc$n <- 0
    sc$ls <- 0
    sc$ss <- 0
    sc$centroid <- 0
  } else {
    sc$n <- 1
    sc$ls <- sc$centroid <- row
    sc$ss <- sc$sq_norm <- sum(row * row)
  }
  sc$child <- NULL
  sc
}

cm_cf_append <- function(node, sc) {
  node$subclusters[[length(node$subclusters) + 1]] <- sc
  node$centroids <- rbind(node$centroids, sc$centroid, deparse.level = 0)
  node$sq_norm <- c(node$sq_norm, sc$sq_norm)
}

cm_cf_update <- function(sc, other) {
  sc$n <- sc$n + other$n
  sc$ls <- sc$ls + other$ls
  sc$ss <- sc$ss + other$ss
  sc$centroid <- sc$ls / sc$n
  sc$sq_norm <- sum(sc$centroid * sc$centroid)
}

cm_cf_merge <- function(sc, other, threshold) {
  ss <- sc$ss + other$ss
  ls <- sc$ls + other$ls
  n <- sc$n + other$n
  centroid <- (1 / n) * ls
  sq_norm <- sum(centroid * centroid)
  if (ss / n - sq_norm <= threshold^2) {
    sc$n <- n
    sc$ls <- ls
    sc$ss <- ss
    sc$centroid <- centroid
    sc$sq_norm <- sq_norm
    return(TRUE)
  }
  FALSE
}

# Split a node in two around its two furthest subclusters
cm_cf_split <- function(node) {
  d <- ncol(node$centroids)
  sc1 <- cm_cf_subcluster()
  sc2 <- cm_cf_subcluster()
  sc1$child <- node1 <- cm_cf_node(node$is_leaf, d)
  sc2$child <- node2 <- cm_cf_node(node$is_leaf, d)
  if (node$is_leaf) {
    if (!is.null(node$prev_leaf)) node$prev_leaf$next_leaf <- node1
    node1$prev_leaf <- node$prev_leaf
    node1$next_leaf <- node2
    node2$prev_leaf <- node1
    node2$next_leaf <- node$next_leaf
    if (!is.null(node$next_leaf)) node$next_leaf$prev_leaf <- node2
  }
  C <- node$centroids
  rn <- rowSums(C^2)
  D <- -2 * tcrossprod(C)
  D <- D + rn
  D <- sweep(D, 2, rn, "+")
  D <- pmax(D, 0)
  diag(D) <- 0
  k <- nrow(C)
  at <- which(t(D) == max(D))[1] - 1
  far <- c(at %/% k, at %% k) + 1
  closer <- D[far[1], ] < D[far[2], ]
  closer[far[1]] <- TRUE
  for (i in seq_along(node$subclusters)) {
    sc <- node$subclusters[[i]]
    if (closer[i]) {
      cm_cf_append(node1, sc)
      cm_cf_update(sc1, sc)
    } else {
      cm_cf_append(node2, sc)
      cm_cf_update(sc2, sc)
    }
  }
  list(sc1, sc2)
}

# Insert a subcluster below `node`; TRUE when the node must split
cm_cf_insert <- function(node, sc, threshold, bf) {
  if (!length(node$subclusters)) {
    cm_cf_append(node, sc)
    return(FALSE)
  }
  dist <- as.vector(node$centroids %*% sc$centroid) * -2 + node$sq_norm
  i <- which.min(dist)
  closest <- node$subclusters[[i]]
  if (!is.null(closest$child)) {
    if (!cm_cf_insert(closest$child, sc, threshold, bf)) {
      cm_cf_update(closest, sc)
      node$centroids[i, ] <- closest$centroid
      node$sq_norm[i] <- closest$sq_norm
      return(FALSE)
    }
    pair <- cm_cf_split(closest$child)
    node$subclusters[[i]] <- pair[[1]]
    node$centroids[i, ] <- pair[[1]]$centroid
    node$sq_norm[i] <- pair[[1]]$sq_norm
    cm_cf_append(node, pair[[2]])
    return(length(node$subclusters) > bf)
  }
  if (cm_cf_merge(closest, sc, threshold)) {
    node$centroids[i, ] <- closest$centroid
    node$sq_norm[i] <- closest$sq_norm
    return(FALSE)
  }
  cm_cf_append(node, sc)
  length(node$subclusters) > bf
}

cm_birch_tree <- function(params, d) {
  root <- cm_cf_node(TRUE, d)
  dummy <- cm_cf_node(TRUE, d)
  dummy$next_leaf <- root
  root$prev_leaf <- dummy
  list(root_ = root, dummy_leaf_ = dummy)
}

cm_birch_insert <- function(tree, X, params) {
  root <- tree$root_
  for (r in seq_len(nrow(X))) {
    sc <- cm_cf_subcluster(unname(X[r, ]))
    if (cm_cf_insert(root, sc, params$threshold, params$branching_factor)) {
      pair <- cm_cf_split(root)
      root <- cm_cf_node(FALSE, ncol(X))
      cm_cf_append(root, pair[[1]])
      cm_cf_append(root, pair[[2]])
    }
  }
  tree$root_ <- root
  tree
}

# Subcluster centres, their final clustering and the training labels
cm_birch_finish <- function(tree, X, params, names) {
  leaf <- tree$dummy_leaf_$next_leaf
  centres <- list()
  while (!is.null(leaf)) {
    centres[[length(centres) + 1]] <- leaf$centroids
    leaf <- leaf$next_leaf
  }
  centres <- do.call(rbind, centres)
  colnames(centres) <- names
  k <- params$n_clusters
  m <- nrow(centres)
  if (is.null(k) || (!inherits(k, "sklearnR_estimator") && m < k)) {
    if (!is.null(k)) {
      warning("Birch found ", m, " subclusters, fewer than n_clusters = ", k,
              "; decrease the threshold", call. = FALSE)
    }
    sub <- seq_len(m) - 1L
  } else if (inherits(k, "sklearnR_estimator")) {
    sub <- k$clone()$fit_predict(centres)
  } else {
    sub <- cm_ward_labels(centres, k)
  }
  out <- list(subcluster_centers_ = centres, subcluster_labels_ = sub)
  if (!is.null(X) && params$compute_labels) {
    out$labels_ <- cm_birch_predict(out, X)
  }
  out
}

cm_birch_predict <- function(self, X) {
  C <- self$subcluster_centers_
  D <- sweep(-2 * tcrossprod(X, C), 2, rowSums(C^2), "+")
  self$subcluster_labels_[max.col(-D, ties.method = "first")]
}

# Ward clustering of the rows of X into k groups, numbered as
# scikit-learn's AgglomerativeClustering numbers them (its tree cut walks a
# heap of merge numbers)
cm_ward_labels <- function(X, k) {
  n <- nrow(X)
  if (k == 1 || n == 1) return(integer(n))
  merge <- stats::hclust(stats::dist(X), method = "ward.D2")$merge
  id <- function(v) ifelse(v < 0, -v - 1, n + v - 1)
  children <- cbind(pmin(id(merge[, 1]), id(merge[, 2])),
                    pmax(id(merge[, 1]), id(merge[, 2])))
  heap <- -(max(children[n - 1, ]) + 1)
  down <- function(heap, start, pos) {
    item <- heap[pos]
    while (pos > start) {
      parent <- (pos - 2) %/% 2 + 1
      if (item < heap[parent]) {
        heap[pos] <- heap[parent]
        pos <- parent
      } else break
    }
    heap[pos] <- item
    heap
  }
  up <- function(heap, pos) {
    end <- length(heap)
    start <- pos
    item <- heap[pos]
    child <- 2 * pos
    while (child <= end) {
      right <- child + 1
      if (right <= end && !(heap[child] < heap[right])) child <- right
      heap[pos] <- heap[child]
      pos <- child
      child <- 2 * pos
    }
    heap[pos] <- item
    down(heap, start, pos)
  }
  for (step in seq_len(k - 1)) {
    pair <- children[-heap[1] - n + 1, ]
    heap <- down(c(heap, -pair[1]), 1, length(heap) + 1)
    item <- -pair[2]
    if (heap[1] < item) {
      top <- heap[1]
      heap[1] <- item
      heap <- up(heap, 1)
      item <- top
    }
  }
  labels <- integer(n)
  below <- function(node) {
    if (node < n) return(node)
    c(below(children[node - n + 1, 1]), below(children[node - n + 1, 2]))
  }
  for (i in seq_along(heap)) labels[below(-heap[i]) + 1] <- i - 1L
  labels
}
