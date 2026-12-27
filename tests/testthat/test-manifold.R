curve <- as.matrix(utils::read.csv(test_path("fixtures/manifold_scurve.csv")))
fresh <- as.matrix(utils::read.csv(test_path("fixtures/manifold_scurve_new.csv")))

# Flip each column of A to point the same way as the matching column of the
# reference B (eigenvector signs are arbitrary for LLE)
align_signs <- function(A, B) {
  A <- unname(as.matrix(A))
  sweep(A, 2, sign(colSums(A * as.matrix(B))), "*")
}

test_that("Isomap matches scikit-learn", {
  iso <- Isomap$new(n_neighbors = 8)$fit(curve)
  expect_ref(iso$embedding_, "manifold_isomap_embedding", 1e-10)
  expect_ref(iso$dist_matrix_[1:5, ], "manifold_isomap_dist", 1e-12)
  expect_ref(iso$kernel_pca_$eigenvalues_, "manifold_isomap_eigenvalues", 1e-9)
  expect_ref(iso$reconstruction_error(), "manifold_isomap_error", 1e-10)
  expect_ref(iso$transform(fresh), "manifold_isomap_transform", 1e-10)
  expect_equal(iso$fit_transform(curve), iso$embedding_)
  expect_s3_class(iso$nbrs_, "sklearnR_estimator")

  radius <- Isomap$new(n_neighbors = NULL, radius = 0.9, n_components = 3)
  radius$fit(curve)
  expect_ref(radius$embedding_, "manifold_isomap_radius", 1e-10)
  expect_ref(radius$transform(fresh), "manifold_isomap_radius_transform",
             1e-10)
  expect_ref(Isomap$new(n_neighbors = 6, p = 1)$fit(curve)$embedding_,
             "manifold_isomap_manhattan", 1e-10)
  expect_warning(joined <- Isomap$new(n_neighbors = 2)$fit(scaled_cars),
                 "5 connected components")
  expect_ref(joined$embedding_, "manifold_isomap_joined", 1e-10)
  expect_ref(joined$dist_matrix_, "manifold_isomap_joined_dist", 1e-12)

  D <- pairwise_distances(curve, curve)
  pre <- Isomap$new(n_neighbors = 8, metric = "precomputed")$fit(D)
  expect_equal(unname(pre$embedding_), unname(iso$embedding_),
               tolerance = 1e-10)
  expect_null(pre$nbrs_)
  expect_equal(unname(pre$transform(pairwise_distances(fresh, curve))),
               unname(iso$transform(fresh)), tolerance = 1e-10)
})

test_that("Isomap checks its settings", {
  expect_error(Isomap$new(radius = 1)$fit(curve), "not both")
  expect_error(Isomap$new(n_neighbors = NULL)$fit(curve), "n_neighbors or")
  expect_error(Isomap$new(n_neighbors = 100)$fit(curve), "n_neighbors")
  expect_error(Isomap$new(metric = "hamming")$fit(curve), "metric")
  expect_error(Isomap$new(eigen_solver = "lobpcg")$fit(curve), "eigen_solver")
  expect_error(Isomap$new(path_method = "BF")$fit(curve), "path_method")
  expect_error(Isomap$new()$reconstruction_error(), "fit first")
  expect_error(Isomap$new()$fit(curve)$transform(curve[, 1:2]), "Feature")
  far <- Isomap$new(n_neighbors = NULL, radius = 0.9)$fit(curve)
  expect_error(far$transform(fresh + 50), "no training row within radius")
})

test_that("locally linear embedding matches scikit-learn up to sign", {
  for (method in c("standard", "hessian", "modified", "ltsa")) {
    name <- paste0("manifold_lle_", method)
    lle <- LocallyLinearEmbedding$new(n_neighbors = 10, method = method)
    lle$fit(curve)
    expect_ref(align_signs(lle$embedding_, ref(name)), name, 1e-8)
    expect_ref(lle$reconstruction_error_, paste0(name, "_error"), 1e-12)
    if (method == "standard") {
      expect_ref(align_signs(lle$transform(fresh),
                             ref("manifold_lle_standard_transform")),
                 "manifold_lle_standard_transform", 1e-8)
    }
  }
  reg <- LocallyLinearEmbedding$new(n_neighbors = 7, n_components = 3,
                                    reg = 0.01)$fit(curve)
  expect_ref(align_signs(reg$embedding_, ref("manifold_lle_reg")),
             "manifold_lle_reg", 1e-8)
  expect_ref(reg$reconstruction_error_, "manifold_lle_reg_error", 1e-12)
})

test_that("locally linear embedding checks its settings", {
  expect_error(LocallyLinearEmbedding$new(method = "hessian")$fit(curve),
               "hessian")
  expect_error(LocallyLinearEmbedding$new(method = "isomap")$fit(curve),
               "method")
  expect_error(LocallyLinearEmbedding$new(n_components = 4)$fit(curve),
               "number of features")
  expect_error(LocallyLinearEmbedding$new(n_neighbors = 100)$fit(curve),
               "less than the number of rows")
  expect_error(LocallyLinearEmbedding$new(reg = -1)$fit(curve), "reg")
})

test_that("spectral embedding matches scikit-learn", {
  se <- SpectralEmbedding$new()$fit(curve)
  expect_ref(se$embedding_, "manifold_spectral_nn", 1e-9)
  expect_ref(se$affinity_matrix_[1:5, ], "manifold_spectral_nn_affinity")
  expect_identical(se$n_neighbors_, 10)
  expect_ref(SpectralEmbedding$new(3, n_neighbors = 6)$fit(curve)$embedding_,
             "manifold_spectral_nn6", 1e-9)
  rbf <- SpectralEmbedding$new(affinity = "rbf", gamma = 0.5)
  expect_ref(rbf$fit_transform(curve), "manifold_spectral_rbf", 1e-9)
  expect_equal(rbf$gamma_, 0.5)
  expect_ref(SpectralEmbedding$new(affinity = "rbf")$fit(scaled_cars)$
               embedding_, "manifold_spectral_rbf_cars", 1e-9)
  W <- exp(-0.5 * pairwise_distances(curve, curve, "sqeuclidean"))
  expect_ref(SpectralEmbedding$new(affinity = "precomputed")$fit(W)$embedding_,
             "manifold_spectral_rbf", 1e-9)
  rbf_fun <- function(X) exp(-0.5 * pairwise_distances(X, X, "sqeuclidean"))
  expect_ref(SpectralEmbedding$new(affinity = rbf_fun)$fit(curve)$embedding_,
             "manifold_spectral_rbf", 1e-9)
  D <- pairwise_distances(curve, curve)
  diag(D) <- 0
  nn <- SpectralEmbedding$new(affinity = "precomputed_nearest_neighbors",
                              n_neighbors = 10)$fit(D)
  expect_ref(nn$embedding_, "manifold_spectral_nn", 1e-9)
  expect_error(SpectralEmbedding$new(eigen_solver = "amg")$fit(curve),
               "eigen_solver")
  expect_error(SpectralEmbedding$new(affinity = "cosine")$fit(curve),
               "affinity")
  apart <- rbind(curve, curve + 100)
  expect_warning(SpectralEmbedding$new()$fit(apart), "not fully connected")
})

test_that("classical MDS matches scikit-learn", {
  cmds <- ClassicalMDS$new()$fit(flowers)
  expect_ref(cmds$embedding_, "manifold_cmds_iris", 1e-10)
  expect_ref(cmds$eigenvalues_, "manifold_cmds_iris_eig", 1e-9)
  manhattan <- pairwise_distances(scaled_cars, scaled_cars, "manhattan")
  pre <- ClassicalMDS$new(3, metric = "precomputed")$fit(manhattan)
  expect_ref(pre$embedding_, "manifold_cmds_cars", 1e-10)
  expect_ref(pre$eigenvalues_, "manifold_cmds_cars_eig", 1e-9)
  expect_ref(ClassicalMDS$new(3, metric = "manhattan")$fit_transform(
    scaled_cars), "manifold_cmds_cars", 1e-10)
  expect_error(ClassicalMDS$new(metric = "precomputed")$fit(flowers), "square")
  lopsided <- manhattan
  lopsided[1, 2] <- 99
  expect_error(ClassicalMDS$new(metric = "precomputed")$fit(lopsided),
               "symmetric")
})

test_that("SMACOF MDS matches scikit-learn, random starts included", {
  for (name in c("metric", "nonmetric", "normalized", "random")) {
    model <- switch(name,
      metric = MDS$new(),
      nonmetric = MDS$new(metric_mds = FALSE),
      normalized = MDS$new(normalized_stress = TRUE),
      random = MDS$new(init = "random", n_init = 3, random_state = 0))
    model$fit(curve)
    key <- paste0("manifold_mds_", name)
    expect_ref(model$embedding_, key, 1e-9)
    expect_ref(model$stress_, paste0(key, "_stress"), 1e-9)
    expect_ref(model$n_iter_, paste0(key, "_iter"))
  }
  given <- MDS$new()$fit(curve, init = curve[, c(1, 3)])
  expect_ref(given$embedding_, "manifold_mds_given", 1e-9)
  expect_ref(given$stress_, "manifold_mds_given_stress", 1e-9)
  D <- pairwise_distances(curve, curve)
  diag(D) <- 0
  pre <- MDS$new(metric = "precomputed")$fit(D)
  expect_ref(pre$embedding_, "manifold_mds_metric", 1e-9)
  expect_warning(MDS$new(n_init = 2)$fit(scaled_cars), "only one init")
})

test_that("non-metric MDS from random starts matches scikit-learn", {
  skip_on_cran()
  model <- MDS$new(init = "random", metric_mds = FALSE, n_init = 2,
                   random_state = 7)$fit(curve)
  expect_ref(model$embedding_, "manifold_mds_random_nonmetric", 1e-8)
  expect_ref(model$stress_, "manifold_mds_random_nonmetric_stress", 1e-10)
  expect_ref(model$n_iter_, "manifold_mds_random_nonmetric_iter")
})

test_that("MDS seeds, settings and copies behave", {
  set.seed(1)
  a <- MDS$new(init = "random")$fit(scaled_cars)$embedding_
  set.seed(1)
  b <- MDS$new(init = "random")$fit(scaled_cars)$embedding_
  expect_identical(a, b)
  expect_error(MDS$new(init = "pca")$fit(curve), "init")
  expect_error(MDS$new(metric_mds = "yes")$fit(curve), "metric_mds")
  expect_error(MDS$new()$fit(curve, init = matrix(0, 3, 2)), "one row")
  expect_error(MDS$new(normalized_stress = 1)$fit(curve), "normalized_stress")
  m <- MDS$new(max_iter = 5)
  copy <- m$clone()$set_params(max_iter = 300)
  expect_identical(m$params$max_iter, 5)
  expect_ref(copy$fit_transform(curve), "manifold_mds_metric", 1e-9)
  expect_lte(m$fit(curve)$n_iter_, 5)
})

test_that("t-SNE probabilities and gradients match scikit-learn", {
  P <- mf_joint_p(pairwise_distances(curve, curve, "sqeuclidean"), 20)
  expect_ref(t(P)[lower.tri(P)], "manifold_tsne_P", 1e-15)
  start <- curve[, c(1, 3)] * 0.5
  exact <- mf_tsne_objective(start, P, 1)
  expect_ref(exact$error, "manifold_tsne_kl", 1e-12)
  expect_ref(exact$grad, "manifold_tsne_grad", 1e-14)
  D <- pairwise_distances(curve, curve)
  diag(D) <- Inf
  P_nn <- mf_joint_p_nn(D, 31, 10)
  expect_ref(P_nn[1:10, ], "manifold_tsne_P_nn", 1e-15)
  # scikit-learn's Barnes-Hut gradient with angle 0 works in single precision
  bh <- mf_tsne_objective(start, P_nn, 1, clamp = FALSE)
  expect_ref(bh$error, "manifold_tsne_kl_nn", 1e-5)
  expect_ref(bh$grad, "manifold_tsne_grad_nn", 1e-7)
})

test_that("t-SNE reaches scikit-learn's divergence and trustworthiness", {
  skip_on_cran()
  for (name in c("exact", "bh")) {
    model <- switch(name,
      exact = TSNE$new(method = "exact", perplexity = 20),
      bh = TSNE$new(perplexity = 10))
    model$fit(curve)
    key <- paste0("manifold_tsne_", name)
    expect_lt(abs(model$kl_divergence_ - ref(paste0(key, "_kl"))), 0.03)
    expect_gt(trustworthiness(curve, model$embedding_, 10),
              ref(paste0(key, "_trust")) - 0.005)
    expect_identical(dim(model$embedding_), c(100L, 2L))
  }
  expect_equal(model$learning_rate_, ref("manifold_tsne_lr"))
})

test_that("t-SNE is reproducible and checks its settings", {
  few <- curve[1:40, ]
  a <- TSNE$new(perplexity = 5, init = "random", max_iter = 250,
                random_state = 3)$fit(few)
  b <- TSNE$new(perplexity = 5, init = "random", max_iter = 250,
                random_state = 3)$fit(few)
  expect_identical(a$embedding_, b$embedding_)
  expect_identical(a$kl_divergence_, b$kl_divergence_)
  pca <- TSNE$new(perplexity = 5, max_iter = 250)
  expect_identical(pca$fit_transform(few), pca$clone()$fit_transform(few))
  start <- PCA$new(2)$fit_transform(few) * 1e-4
  given <- TSNE$new(perplexity = 5, max_iter = 250, init = start)$fit(few)
  expect_true(all(is.finite(given$embedding_)))
  D <- pairwise_distances(few, few)
  pre <- TSNE$new(perplexity = 5, max_iter = 250, metric = "precomputed",
                  init = start)$fit(D)
  expect_equal(pre$embedding_, given$embedding_, tolerance = 1e-6)
  expect_error(TSNE$new(perplexity = 40)$fit(few), "perplexity")
  expect_error(TSNE$new(max_iter = 100)$fit(few), "max_iter")
  expect_error(TSNE$new(n_components = 4)$fit(few), "at most 3")
  expect_error(TSNE$new(metric = "precomputed")$fit(D), "pca")
  expect_error(TSNE$new(init = "spectral")$fit(few), "init")
  expect_error(TSNE$new(init = start[1:5, ])$fit(few), "init matrix")
  expect_error(TSNE$new(method = "fast")$fit(few), "method")
  expect_error(TSNE$new(angle = 2)$fit(few), "angle")
  expect_error(TSNE$new()$set_params(perplexity2 = 3), "no parameter")
})

test_that("trustworthiness matches scikit-learn", {
  iso <- ref("manifold_isomap_embedding")
  expect_ref(trustworthiness(curve, iso), "manifold_trust_5", 1e-14)
  expect_ref(trustworthiness(curve, iso, n_neighbors = 12),
             "manifold_trust_12", 1e-14)
  expect_ref(trustworthiness(curve, curve[, c(1, 3)]), "manifold_trust_flat",
             1e-14)
  expect_ref(trustworthiness(curve, iso, metric = "manhattan"),
             "manifold_trust_manhattan", 1e-14)
  D <- pairwise_distances(curve, curve, "manhattan")
  expect_ref(trustworthiness(D, iso, metric = "precomputed"),
             "manifold_trust_manhattan", 1e-14)
  expect_equal(trustworthiness(curve, curve), 1)
  expect_error(trustworthiness(curve, iso, n_neighbors = 50), "half")
  expect_error(trustworthiness(curve, iso[1:10, ]), "same number")
})

test_that("manifold learners copy and reset parameters", {
  iso <- Isomap$new(n_neighbors = 8)
  other <- iso$clone()$set_params(n_components = 1)
  expect_identical(iso$params$n_components, 2)
  expect_identical(dim(other$fit_transform(curve)), c(100L, 1L))
  lle <- LocallyLinearEmbedding$new(n_neighbors = 10)$fit(curve)
  expect_identical(dim(lle$clone()$set_params(method = "ltsa")$
                         fit_transform(curve)), c(100L, 2L))
  se <- SpectralEmbedding$new()$set_params(n_components = 3)
  expect_identical(dim(se$fit_transform(curve)), c(100L, 3L))
  expect_error(SpectralEmbedding$new()$set_params(radius = 1), "no parameter")
  cm <- ClassicalMDS$new()$set_params(n_components = 1)
  expect_identical(dim(cm$fit(curve)$embedding_), c(100L, 1L))
})
