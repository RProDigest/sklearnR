# IncrementalPCA, KernelPCA, TruncatedSVD, FactorAnalysis and FastICA against
# scikit-learn 1.10.0 (data-raw/sklearn_reference_decomp_extra.py)

dx <- function(name) ref(paste0("decomp_extra_", name))
expect_dx <- function(object, name, tolerance = 1e-8) {
  expect_ref(object, paste0("decomp_extra_", name), tolerance)
}
# Flip the signs of the rows (or columns) of `object` to match the reference
align_rows <- function(object, name) {
  expected <- dx(name)
  object * sign(rowSums(object * expected))
}
align_cols <- function(object, name) {
  expected <- dx(name)
  sweep(object, 2, sign(colSums(object * expected)), "*")
}
pop_scale <- function(X) {
  sweep(sweep(X, 2, colMeans(X)), 2,
        apply(X, 2, function(v) sqrt(mean((v - mean(v))^2))), "/")
}
zflowers <- pop_scale(flowers)
centred <- sweep(flowers, 2, colMeans(flowers))
white <- centred %*% solve(chol(crossprod(centred) / 150))

test_that("IncrementalPCA matches scikit-learn batch by batch", {
  m <- IncrementalPCA$new(n_components = 2, batch_size = 40)$fit(flowers)
  for (a in c("components_", "explained_variance_", "explained_variance_ratio_",
              "singular_values_", "mean_", "var_", "noise_variance_",
              "n_samples_seen_")) {
    expect_dx(m[[a]], paste0("ipca_", a), 1e-10)
  }
  expect_dx(m$transform(query), "ipca_transform", 1e-10)
  expect_equal(m$batch_size_, 40)

  w <- IncrementalPCA$new(n_components = 3, whiten = TRUE, batch_size = 10)$fit(cars)
  expect_dx(w$components_, "ipca_white_components", 1e-9)
  expect_dx(w$explained_variance_, "ipca_white_variance", 1e-7)
  expect_dx(w$noise_variance_, "ipca_white_noise", 1e-8)
  Z <- w$transform(cars[1:5, ])
  expect_dx(Z, "ipca_white_transform", 1e-9)
  expect_dx(w$inverse_transform(Z), "ipca_white_inverse", 1e-8)
  expect_dx(w$get_covariance(), "ipca_white_covariance", 1e-6)
  expect_dx(w$get_precision(), "ipca_white_precision", 1e-9)

  p <- IncrementalPCA$new(n_components = 2)
  p$partial_fit(flowers[1:60, ])$partial_fit(flowers[61:150, ])
  expect_dx(p$components_, "ipca_partial_components", 1e-10)
  expect_dx(p$explained_variance_, "ipca_partial_variance", 1e-10)
  expect_dx(p$var_, "ipca_partial_var", 1e-10)
  expect_dx(p$n_samples_seen_, "ipca_partial_seen")
  expect_dx(IncrementalPCA$new()$fit(cars)$explained_variance_,
            "ipca_default_variance", 1e-7)
})

test_that("IncrementalPCA checks its input", {
  expect_error(IncrementalPCA$new(n_components = 5)$fit(flowers), "invalid")
  expect_error(IncrementalPCA$new(n_components = 3)$partial_fit(flowers[1:2, ]),
               "first batch")
  m <- IncrementalPCA$new(n_components = 2)$partial_fit(flowers[1:10, ])
  expect_error(m$partial_fit(flowers[1:10, 1:3]), "Feature")
  m2 <- m$clone()$set_params(batch_size = 75)$fit(flowers)
  expect_equal(m2$batch_size_, 75)
  expect_equal(m$n_samples_seen_, 10)
  expect_error(IncrementalPCA$new(whiten = "yes")$fit(flowers), "TRUE or FALSE")
})

test_that("KernelPCA matches scikit-learn up to eigenvector sign", {
  m <- KernelPCA$new(n_components = 3, kernel = "rbf", gamma = 0.5,
                     fit_inverse_transform = TRUE, alpha = 0.1)$fit(flowers)
  expect_dx(m$eigenvalues_, "kpca_rbf_values", 1e-9)
  expect_dx(align_cols(m$eigenvectors_, "kpca_rbf_vectors"), "kpca_rbf_vectors",
            1e-9)
  # scikit-learn fixes the signs the same way, so no alignment is needed
  expect_dx(m$eigenvectors_, "kpca_rbf_vectors", 1e-9)
  Z <- m$transform(query)
  expect_dx(Z, "kpca_rbf_transform", 1e-9)
  expect_dx(m$inverse_transform(Z), "kpca_rbf_inverse", 1e-7)
  expect_dx(m$fit_transform(flowers)[1:5, ], "kpca_rbf_fit_transform", 1e-9)

  m <- KernelPCA$new(n_components = 4, kernel = "poly", degree = 2, gamma = 0.1,
                     coef0 = 1)$fit(scaled_cars)
  expect_dx(m$eigenvalues_, "kpca_poly_values", 1e-9)
  expect_dx(align_cols(m$transform(scaled_cars[1:5, ]), "kpca_poly_transform"),
            "kpca_poly_transform", 1e-9)
  expect_dx(KernelPCA$new()$fit(scaled_cars)$eigenvalues_, "kpca_linear_values",
            1e-9)
  m <- KernelPCA$new(n_components = 2, kernel = "cosine")$fit(flowers)
  expect_dx(m$eigenvalues_, "kpca_cosine_values", 1e-10)
  expect_dx(align_cols(m$transform(query), "kpca_cosine_transform"),
            "kpca_cosine_transform", 1e-9)
  m <- KernelPCA$new(n_components = 2, kernel = "sigmoid", gamma = 0.01,
                     coef0 = 0)$fit(scaled_cars)
  expect_dx(m$eigenvalues_, "kpca_sigmoid_values", 1e-10)
  expect_dx(align_cols(m$transform(scaled_cars[1:5, ]), "kpca_sigmoid_transform"),
            "kpca_sigmoid_transform", 1e-9)
  rbf <- function(A, B) exp(-0.2 * pairwise_distances(A, B, "sqeuclidean"))
  m <- KernelPCA$new(n_components = 2, kernel = "precomputed")$fit(rbf(flowers, flowers))
  expect_dx(m$eigenvalues_, "kpca_pre_values", 1e-9)
  expect_dx(align_cols(m$transform(rbf(query, flowers)), "kpca_pre_transform"),
            "kpca_pre_transform", 1e-9)
  # a function kernel gives the same as the precomputed one
  f <- KernelPCA$new(n_components = 2, kernel = rbf)$fit(flowers)
  expect_equal(f$eigenvalues_, m$eigenvalues_, tolerance = 1e-10)
  expect_dx(KernelPCA$new(n_components = 6, remove_zero_eig = TRUE)$fit(flowers)$eigenvalues_,
            "kpca_nonzero_values", 1e-9)
})

test_that("KernelPCA checks its input and options", {
  expect_error(KernelPCA$new(kernel = "precomputed", fit_inverse_transform = TRUE)$fit(
    tcrossprod(flowers)), "precomputed")
  expect_error(KernelPCA$new(kernel = "rbf")$inverse_transform(flowers),
               "fit_inverse_transform")
  expect_error(KernelPCA$new(kernel = "chi")$fit(flowers), "kernel must be")
  expect_error(KernelPCA$new(kernel = "precomputed")$fit(flowers), "square")
  m <- KernelPCA$new(n_components = 2, kernel = "rbf", eigen_solver = "randomized",
                     random_state = 1)$fit(flowers)
  e <- KernelPCA$new(n_components = 2, kernel = "rbf", eigen_solver = "arpack")$fit(flowers)
  expect_equal(m$eigenvalues_, e$eigenvalues_, tolerance = 1e-6)
  c2 <- e$clone()$set_params(n_components = 1)$fit(flowers)
  expect_length(c2$eigenvalues_, 1)
  expect_length(e$eigenvalues_, 2)
})

test_that("TruncatedSVD matches scikit-learn", {
  m <- TruncatedSVD$new(n_components = 3, algorithm = "arpack")
  Z <- m$fit_transform(cars)
  expect_dx(m$components_, "tsvd_components", 1e-10)
  expect_dx(m$singular_values_, "tsvd_singular", 1e-9)
  expect_dx(m$explained_variance_, "tsvd_variance", 1e-7)
  expect_dx(m$explained_variance_ratio_, "tsvd_ratio", 1e-10)
  expect_dx(Z[1:5, ], "tsvd_scores", 1e-9)
  expect_equal(m$transform(cars)[1:5, ], Z[1:5, ], tolerance = 1e-10,
               ignore_attr = TRUE)
  expect_equal(m$inverse_transform(Z), Z %*% m$components_)
  r <- TruncatedSVD$new(random_state = 3)$fit(cars)
  expect_lt(max(abs(r$singular_values_ / dx("tsvd_random_singular") - 1)), 1e-8)
  expect_identical(TruncatedSVD$new(random_state = 3)$fit(cars)$components_,
                   r$components_)
  expect_error(TruncatedSVD$new(n_components = 10, algorithm = "arpack")$fit(cars),
               "smaller")
  expect_error(TruncatedSVD$new()$fit(cars[, 1, drop = FALSE]), "two features")
  expect_error(TruncatedSVD$new(algorithm = "lobpcg")$fit(cars), "algorithm")
})

test_that("FactorAnalysis matches scikit-learn up to factor sign", {
  m <- FactorAnalysis$new(n_components = 3, svd_method = "lapack")$fit(scaled_cars)
  expect_dx(align_rows(m$components_, "fa_components"), "fa_components", 1e-9)
  expect_dx(m$noise_variance_, "fa_noise", 1e-9)
  expect_dx(m$loglike_, "fa_loglike", 1e-8)
  expect_dx(m$n_iter_, "fa_n_iter")
  expect_dx(align_cols(m$transform(scaled_cars[1:5, ]), "fa_transform"),
            "fa_transform", 1e-8)
  expect_dx(m$score(scaled_cars), "fa_score", 1e-9)
  expect_dx(m$get_covariance(), "fa_covariance", 1e-9)
  expect_dx(m$get_precision(), "fa_precision", 1e-7)
  for (rotation in c("varimax", "quartimax")) {
    r <- FactorAnalysis$new(n_components = 2, svd_method = "lapack",
                            rotation = rotation)$fit(scaled_cars)
    expect_dx(align_rows(r$components_, paste0("fa_", rotation)),
              paste0("fa_", rotation), 1e-6)
  }
  # with ten features the randomised range finder is exact
  r <- FactorAnalysis$new(n_components = 3)$fit(scaled_cars)
  expect_dx(r$noise_variance_, "fa_random_noise", 1e-8)
  expect_dx(align_rows(r$components_, "fa_random_components"),
            "fa_random_components", 1e-8)
  expect_error(FactorAnalysis$new(rotation = "oblimin")$fit(scaled_cars), "rotation")
  expect_error(FactorAnalysis$new(noise_variance_init = 1:3)$fit(scaled_cars),
               "one value per feature")
  expect_warning(FactorAnalysis$new(max_iter = 1, tol = 0)$fit(scaled_cars),
                 "converge")
})

test_that("FastICA with a given start matches scikit-learn", {
  w_start <- function(k) diag(k) + 0.3 * matrix(0:(k * k - 1), k, byrow = TRUE) / k^2
  cases <- list(
    ica_par = list(n_components = 2),
    ica_def = list(n_components = 3, algorithm = "deflation", fun = "exp"),
    ica_cube = list(n_components = 3, fun = "cube", whiten = "arbitrary-variance",
                    whiten_solver = "eigh"),
    ica_alpha = list(n_components = 3, fun_args = list(alpha = 1.5)),
    ica_nowhite = list(whiten = FALSE))
  for (name in names(cases)) {
    args <- cases[[name]]
    k <- if (is.null(args$n_components)) 4 else args$n_components
    m <- do.call(FastICA$new, c(args, list(w_init = w_start(k), tol = 1e-10,
                                           max_iter = 2000)))
    X <- if (name == "ica_nowhite") white else flowers
    S <- m$fit_transform(X)
    expect_dx(m$components_, paste0(name, "_components"), 1e-7)
    expect_dx(m$mixing_, paste0(name, "_mixing"), 1e-7)
    expect_dx(S[1:5, ], paste0(name, "_sources"), 1e-7)
    expect_dx(m$n_iter_, paste0(name, "_n_iter"))
    back <- S %*% t(m$mixing_)
    if (name != "ica_nowhite") back <- sweep(back, 2, m$mean_, "+")
    expect_equal(m$inverse_transform(S), back, ignore_attr = TRUE)
    if (name != "ica_nowhite") {
      expect_dx(m$mean_, paste0(name, "_mean"), 1e-12)
      expect_dx(m$whitening_, paste0(name, "_whitening"), 1e-9)
      expect_dx(m$transform(query), paste0(name, "_transform"), 1e-7)
    }
  }
})

test_that("FastICA options and seeds", {
  t <- seq(0, 8, length.out = 300)
  S <- cbind(sin(2 * t), sign(sin(3 * t)))
  X <- S %*% matrix(c(1, 0.5, 1, 2), 2)
  a <- FastICA$new(n_components = 2, random_state = 4)$fit(X)
  b <- FastICA$new(n_components = 2, random_state = 4)$fit(X)
  expect_identical(a$components_, b$components_)
  recovered <- abs(cor(a$transform(X), S))
  expect_gt(min(apply(recovered, 1, max)), 0.99)
  cube <- function(x) list(x^3, rowMeans(3 * x^2))
  f <- FastICA$new(n_components = 2, fun = cube, w_init = diag(2))$fit(X)
  g <- FastICA$new(n_components = 2, fun = "cube", w_init = diag(2))$fit(X)
  expect_equal(f$components_, g$components_)
  expect_error(FastICA$new(fun_args = list(alpha = 3))$fit(X), "alpha")
  expect_error(FastICA$new(n_components = 2, w_init = diag(3))$fit(X), "w_init")
  expect_error(FastICA$new(whiten = TRUE)$fit(X), "whiten")
  w <- capture_warnings(FastICA$new(n_components = 2, whiten = FALSE)$fit(X))
  expect_match(w, "Ignoring", all = FALSE)
  expect_warning(FastICA$new(n_components = 2, max_iter = 1, tol = 0,
                             random_state = 0)$fit(X), "converge")
})
