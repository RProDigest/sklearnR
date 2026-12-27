# NMF, MiniBatchNMF and LatentDirichletAllocation against scikit-learn 1.10.0
# (data-raw/sklearn_reference_decomp_extra.py)

dx <- function(name) ref(paste0("decomp_extra_", name))
expect_dx <- function(object, name, tolerance = 1e-8) {
  expect_ref(object, paste0("decomp_extra_", name), tolerance)
}
counts <- as.matrix(utils::read.csv(test_path("fixtures", "decomp_extra_counts.csv")))

test_that("NMF matches scikit-learn from the SVD starts", {
  cases <- list(
    nmf_cd = list(n_components = 2, init = "nndsvd", tol = 1e-6, max_iter = 2000),
    nmf_cd_pen = list(n_components = 3, init = "nndsvda", alpha_W = 0.01,
                      l1_ratio = 0.5, tol = 1e-6, max_iter = 2000),
    nmf_mu = list(n_components = 2, init = "nndsvda", solver = "mu", max_iter = 300),
    nmf_kl = list(n_components = 2, init = "nndsvda", solver = "mu",
                  beta_loss = "kullback-leibler", max_iter = 300),
    nmf_is = list(n_components = 2, init = "nndsvda", solver = "mu",
                  beta_loss = "itakura-saito", max_iter = 300),
    nmf_beta = list(n_components = 2, init = "nndsvda", solver = "mu",
                    beta_loss = 1.5, alpha_W = 0.001, alpha_H = 0.002,
                    l1_ratio = 0.3, max_iter = 300))
  for (name in names(cases)) {
    m <- do.call(NMF$new, cases[[name]])
    W <- suppressWarnings(m$fit_transform(flowers))
    expect_dx(m$components_, paste0(name, "_components"), 1e-7)
    expect_dx(W[1:5, ], paste0(name, "_W"), 1e-7)
    expect_dx(m$reconstruction_err_, paste0(name, "_err"), 1e-8)
    expect_dx(m$n_iter_, paste0(name, "_n_iter"))
    expect_dx(suppressWarnings(m$transform(query)), paste0(name, "_transform"), 1e-7)
  }
  W0 <- matrix(0.5 + (0:299) / 1000, 150, 2, byrow = TRUE)
  H0 <- rbind(c(1, 0.5, 2, 0.3), c(0.2, 1, 0.1, 0.8))
  m <- NMF$new(n_components = 2, init = "custom", tol = 1e-6, max_iter = 2000)
  expect_dx(m$fit_transform(flowers, W = W0, H = H0)[1:5, ], "nmf_custom_W", 1e-7)
  expect_dx(m$components_, "nmf_custom_components", 1e-7)
  expect_equal(m$inverse_transform(m$transform(flowers[1:3, ])),
               m$transform(flowers[1:3, ]) %*% m$components_)
})

test_that("NMF with random starts is reproducible and as good as scikit-learn", {
  skip_on_cran()
  for (init in c("random", "nndsvdar")) {
    fit <- function() NMF$new(n_components = 2, init = init, random_state = 3,
                              tol = 1e-6, max_iter = 2000)$fit(flowers)
    a <- fit()
    expect_identical(fit()$components_, a$components_)
    expect_lt(a$reconstruction_err_, 1.02 * dx(paste0("nmf_", init, "_err")))
  }
  s <- NMF$new(n_components = 2, shuffle = TRUE, random_state = 1, tol = 1e-6,
               max_iter = 2000)$fit(flowers)
  expect_lt(s$reconstruction_err_, 1.02 * dx("nmf_cd_err"))
})

test_that("NMF checks its input and options", {
  expect_error(NMF$new()$fit(-flowers), "Negative")
  expect_error(NMF$new(solver = "cd", beta_loss = "kullback-leibler")$fit(flowers),
               "frobenius")
  expect_error(NMF$new(solver = "mu", beta_loss = "itakura-saito")$fit(counts),
               "zeros")
  expect_error(NMF$new(init = "custom")$fit(flowers), "needs H")
  expect_error(NMF$new(n_components = 6, init = "nndsvd")$fit(flowers),
               "n_components")
  expect_warning(NMF$new(solver = "mu", init = "nndsvd", max_iter = 500)$fit(flowers),
                 "cannot update zeros")
  expect_warning(NMF$new(n_components = 2, max_iter = 2)$fit(flowers), "Maximum")
  m <- NMF$new(n_components = 2, max_iter = 2000)$fit(flowers)
  expect_equal(m$n_components_, 2)
  expect_equal(suppressWarnings(m$clone()$set_params(n_components = 1)$fit(flowers))$n_components_, 1)
  expect_equal(NMF$new(max_iter = 2000)$fit(flowers)$n_components_, 4)
})

test_that("MiniBatchNMF matches scikit-learn", {
  cases <- list(
    mbnmf = list(n_components = 2, batch_size = 32, max_iter = 30),
    mbnmf_kl = list(n_components = 2, batch_size = 32, max_iter = 30,
                    beta_loss = "kullback-leibler"),
    mbnmf_fresh = list(n_components = 2, batch_size = 50, max_iter = 20,
                       fresh_restarts = TRUE))
  for (name in names(cases)) {
    m <- do.call(MiniBatchNMF$new, cases[[name]])
    W <- suppressWarnings(m$fit_transform(flowers))
    expect_dx(m$components_, paste0(name, "_components"), 1e-8)
    expect_dx(W[1:5, ], paste0(name, "_W"), 1e-8)
    expect_dx(m$reconstruction_err_, paste0(name, "_err"), 1e-8)
    expect_dx(c(m$n_iter_, m$n_steps_), paste0(name, "_steps"))
    expect_dx(m$transform(query), paste0(name, "_transform"), 1e-8)
  }
  p <- MiniBatchNMF$new(n_components = 2)
  p$partial_fit(flowers[1:75, ])$partial_fit(flowers[76:150, ])
  expect_dx(p$components_, "mbnmf_partial_components", 1e-8)
  expect_dx(p$n_steps_, "mbnmf_partial_steps")
  expect_error(p$partial_fit(flowers[, 1:2]), "Feature")
  expect_error(MiniBatchNMF$new(forget_factor = 2)$fit(flowers), "forget_factor")
})

test_that("LatentDirichletAllocation matches scikit-learn given its topics", {
  m <- LatentDirichletAllocation$new(n_components = 3, max_iter = 1,
                                     random_state = 0)$fit(counts)
  m$components_ <- dx("lda_components")
  m$exp_dirichlet_component_ <- dx("lda_exp_dirichlet")
  expect_dx(m$transform(counts[1:5, ]), "lda_transform", 1e-9)
  expect_dx(m$transform(counts[1:5, ], normalize = FALSE), "lda_raw", 1e-8)
  expect_dx(m$score(counts), "lda_score", 1e-7)
  expect_dx(m$perplexity(counts), "lda_perplexity", 1e-9)
  expect_dx(exp(dc_dirichlet_expectation(m$components_)), "lda_exp_dirichlet",
            1e-12)
})

test_that("LatentDirichletAllocation fits are reproducible and as good as scikit-learn", {
  skip_on_cran()
  # Both implementations sometimes settle with one topic left empty (about 3%
  # higher perplexity on these counts), so the comparisons allow 5%.
  fit <- function(...) LatentDirichletAllocation$new(n_components = 3,
                                                     random_state = 0, ...)$fit(counts)
  a <- fit(max_iter = 30)
  expect_identical(fit(max_iter = 30)$components_, a$components_)
  expect_equal(a$n_iter_, 30)
  expect_equal(a$bound_, a$perplexity(counts))
  expect_lt(abs(a$perplexity(counts) / dx("lda_perplexity") - 1), 0.05)
  theta <- a$transform(counts)
  expect_equal(rowSums(theta), rep(1, nrow(counts)))
  o <- fit(learning_method = "online", batch_size = 20, max_iter = 20)
  expect_lt(abs(o$perplexity(counts) / dx("lda_online_perplexity") - 1), 0.05)
  e <- fit(max_iter = 200, evaluate_every = 1, perp_tol = 0.01)
  expect_lt(e$n_iter_, 200)
  expect_lt(abs(e$perplexity(counts) / dx("lda_eval_perplexity") - 1), 0.05)
  p <- LatentDirichletAllocation$new(n_components = 3, total_samples = 80,
                                     random_state = 0)
  for (i in 1:10) p$partial_fit(counts[1:40, ])$partial_fit(counts[41:80, ])
  expect_equal(p$n_batch_iter_, 21)
  expect_lt(abs(p$perplexity(counts) / dx("lda_partial_perplexity") - 1), 0.05)
  q <- LatentDirichletAllocation$new(n_components = 3, total_samples = 80,
                                     random_state = 0)
  for (i in 1:10) q$partial_fit(counts[1:40, ])$partial_fit(counts[41:80, ])
  expect_identical(q$components_, p$components_)
  expect_error(LatentDirichletAllocation$new()$fit(-counts), "Negative")
  expect_error(LatentDirichletAllocation$new(learning_method = "gibbs")$fit(counts),
               "learning_method")
  expect_equal(a$clone()$set_params(n_components = 2, max_iter = 2)$fit(counts)$
                 components_ |> nrow(), 2)
})
