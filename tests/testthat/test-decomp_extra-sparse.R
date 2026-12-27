# Sparse coding, dictionary learning and sparse PCA against scikit-learn
# 1.10.0 (data-raw/sklearn_reference_decomp_extra.py)

dx <- function(name) ref(paste0("decomp_extra_", name))
expect_dx <- function(object, name, tolerance = 1e-8) {
  expect_ref(object, paste0("decomp_extra_", name), tolerance)
}
pop_scale <- function(X) {
  sweep(sweep(X, 2, colMeans(X)), 2,
        apply(X, 2, function(v) sqrt(mean((v - mean(v))^2))), "/")
}
zflowers <- pop_scale(flowers)
D3 <- dx("coder_D3")
D5 <- dx("coder_D5")

test_that("SparseCoder matches scikit-learn for every coding algorithm", {
  cases <- list(
    omp = list(D3, transform_algorithm = "omp", transform_n_nonzero_coefs = 2),
    omp_default = list(D5),
    omp5 = list(D5, transform_n_nonzero_coefs = 3),
    lasso_lars = list(D3, transform_algorithm = "lasso_lars", transform_alpha = 0.5),
    lasso_lars5 = list(D5, transform_algorithm = "lasso_lars", transform_alpha = 0.2),
    lasso_cd = list(D3, transform_algorithm = "lasso_cd", transform_alpha = 0.5),
    lars = list(D3, transform_algorithm = "lars", transform_n_nonzero_coefs = 2),
    lars5 = list(D5, transform_algorithm = "lars", transform_n_nonzero_coefs = 3),
    threshold = list(D5, transform_algorithm = "threshold", transform_alpha = 0.3,
                     positive_code = TRUE),
    lars_pos = list(D3, transform_algorithm = "lasso_lars", transform_alpha = 0.1,
                    positive_code = TRUE),
    cd_pos = list(D3, transform_algorithm = "lasso_cd", transform_alpha = 0.1,
                  positive_code = TRUE),
    split = list(D3, transform_algorithm = "lasso_lars", transform_alpha = 0.3,
                 split_sign = TRUE))
  X <- zflowers[1:20, ]
  for (name in names(cases)) {
    coder <- do.call(SparseCoder$new, cases[[name]])
    expect_dx(coder$transform(X), paste0("coder_", name), 1e-8)
  }
  coder <- SparseCoder$new(D3, transform_algorithm = "lasso_lars",
                           transform_alpha = 0.3, split_sign = TRUE)$fit(X)
  expect_equal(coder$n_components_, 3)
  code <- coder$transform(X)
  plain <- SparseCoder$new(D3, transform_algorithm = "lasso_lars",
                           transform_alpha = 0.3)$transform(X)
  expect_equal(coder$inverse_transform(code), plain %*% D3)
  expect_error(SparseCoder$new(D3)$fit(flowers[, 1:3]), "numbers of features")
  expect_error(SparseCoder$new(D3, transform_algorithm = "omp",
                               positive_code = TRUE)$transform(X), "Positive")
  expect_error(SparseCoder$new(D3, transform_algorithm = "admm")$transform(X),
               "transform_algorithm")
  expect_error(coder$inverse_transform(plain), "columns")
})

test_that("DictionaryLearning matches scikit-learn", {
  m <- DictionaryLearning$new(n_components = 3, alpha = 0.5, max_iter = 60)
  code <- m$fit_transform(zflowers)
  expect_dx(m$components_, "dl_components", 1e-8)
  expect_dx(m$error_, "dl_error", 1e-8)
  expect_dx(m$n_iter_, "dl_n_iter")
  expect_dx(code[1:5, ], "dl_code", 1e-8)
  expect_dx(m$transform(zflowers[1:5, ]), "dl_transform", 1e-8)

  m <- DictionaryLearning$new(n_components = 3, alpha = 0.5, max_iter = 40,
                              fit_algorithm = "cd", code_init = zflowers[, 1:3] / 2,
                              dict_init = D3 * 2,
                              transform_algorithm = "lasso_cd")
  code <- m$fit_transform(zflowers)
  expect_dx(m$components_, "dl_cd_components", 1e-7)
  expect_dx(m$error_, "dl_cd_error", 1e-7)
  expect_dx(code[1:5, ], "dl_cd_code", 1e-7)
  expect_dx(m$transform(zflowers[1:5, ]), "dl_cd_transform", 1e-7)

  m <- DictionaryLearning$new(n_components = 2, alpha = 0.2, max_iter = 30,
                              fit_algorithm = "cd", positive_code = TRUE,
                              positive_dict = TRUE,
                              transform_algorithm = "threshold",
                              transform_alpha = 0.1)$fit(flowers)
  expect_dx(m$components_, "dl_pos_components", 1e-7)
  expect_dx(m$error_, "dl_pos_error", 1e-6)
  expect_dx(m$transform(flowers[1:5, ]), "dl_pos_transform", 1e-7)
  expect_gte(min(m$components_), 0)

  expect_error(DictionaryLearning$new(positive_code = TRUE)$fit(flowers),
               "Positive")
  expect_error(DictionaryLearning$new(fit_algorithm = "omp")$fit(flowers),
               "fit_algorithm")
  small <- m$clone()$set_params(max_iter = 2)$fit(flowers)
  expect_equal(small$n_iter_, 2)
  expect_equal(m$n_iter_, length(m$error_))
})

test_that("MiniBatchDictionaryLearning matches scikit-learn from a given start", {
  m <- MiniBatchDictionaryLearning$new(n_components = 3, alpha = 0.5,
                                       batch_size = 30, shuffle = FALSE,
                                       dict_init = D3, max_iter = 5,
                                       transform_algorithm = "lasso_lars")
  m$fit(zflowers)
  expect_dx(m$components_, "mbdl_components", 1e-8)
  expect_dx(c(m$n_iter_, m$n_steps_), "mbdl_steps")
  expect_dx(m$transform(zflowers[1:5, ]), "mbdl_transform", 1e-8)

  p <- MiniBatchDictionaryLearning$new(n_components = 3, alpha = 0.5,
                                       dict_init = D3, fit_algorithm = "cd")
  p$partial_fit(zflowers[1:50, ])$partial_fit(zflowers[51:150, ])
  expect_dx(p$components_, "mbdl_partial_components", 1e-8)
  expect_dx(p$n_steps_, "mbdl_partial_steps")
})

test_that("MiniBatchDictionaryLearning with a random start is reproducible and good", {
  skip_on_cran()
  fit <- function(seed) {
    MiniBatchDictionaryLearning$new(n_components = 3, alpha = 0.5,
                                    batch_size = 30, random_state = seed,
                                    max_iter = 20)$fit(zflowers)
  }
  a <- fit(1)
  expect_identical(fit(1)$components_, a$components_)
  code <- SparseCoder$new(a$components_, transform_algorithm = "lasso_lars",
                          transform_alpha = 0.5)$transform(zflowers)
  cost <- 0.5 * sum((zflowers - code %*% a$components_)^2) + 0.5 * sum(abs(code))
  expect_lt(cost, 1.05 * dx("mbdl_random_cost"))
})

test_that("SparsePCA matches scikit-learn", {
  m <- SparsePCA$new(n_components = 3, alpha = 1)$fit(scaled_cars)
  expect_dx(m$components_, "spca_components", 1e-8)
  expect_dx(m$error_, "spca_error", 1e-8)
  expect_dx(m$n_iter_, "spca_n_iter")
  Z <- m$transform(scaled_cars[1:5, ])
  expect_dx(Z, "spca_transform", 1e-8)
  expect_dx(m$inverse_transform(Z), "spca_inverse", 1e-8)

  V0 <- D3[1:2, rep(1:4, each = 3)][, 1:10]
  m <- SparsePCA$new(n_components = 2, alpha = 0.5, method = "cd",
                     U_init = scaled_cars[, 1:2] / 3, V_init = V0,
                     max_iter = 200)$fit(scaled_cars)
  expect_dx(m$components_, "spca_cd_components", 1e-7)
  expect_dx(m$error_, "spca_cd_error", 1e-7)
  expect_error(SparsePCA$new(method = "omp")$fit(scaled_cars), "method")
})

test_that("MiniBatchSparsePCA matches scikit-learn without shuffling", {
  m <- MiniBatchSparsePCA$new(n_components = 3, alpha = 1, shuffle = FALSE,
                              max_iter = 10)$fit(scaled_cars)
  expect_dx(m$components_, "mbspca_components", 1e-8)
  expect_dx(m$n_iter_, "mbspca_n_iter")
  expect_dx(m$transform(scaled_cars[1:5, ]), "mbspca_transform", 1e-8)
  a <- MiniBatchSparsePCA$new(n_components = 3, random_state = 2,
                              max_iter = 10)$fit(scaled_cars)
  b <- a$clone()$fit(scaled_cars)
  expect_identical(a$components_, b$components_)
  expect_equal(unname(rowSums(a$components_^2)), rep(1, 3))
})
