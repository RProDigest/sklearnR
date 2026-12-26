test_that("StandardScaler matches scikit-learn", {
  scaler <- StandardScaler$new()
  expect_ref(scaler$fit_transform(flowers), "scaler_transform", 1e-12)
  expect_ref(scaler$scale_, "scaler_scale", 1e-12)
  expect_ref(StandardScaler$new()$fit_transform(cbind(1:5, 0.1)),
             "scaler_constant", 1e-12)
})

test_that("PCA matches scikit-learn, including signs", {
  data <- list(iris = flowers, cars = cars, wide = cars[1:6, ])
  for (name in names(data)) {
    X <- data[[name]]
    pca <- PCA$new(if (name == "wide") 5)$fit(X)
    expect_ref(pca$components_, paste0("pca_", name, "_components"))
    expect_ref(pca$transform(X), paste0("pca_", name, "_scores"))
    expect_ref(pca$explained_variance_, paste0("pca_", name, "_variance"))
    expect_ref(pca$explained_variance_ratio_, paste0("pca_", name, "_ratio"))
  }
})

test_that("a fractional n_components keeps the same number as scikit-learn", {
  expected <- ref("pca_fraction")
  for (i in seq_len(nrow(expected))) {
    pca <- PCA$new(expected[i, 1])$fit(flowers)
    expect_equal(pca$n_components_, expected[i, 2])
    expect_identical(ncol(pca$transform(flowers)), as.integer(expected[i, 2]))
  }
})

test_that("invalid n_components is rejected", {
  for (k in list(0, -1, 1.5, 5, NA, "2", 1:2)) {
    expect_error(PCA$new(k)$fit(flowers), "n_components")
  }
})
