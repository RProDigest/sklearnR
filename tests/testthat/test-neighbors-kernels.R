test_that("neighbour models match scikit-learn", {
  expect_ref(KNeighborsClassifier$new()$fit(flowers, species)$
               predict_proba(query), "knn_proba")
  expect_ref(KNeighborsClassifier$new(7, weights = "distance")$
               fit(flowers, species)$predict_proba(query),
             "knn_distance_proba", 1e-10)
  expect_ref(KNeighborsRegressor$new(3)$fit(scaled_cars, mpg)$
               predict(scaled_cars[1:8, ] + 0.01), "knn_regress")
  expect_ref(RadiusNeighborsRegressor$new(radius = 2.5)$fit(scaled_cars, mpg)$
               predict(scaled_cars[1:8, ] + 0.01), "radius_regress", 1e-10)
  expect_ref(RadiusNeighborsClassifier$new(radius = 0.8)$fit(flowers, species)$
               predict_proba(query), "radius_proba")
  centroid <- NearestCentroid$new()$fit(flowers, species)$predict(query)
  expect_ref(match(centroid, levels(species)) - 1, "centroid_predict")
})

test_that("NearestCentroid scores match scikit-learn", {
  m <- NearestCentroid$new()$fit(flowers, species)
  expect_ref(m$within_class_std_dev_, "centroid_spread", 1e-12)
  expect_ref(m$decision_function(query), "centroid_decision", 1e-10)
  expect_ref(m$predict_proba(query), "centroid_proba", 1e-10)
  two <- versicolor_virginica
  m$fit(flowers[two, ], species[two])
  expect_ref(m$decision_function(flowers[two, ]), "centroid_binary_decision",
             1e-10)
  expect_ref(m$predict_proba(flowers[two, ]), "centroid_binary_proba", 1e-10)
  constant <- m$fit(cbind(flowers, 1), species)$predict_proba(cbind(query, 1))
  expect_ref(constant, "centroid_proba", 1e-10)
})

test_that("NearestCentroid scores need the Euclidean metric", {
  m <- NearestCentroid$new()
  expect_error(m$predict_proba(query), "Call fit first")
  m$set_params(metric = "manhattan")
  expect_null(m$predict_proba)
  expect_null(m$clone()$decision_function)
  expect_gt(m$fit(flowers, species)$score(flowers, species), 0.9)
})

test_that("neighbour searches return distances and 1-based indices", {
  nn <- NearestNeighbors$new(n_neighbors = 2)$fit(flowers)
  hit <- nn$kneighbors(flowers[1:2, ] + 0.001)
  expect_identical(hit$indices[, 1], 1:2)
  self <- nn$kneighbors()
  expect_false(any(self$indices[, 1] == seq_len(150)))
  r <- nn$radius_neighbors(flowers[1, , drop = FALSE], radius = 0.2)
  expect_true(1 %in% r$indices[[1]])
  expect_error(RadiusNeighborsClassifier$new(radius = 0.01)$
                 fit(flowers, species)$predict(flowers[1, , drop = FALSE] + 5),
               "No neighbours")
})

test_that("KernelRidge matches scikit-learn", {
  for (kernel in c("rbf", "poly", "laplacian")) {
    m <- KernelRidge$new(kernel = kernel, alpha = 0.3)$fit(scaled_cars, mpg)
    expect_ref(m$predict(scaled_cars), paste0("kernelridge_", kernel), 1e-9)
  }
})

test_that("support vector machines match scikit-learn's libsvm", {
  skip_if_not_installed("e1071")
  expect_ref(SVC$new()$fit(flowers, species)$decision_function(flowers),
             "svc_decision", 1e-6)
  expect_ref(SVC$new(kernel = "poly", decision_function_shape = "ovo",
                     C = 0.5)$fit(flowers, species)$decision_function(flowers),
             "svc_ovo", 1e-6)
  two <- versicolor_virginica
  binary <- SVC$new(kernel = "linear")$fit(flowers[two, ], species[two])
  expect_ref(binary$decision_function(flowers[two, ]), "svc_binary", 1e-6)
  expect_identical(binary$predict(flowers[two, ]),
                   levels(species)[2:3][(binary$decision_function(
                     flowers[two, ]) > 0) + 1])
  expect_ref(NuSVC$new(nu = 0.3)$fit(flowers, species)$
               decision_function(flowers), "nusvc_decision", 1e-6)
  expect_ref(SVR$new(C = 10)$fit(scaled_cars, mpg)$predict(scaled_cars),
             "svr_predict", 1e-6)
  expect_ref(NuSVR$new(C = 10)$fit(scaled_cars, mpg)$predict(scaled_cars),
             "nusvr_predict", 1e-6)
  one <- OneClassSVM$new(nu = 0.2)$fit(flowers)
  expect_ref(one$decision_function(flowers), "oneclass_decision", 1e-6)
  expect_setequal(unique(one$predict(flowers)), c(-1L, 1L))
  p <- SVC$new(probability = TRUE, random_state = 1)$fit(flowers, species)$
    predict_proba(flowers[c(1, 51, 101), ])
  expect_equal(unname(rowSums(p)), rep(1, 3))
  expect_error(SVC$new()$fit(flowers, species)$predict_proba(flowers),
               "probability = TRUE")
})

test_that("Gaussian processes match scikit-learn", {
  x <- matrix(seq(0, 5, length.out = 12))
  grid <- matrix(seq(-0.5, 5.5, length.out = 9))
  gp <- GaussianProcessRegressor$new()$fit(x, sin(x[, 1]))
  expect_ref(gp$predict(grid), "gp_mean", 1e-5)
  expect_ref(gp$predict_std(grid), "gp_std", 1e-5)
  expect_ref(gp$log_marginal_likelihood(), "gp_lml", 1e-4)
  fixed <- GaussianProcessRegressor$new(optimizer = NULL)$fit(x, sin(x[, 1]))
  expect_equal(unname(fixed$kernel_[1:2]), c(1, 1))
  expect_equal(fixed$predict(x), sin(x[, 1]), tolerance = 1e-6)
})

test_that("PLSRegression and IsotonicRegression match scikit-learn", {
  pls <- PLSRegression$new(n_components = 3)$fit(cars, mpg)
  expect_ref(pls$coef_, "pls_coef", 1e-10)
  expect_ref(pls$transform(cars), "pls_scores", 1e-10)
  pls2 <- PLSRegression$new()$fit(wt_hp, cars[, c("qsec", "cyl")])
  expect_ref(pls2$coef_, "pls2_coef", 1e-10)
  expect_ref(pls2$predict(wt_hp), "pls2_predict", 1e-10)
  x <- c(1, 2, 2, 3, 4, 5, 6, 7, 8, 8)
  y <- c(1, 3, 2, 2, 4, 3.5, 7, 6, 5, 9)
  iso <- IsotonicRegression$new()$fit(x, y)
  expect_ref(iso$predict(c(1, 1.5, 2, 4.5, 7.9, 8)), "isotonic")
  expect_ref(IsotonicRegression$new(increasing = FALSE)$fit(x, -y)$predict(x),
             "isotonic_down")
  expect_true(is.nan(iso$predict(20)))
  expect_equal(IsotonicRegression$new(out_of_bounds = "clip")$fit(x, y)$
                 predict(20), max(iso$y_thresholds_))
})
