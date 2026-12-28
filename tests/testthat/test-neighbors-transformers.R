# Sample weights, neighbour graphs, NCA and RandomTreesEmbedding against
# data-raw/sklearn_reference_compose.py

pop_scale <- function(X) {
  sweep(sweep(X, 2, colMeans(X)), 2,
        apply(X, 2, function(v) sqrt(mean((v - mean(v))^2))), "/")
}
Xs <- pop_scale(flowers)
q10 <- Xs[seq(1, 150, 10), ]
wc <- seq_len(32) %% 4 + 0.5
wi <- rep(c(1, 2, 3), 50)

test_that("sample_weight matches scikit-learn", {
  fit <- LinearRegression$new()$fit(cars, mpg, sample_weight = wc)
  expect_ref(fit$coef_, "compose_sw_linear_coef", 1e-7)
  expect_ref(fit$intercept_, "compose_sw_linear_intercept", 1e-7)
  r <- Ridge$new(alpha = 2)$fit(cars, mpg, sample_weight = wc)
  expect_ref(r$coef_, "compose_sw_ridge_coef", 1e-7)
  expect_ref(r$intercept_, "compose_sw_ridge_intercept", 1e-7)
  expect_ref(r$score(cars, mpg, sample_weight = wc), "compose_sw_ridge_score")
  t <- DecisionTreeRegressor$new(max_depth = 3, random_state = 0)
  t$fit(cars[, c("qsec", "drat")], mpg, sample_weight = wc)
  expect_ref(t$predict(cars[, c("qsec", "drat")]), "compose_sw_tree_reg")
  t <- DecisionTreeClassifier$new(max_depth = 3, random_state = 0)
  t$fit(flowers, species, sample_weight = wi)
  expect_ref(t$predict_proba(flowers), "compose_sw_tree_cls")
  # unit weights change nothing; weights of 2 equal repeated rows
  expect_equal(Ridge$new()$fit(cars, mpg, sample_weight = rep(1, 32))$coef_,
               Ridge$new()$fit(cars, mpg)$coef_)
  w2 <- rep(c(2, 1), 16)
  twice <- c(seq_len(32), which(w2 == 2))
  expect_equal(LinearRegression$new()$fit(cars, mpg, sample_weight = w2)$coef_,
               LinearRegression$new()$fit(cars[twice, ], mpg[twice])$coef_)
  e <- ExtraTreesRegressor$new(n_estimators = 3, random_state = 1)
  expect_silent(e$fit(cars, mpg, sample_weight = wc))
  expect_error(KMeans$new(2)$fit(cars, sample_weight = wc),
               "does not take sample_weight")
  expect_error(Ridge$new()$fit(cars, mpg, sample_weight = -wc), "non-negative")
})

test_that("neighbour transformers match scikit-learn", {
  skip_if_not_installed("Matrix")
  dense <- function(m) as.matrix(m)
  g <- KNeighborsTransformer$new(n_neighbors = 4)$fit(Xs)$transform(q10)
  expect_s4_class(g, "dgCMatrix")
  expect_ref(dense(g), "compose_knt_distance", 1e-7)
  expect_identical(length(g@x), 5L * 15L)   # n_neighbors + 1 per row
  expect_ref(dense(KNeighborsTransformer$new(n_neighbors = 4,
                                             mode = "connectivity")$
                     fit(Xs)$transform(q10)), "compose_knt_connectivity")
  # For query row 9, training rows 54 and 90 are at the same Manhattan
  # distance in theory and only one of them fits in the graph. Rounding picks
  # one on the machine that wrote the scikit-learn results and the other on
  # macOS, so that row is compared by its sorted distances.
  man <- dense(KNeighborsTransformer$new(n_neighbors = 3,
                                         metric = "manhattan")$
                 fit(Xs)$transform(q10))
  man_ref <- ref("compose_knt_manhattan")
  expect_identical(dim(unname(man)), dim(man_ref))
  expect_lt(max(abs(unname(man)[-9, ] - man_ref[-9, ])), 1e-7)
  expect_lt(max(abs(sort(man[9, ]) - sort(man_ref[9, ]))), 1e-7)
  expect_identical(sum(man[9, c(54, 90)] > 0), 1L)
  expect_ref(dense(RadiusNeighborsTransformer$new(radius = 0.6)$fit(Xs)$
                     transform(q10)), "compose_rnt_distance", 1e-7)
  expect_ref(dense(RadiusNeighborsTransformer$new(radius = 0.6,
                                                  mode = "connectivity")$
                     fit(Xs)$transform(q10)), "compose_rnt_connectivity")
  expect_error(KNeighborsTransformer$new(mode = "x")$fit(Xs), "mode")
})

test_that("NCA matches scikit-learn from the same start", {
  nca <- NeighborhoodComponentsAnalysis$new(init = "identity")$fit(Xs, species)
  expect_ref(nca$components_, "compose_nca_identity", 1e-5)
  # the map matches; the iteration count can differ by one at the stop
  expect_lte(abs(nca$n_iter_ - ref("compose_nca_identity_iter")), 1)
  start <- rbind(c(1, 0.5, -0.5, 0.2), c(0.1, -1, 0.3, 0.8))
  nca <- NeighborhoodComponentsAnalysis$new(n_components = 2, init = start,
                                            max_iter = 100)$fit(Xs, species)
  expect_ref(nca$components_, "compose_nca_matrix", 1e-5)
  expect_ref(nca$transform(q10), "compose_nca_matrix_transform", 1e-5)
  expect_identical(nca$get_feature_names_out(),
                   c("neighborhoodcomponentsanalysis0",
                     "neighborhoodcomponentsanalysis1"))
  nca <- NeighborhoodComponentsAnalysis$new(init = "identity", tol = 1e-8)
  expect_ref(nca$fit(pop_scale(cars), cars[, "cyl"])$components_,
             "compose_nca_cars", 1e-4)
  for (init in c("auto", "pca", "lda", "random")) {
    m <- NeighborhoodComponentsAnalysis$new(n_components = 2, init = init,
                                            random_state = 1)
    expect_identical(dim(m$fit_transform(Xs, species)), c(150L, 2L))
  }
  warm <- NeighborhoodComponentsAnalysis$new(init = "identity", max_iter = 5,
                                             warm_start = TRUE)
  first <- warm$fit(Xs, species)$components_
  expect_false(isTRUE(all.equal(warm$fit(Xs, species)$components_, first)))
})

test_that("RandomTreesEmbedding codes every row by one leaf per tree", {
  e <- RandomTreesEmbedding$new(n_estimators = 6, max_depth = 3,
                                sparse_output = FALSE, random_state = 0)
  E <- e$fit_transform(Xs)
  expect_true(all(rowSums(E) == 6))
  expect_lte(ncol(E), 6 * 2^3)
  expect_identical(colnames(E), e$get_feature_names_out())
  expect_equal(e$transform(Xs), E)
  expect_identical(dim(e$apply(Xs)), c(150L, 6L))
  again <- RandomTreesEmbedding$new(n_estimators = 6, max_depth = 3,
                                    sparse_output = FALSE, random_state = 0)
  expect_identical(again$fit_transform(Xs), E)
  skip_if_not_installed("Matrix")
  S <- RandomTreesEmbedding$new(n_estimators = 6, max_depth = 3,
                                random_state = 0)$fit_transform(Xs)
  expect_s4_class(S, "dgCMatrix")
  expect_equal(unname(as.matrix(S)), unname(E))
  # an embedding feeds a linear model, as in scikit-learn's examples
  model <- Pipeline$new(list(
    RandomTreesEmbedding$new(n_estimators = 10, max_depth = 3,
                             random_state = 0),
    LogisticRegression$new()))
  expect_gt(model$fit(Xs, species)$score(Xs, species), 0.9)
})
