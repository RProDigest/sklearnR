test_that("KMeans matches scikit-learn from given centres", {
  m <- KMeans$new(3, init = flowers[c(1, 51, 101), ])$fit(flowers)
  expect_ref(m$cluster_centers_, "kmeans_centres", 1e-12)
  expect_ref(m$labels_, "kmeans_labels")
  expect_ref(m$inertia_, "kmeans_inertia", 1e-9)
  expect_identical(m$predict(flowers), m$labels_)
  expect_equal(m$score(flowers), -m$inertia_)
  expect_identical(dim(m$transform(flowers)), c(150L, 3L))
})

test_that("seeded k-means variants find the iris groups", {
  ref_labels <- ref("kmeans_labels")
  for (new in list(KMeans$new, MiniBatchKMeans$new, BisectingKMeans$new)) {
    a <- new(n_clusters = 3, random_state = 0)$fit(flowers)
    b <- new(n_clusters = 3, random_state = 0)$fit(flowers)
    expect_identical(a$labels_, b$labels_)
    expect_gt(mean(apply(table(a$labels_, ref_labels), 1, max)) / 50, 0.85)
  }
})

test_that("density and mean-shift clustering match scikit-learn", {
  expect_ref(DBSCAN$new()$fit(flowers)$labels_, "dbscan_labels")
  expect_ref(DBSCAN$new(eps = 1.5, min_samples = 3)$fit(scaled_cars)$labels_,
             "dbscan_scaled")
  expect_ref(estimate_bandwidth(flowers), "bandwidth", 1e-12)
  ms <- MeanShift$new()$fit(flowers)
  expect_ref(ms$cluster_centers_, "meanshift_centres", 1e-12)
  expect_ref(ms$labels_, "meanshift_labels")
  ap <- AffinityPropagation$new(random_state = 0)$fit(scaled_cars)
  expect_ref(ap$labels_, "affinity_labels")
})

test_that("hierarchical and spectral clustering give scikit-learn's groups", {
  for (linkage in c("ward", "complete", "average", "single")) {
    labels <- AgglomerativeClustering$new(4, linkage = linkage)$
      fit_predict(flowers)
    expect_true(same_partition(labels, ref(paste0("agglo_", linkage))))
  }
  cut <- AgglomerativeClustering$new(NULL, distance_threshold = 3)$fit(flowers)
  expect_true(same_partition(cut$labels_, ref("agglo_threshold")))
  fa <- FeatureAgglomeration$new(3)$fit(scaled_cars)
  expect_true(same_partition(fa$labels_, ref("feature_agglo")))
  expect_identical(dim(fa$transform(scaled_cars)), c(32L, 3L))
  sc <- SpectralClustering$new(3, random_state = 0)$fit(flowers)
  expect_true(same_partition(sc$labels_, ref("spectral")))
  expect_error(AgglomerativeClustering$new(linkage = "ward",
                                           metric = "manhattan")$fit(flowers),
               "euclidean")
})
