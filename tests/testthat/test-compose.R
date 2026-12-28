# ColumnTransformer against data-raw/sklearn_reference_compose.py

compose_data <- utils::read.csv(test_path("fixtures", "compose_data.csv"),
                                stringsAsFactors = FALSE)
compose_names <- utils::read.csv(test_path("fixtures",
                                           "compose_feature_names.csv"),
                                 stringsAsFactors = FALSE)
cX <- compose_data[c("x1", "x2", "vendor", "band")]
filled <- cX
filled$vendor[is.na(filled$vendor)] <- "missing"
names_of <- function(key) compose_names$feature[compose_names$name == key]

expect_compose <- function(ct, key, data = filled) {
  out <- ct$fit_transform(data)
  expect_ref(out, paste0("compose_", key))
  expect_identical(ct$get_feature_names_out(), names_of(key))
  expect_identical(colnames(out), names_of(key))
  expect_equal(ct$transform(data), out)
}

test_that("ColumnTransformer matches scikit-learn", {
  expect_compose(ColumnTransformer$new(list(
    list("num", StandardScaler$new(), c("x1", "x2")),
    list("cat", OneHotEncoder$new(), "vendor")), remainder = "passthrough"),
    "basic")
  expect_compose(make_column_transformer(
    list(StandardScaler$new(), 1:2),
    list(OneHotEncoder$new(), c("vendor", "band")),
    verbose_feature_names_out = FALSE), "make")
  expect_compose(ColumnTransformer$new(list(
    num = list(StandardScaler$new(),
               make_column_selector(dtype_include = "numeric")),
    cat = list(OneHotEncoder$new(),
               make_column_selector(dtype_exclude = "numeric")))), "selector")
  expect_compose(ColumnTransformer$new(
    list(list("cat", OneHotEncoder$new(), "vendor")),
    remainder = StandardScaler$new()), "remainder_est")
  expect_compose(ColumnTransformer$new(list(
    list("num", StandardScaler$new(), "x1"),
    list("cat", OneHotEncoder$new(), "vendor")),
    transformer_weights = c(num = 2, cat = 0.5)), "weights")
  expect_compose(ColumnTransformer$new(list(
    list("num", "passthrough", c("x2", "x1")),
    list("gone", "drop", "band"))), "drop")
})

prep <- function() {
  ColumnTransformer$new(list(
    list("num", StandardScaler$new(), c("x1", "x2")),
    list("cat", Pipeline$new(list(
      SimpleImputer$new(strategy = "most_frequent"),
      OneHotEncoder$new(handle_unknown = "ignore"))), "vendor")))
}

test_that("pipelines inside and around a ColumnTransformer match", {
  expect_compose(prep(), "pipeline_cat", cX)
  ct <- ColumnTransformer$new(list(
    list("num", StandardScaler$new(), c("x1", "x2")),
    list("cat", OneHotEncoder$new(handle_unknown = "ignore"), "vendor")))
  ct$fit(filled[1:30, ])
  expect_ref(ct$transform(filled[31:40, ]), "compose_heldout")
  model <- Pipeline$new(list(prep = prep(), model = LogisticRegression$new()))
  model$fit(cX[1:30, ], compose_data$y[1:30])
  expect_ref(model$predict_proba(cX[31:40, ]), "compose_model_proba", 1e-3)
})

test_that("ColumnTransformer keeps scikit-learn's bookkeeping", {
  ct <- ColumnTransformer$new(list(
    list("num", StandardScaler$new(), c("x1", "x2")),
    list("cat", OneHotEncoder$new(), "vendor")), remainder = "passthrough")
  ct$fit(filled)
  expect_identical(names(ct$named_transformers_),
                   c("num", "cat", "remainder"))
  expect_identical(ct$output_indices_$cat, 3:6)
  expect_identical(ct$output_indices_$remainder, 7L)
  expect_identical(ct$transformers_[[3]][[3]], "band")
  expect_identical(ct$n_features_in_, 4L)
  # columns can come back in another order, found by name
  expect_equal(ct$transform(filled[4:1]), ct$transform(filled))
  expect_error(ct$transform(filled[1:3]), "missing")
  # text passed through gives a data frame
  out <- ColumnTransformer$new(list(list("v", "passthrough", "vendor"),
                                    list("s", StandardScaler$new(), "x1")))$
    fit_transform(filled)
  expect_s3_class(out, "data.frame")
  expect_identical(names(out), c("v__vendor", "s__x1"))
  # a logical selection and a selector by pattern
  expect_identical(make_column_selector(pattern = "^x")(filled), c("x1", "x2"))
  expect_identical(make_column_selector(dtype_include = "character")(filled),
                   "vendor")
  ct2 <- ColumnTransformer$new(list(list("a", "passthrough",
                                         c(TRUE, FALSE, FALSE, TRUE))))
  expect_identical(ct2$fit(filled)$get_feature_names_out(),
                   c("a__x1", "a__band"))
})

test_that("ColumnTransformer settings reach grid search", {
  model <- Pipeline$new(list(prep = prep(), model = LogisticRegression$new()))
  model$set_params(prep__cat__onehotencoder__drop = "first", model__C = 0.5)
  step <- model$steps$prep$params$transformers[[2]][[2]]
  expect_identical(step$steps$onehotencoder$params$drop, "first")
  search <- GridSearchCV$new(model, list(
    prep__cat__onehotencoder__drop = c("first", "if_binary"),
    model__C = c(0.1, 1)), cv = 3)
  search$fit(cX, compose_data$y)
  expect_length(search$cv_results_$mean_test_score, 4)
  ct <- prep()
  ct$set_params(remainder = "passthrough", num = "drop")
  expect_identical(ct$params$remainder, "passthrough")
  expect_error(ct$set_params(nope__x = 1), "no parameter")
  expect_error(ColumnTransformer$new(list(list("a", "passthrough", "x1"),
                                          list("a", "drop", "x2"))), "unique")
  expect_error(make_column_transformer(StandardScaler$new()), "list")
})
