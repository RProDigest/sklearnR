# Sparse coding and dictionary learning

Learn a dictionary whose sparse combinations reconstruct the data, or
code data on a fixed dictionary, following
`sklearn.decomposition.SparseCoder`, `DictionaryLearning` and
`MiniBatchDictionaryLearning`.

## Details

Codes come from `sparse_encode()`'s algorithms, implemented here: least
angle regression (`"lars"`, `"lasso_lars"`), coordinate descent
(`"lasso_cd"`), orthogonal matching pursuit (`"omp"`) and soft
thresholding (`"threshold"`). The lasso codes minimise
\\\frac{1}{2}\\x - D^\top c\\^2 + \alpha\\c\\\_1\\ for each row.

`DictionaryLearning` starts from the SVD of the data (or from
`code_init` and `dict_init`, which are used only when both are given)
and is deterministic, matching scikit-learn.
`MiniBatchDictionaryLearning` is deterministic too when given
`dict_init` and `shuffle = FALSE`; otherwise its randomised SVD start
and the row shuffle come from R's generator. Both redraw an atom that
falls out of use from a random row, as scikit-learn does; a fit in which
that happens is random and agrees with scikit-learn only statistically
(a smaller `alpha` keeps every atom in use).

## Construction

`SparseCoder$new(dictionary, transform_algorithm = "omp", transform_n_nonzero_coefs = NULL, transform_alpha = NULL, split_sign = FALSE, positive_code = FALSE, transform_max_iter = 1000)`

`DictionaryLearning$new(n_components = NULL, alpha = 1, max_iter = 1000, tol = 1e-8, fit_algorithm = "lars", transform_algorithm = "omp", transform_n_nonzero_coefs = NULL, transform_alpha = NULL, code_init = NULL, dict_init = NULL, split_sign = FALSE, random_state = NULL, positive_code = FALSE, positive_dict = FALSE, transform_max_iter = 1000)`

`MiniBatchDictionaryLearning$new(n_components = NULL, alpha = 1, max_iter = 1000, fit_algorithm = "lars", batch_size = 256, shuffle = TRUE, dict_init = NULL, transform_algorithm = "omp", transform_n_nonzero_coefs = NULL, transform_alpha = NULL, split_sign = FALSE, random_state = NULL, positive_code = FALSE, positive_dict = FALSE, transform_max_iter = 1000, tol = 1e-3, max_no_improvement = 10)`

- `dictionary`: the atoms, one row each.

- `fit_algorithm`: `"lars"` or `"cd"`, the lasso solver used while
  learning.

- `transform_algorithm`: `"omp"`, `"lasso_lars"`, `"lasso_cd"`, `"lars"`
  or `"threshold"`. `transform_n_nonzero_coefs` bounds the atoms used by
  `"omp"` and `"lars"` (default a tenth of the features, at least one);
  `transform_alpha` is the penalty of the others (default `alpha`, or 1
  for `SparseCoder`).

- `split_sign`: return the positive and negative parts of the code side
  by side.

- `positive_code`, `positive_dict`: constrain the code or the dictionary
  to be non-negative (not with `"omp"` or `"lars"`).

- `max_no_improvement`: stop after this many mini-batches without a
  better smoothed cost; `tol` stops on a small change of the dictionary.

## Methods

`$fit(X)`, `$transform(X)`, `$fit_transform(X)` (for
`DictionaryLearning` the code found while learning),
`$inverse_transform(code)`, `$set_params(...)`, `$clone()` and, for
`MiniBatchDictionaryLearning`, `$partial_fit(X)`.
`SparseCoder$transform()` needs no fit.

## Fitted attributes

`components_` (the dictionary, one atom per row), `n_components_`
(`SparseCoder`), `error_` and `n_iter_` (`DictionaryLearning`),
`n_iter_` and `n_steps_` (`MiniBatchDictionaryLearning`),
`n_features_in_` and `feature_names_in_`.

## Examples

``` r
X <- scale(as.matrix(iris[1:4]))
dl <- DictionaryLearning$new(n_components = 3, alpha = 1, max_iter = 20,
                             transform_algorithm = "lasso_lars")
code <- dl$fit_transform(X)
mean(code == 0)
#> [1] 0.66
coder <- SparseCoder$new(dl$components_, transform_n_nonzero_coefs = 2)
head(coder$transform(X), 3)
#>           [,1]       [,2]      [,3]
#> [1,]  0.000000 -0.6687079 -2.417758
#> [2,] -2.123739 -0.1081874  0.000000
#> [3,] -2.510062  0.3360768  0.000000
```
