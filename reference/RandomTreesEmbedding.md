# Random trees embedding

Follows `sklearn.ensemble.RandomTreesEmbedding`: grows completely random
trees (extra trees fitted to a uniform random target, one feature tried
per split) and codes each row by the leaf it reaches in every tree, as
one-hot columns. The result is a high-dimensional sparse representation
for linear models. The random stream is R's, so trees agree with
scikit-learn's only statistically.

## Construction

`RandomTreesEmbedding$new(n_estimators = 100, max_depth = 5, min_samples_split = 2, min_samples_leaf = 1, sparse_output = TRUE, n_jobs = NULL, random_state = NULL)`

With `sparse_output = TRUE` the output is a `dgCMatrix` (the 'Matrix'
package must be installed); otherwise a dense matrix. `n_jobs` is
accepted for compatibility; trees are grown one after another.

## Methods

`$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$apply(X)` (the leaf
of each row in each tree, node numbers counting from 1),
`$get_feature_names_out()`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`estimators_`, `n_outputs_` (the number of output columns),
`n_features_in_` and `feature_names_in_`.

## Examples

``` r
emb <- RandomTreesEmbedding$new(n_estimators = 5, max_depth = 2,
                                sparse_output = FALSE, random_state = 0)
dim(emb$fit_transform(iris[1:4]))
#> [1] 150  20
```
