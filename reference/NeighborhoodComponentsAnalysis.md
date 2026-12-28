# Neighbourhood components analysis

Learns a linear map that makes nearest-neighbour classification work
well, following `sklearn.neighbors.NeighborhoodComponentsAnalysis`: it
maximises the expected number of rows whose stochastic nearest neighbour
has the same class, with L-BFGS-B (the same port of SciPy's routine that
[MLPClassifier](https://rprodigest.github.io/sklearnR/reference/mlp.md)
uses). Started from the same matrix, the map matches scikit-learn's.

## Construction

`NeighborhoodComponentsAnalysis$new(n_components = NULL, init = "auto", warm_start = FALSE, max_iter = 50, tol = 1e-5, random_state = NULL)`

- `init`: `"auto"`, `"pca"`, `"lda"`, `"identity"`, `"random"` or a
  matrix with `n_components` rows and one column per feature. `"auto"`
  chooses `"lda"` when `n_components` is at most the number of classes
  minus one, `"pca"` when it is below the number of features and
  `"identity"` otherwise, as scikit-learn does. The PCA start uses
  sklearnR's
  [PCA](https://rprodigest.github.io/sklearnR/reference/PCA.md) and the
  LDA start the discriminant directions (eigenvectors of the inverse
  within-class scatter times the between-class scatter), so they can
  differ from scikit-learn's in sign or scale and lead to another
  optimum; `"identity"` and a given matrix match it exactly.

## Methods

`$fit(X, y)`, `$transform(X)`, `$fit_transform(X, y)`,
`$get_feature_names_out()`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`components_` (the map, one row per output dimension), `n_iter_`,
`n_features_in_` and `feature_names_in_`.

## Examples

``` r
nca <- NeighborhoodComponentsAnalysis$new(n_components = 2, init = "identity",
                                          random_state = 0)
Z <- nca$fit_transform(scale(iris[1:4]), iris$Species)
head(Z)
#>      neighborhoodcomponentsanalysis0 neighborhoodcomponentsanalysis1
#> [1,]                       -211.1209                        159.3525
#> [2,]                       -195.6042                        146.8916
#> [3,]                       -195.1838                        149.3097
#> [4,]                       -171.5041                        133.7443
#> [5,]                       -206.5851                        157.7337
#> [6,]                       -196.4920                        148.0623
```
