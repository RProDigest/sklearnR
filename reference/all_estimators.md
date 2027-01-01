# List the package's estimators

Returns every estimator, or those of some types, following
`sklearn.utils.all_estimators()`. Use it to try many models in one loop.

## Usage

``` r
all_estimators(type_filter = NULL)
```

## Arguments

- type_filter:

  `NULL` for every estimator, or one or more of `"classifier"`,
  `"regressor"`, `"cluster"` and `"transformer"`.

## Value

A named list of constructors in alphabetical order. Build one with
`$new()`.

## Details

An estimator can have more than one type, as in scikit-learn: `KMeans`
is a clusterer and a transformer. Some, such as
[Pipeline](https://rprodigest.github.io/sklearnR/reference/Pipeline.md)
and `VotingClassifier`, cannot be built without arguments.

## Examples

``` r
names(all_estimators("cluster"))
#>  [1] "AffinityPropagation"     "AgglomerativeClustering"
#>  [3] "Birch"                   "BisectingKMeans"        
#>  [5] "DBSCAN"                  "FeatureAgglomeration"   
#>  [7] "HDBSCAN"                 "KMeans"                 
#>  [9] "MeanShift"               "MiniBatchKMeans"        
#> [11] "OPTICS"                  "SpectralClustering"     
models <- all_estimators("classifier")[c("GaussianNB", "LogisticRegression")]
vapply(models, function(m) {
  mean(cross_val_score(m$new(), iris[1:4], iris$Species))
}, numeric(1))
#>         GaussianNB LogisticRegression 
#>          0.9533333          0.9733333 
```
