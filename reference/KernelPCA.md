# Kernel principal component analysis

Principal component analysis in a kernel feature space, following
`sklearn.decomposition.KernelPCA`: the centred kernel matrix is
eigendecomposed, each eigenvector is signed so that its entry of largest
absolute value is positive, and an optional kernel ridge regression
learns the map back to the input space (`fit_inverse_transform`).

## Details

Every `eigen_solver` other than `"randomized"` is solved by a full
symmetric eigendecomposition, so `"arpack"` (and `"auto"`) give the
exact eigenpairs and ignore `tol` and `max_iter`. `"randomized"` uses a
randomised SVD with R's generator.

## Construction

`KernelPCA$new(n_components = NULL, kernel = "linear", gamma = NULL, degree = 3, coef0 = 1, kernel_params = NULL, alpha = 1, fit_inverse_transform = FALSE, eigen_solver = "auto", tol = 0, max_iter = NULL, iterated_power = "auto", remove_zero_eig = FALSE, random_state = NULL)`

- `kernel`: `"linear"`, `"poly"`, `"rbf"`, `"sigmoid"`, `"cosine"`,
  `"laplacian"`, `"precomputed"` (X is the kernel matrix) or a function
  of two matrices, called with `kernel_params` as further arguments.

- `gamma`: kernel scale; by default one over the number of features.

- `alpha`: ridge penalty of the inverse map.

- `remove_zero_eig`: drop components with a zero eigenvalue (always done
  when `n_components` is `NULL`).

## Methods

`$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$inverse_transform(X)`
(needs `fit_inverse_transform = TRUE`), `$set_params(...)` and
`$clone()`.

## Fitted attributes

`eigenvalues_`, `eigenvectors_` (one column per component, unit length),
`X_fit_`, `gamma_`, `dual_coef_` and `X_transformed_fit_` (with the
inverse map), `n_features_in_` and `feature_names_in_`.

## Examples

``` r
kpca <- KernelPCA$new(n_components = 2, kernel = "rbf", gamma = 0.5,
                      fit_inverse_transform = TRUE)
scores <- kpca$fit_transform(iris[1:4])
head(kpca$inverse_transform(scores), 3)
#>      Sepal.Length Sepal.Width Petal.Length Petal.Width
#> [1,]     4.741375    3.306980     1.258457   0.1733650
#> [2,]     4.905759    3.342181     1.454688   0.2444698
#> [3,]     4.886000    3.339593     1.431036   0.2358152
```
