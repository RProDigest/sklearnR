# sklearnR: scikit-learn style estimators and pipelines in native R

The estimator workflow of Python's scikit-learn without a Python
installation: construct with `$new()`, then `$fit()`, `$transform()`,
`$predict()` and `$score()`. Results are tested against saved
scikit-learn output; see
[`vignette("parity", package = "sklearnR")`](https://rprodigest.github.io/sklearnR/articles/parity.md).

## Details

Estimators are mutable: `$fit()` changes the object it is called on. Use
`$clone()` for a fresh, unfitted copy with the same settings.

## See also

Useful links:

- <https://github.com/RProDigest/sklearnR>

- <https://rprodigest.github.io/sklearnR/>

- Report bugs at <https://github.com/RProDigest/sklearnR/issues>

## Author

**Maintainer**: Mubanga Nsofu <RProDigest@protonmail.com> \[copyright
holder\]
