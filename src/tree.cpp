// Split search for the CART trees in R/tree.R.
//
// The arithmetic follows the R code it replaces step by step (cumulative and
// row sums accumulate in long double, as R's cumsum(), sum() and rowSums()
// do), so the trees grown are the same as before.
#include <Rcpp.h>
#include <R_ext/Random.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
using namespace Rcpp;

typedef long double ldouble;

// impurity of one side; s holds weighted class counts or (w, sum, sumsq)
static double impurity_cls(const double* s, int K, int crit) {
  ldouble w = 0;
  for (int k = 0; k < K; k++) w += s[k];
  double wd = (double) w;
  ldouble acc = 0;
  if (crit == 1) {
    for (int k = 0; k < K; k++) {
      double p = s[k] / wd;
      acc += p * p;
    }
    return 1 - (double) acc;
  }
  for (int k = 0; k < K; k++) {
    double p = s[k] / wd;
    acc += (p > 0) ? p * std::log2(p) : 0.0;
  }
  return -(double) acc;
}

static double impurity_reg(double w, double s, double q) {
  double m = s / w;
  double v = q / w - m * m;
  return v > 0 ? v : 0;  // pmax(v, 0); NaN stays NaN as in pmax
}

// [[Rcpp::export(name = ".tree_node_stats")]]
NumericVector tree_node_stats(const NumericVector& y, const NumericVector& w,
                              const IntegerVector& rows, bool regression,
                              int n_classes) {
  int n = rows.size();
  if (regression) {
    ldouble a = 0, b = 0, c = 0;
    for (int i = 0; i < n; i++) a += w[rows[i] - 1];
    for (int i = 0; i < n; i++) {
      int r = rows[i] - 1;
      b += w[r] * y[r];
    }
    for (int i = 0; i < n; i++) {
      int r = rows[i] - 1;
      c += w[r] * (y[r] * y[r]);
    }
    return NumericVector::create((double) a, (double) b, (double) c);
  }
  std::vector<ldouble> acc(n_classes, 0);
  for (int i = 0; i < n; i++) {
    int r = rows[i] - 1;
    acc[(int) y[r] - 1] += w[r];
  }
  NumericVector out(n_classes);
  for (int k = 0; k < n_classes; k++) out[k] = (double) acc[k];
  return out;
}

struct Split {
  bool found;
  int feature;
  double threshold, child_impurity;
};

// rows and features are 1-based, as in R
static Split find_split_impl(const double* Xp, int nr, const double* y,
                             const double* w, const std::vector<int>& rows,
                             const std::vector<int>& features,
                             bool regression, int n_classes, int crit,
                             int min_leaf, int max_features, bool random) {
  // crit: 1 gini, 2 entropy, 3 squared error
  int n = rows.size();
  int K = regression ? 3 : n_classes;
  bool found = false;
  int best_f = 0;
  double best_t = 0, best_imp = 0, best_score = R_NegInf;
  int visited = 0;
  std::vector<double> x(n), xs(n), ys(n), ws(n);
  std::vector<int> o(n);
  std::vector<double> C;      // cumulative stats, n x K, column major
  std::vector<double> L(K), R(K), T(K);
  for (int fi = 0; fi < (int) features.size(); fi++) {
    int f = features[fi] - 1;
    const double* col = Xp + (size_t) f * nr;
    double lo = R_PosInf, hi = R_NegInf;
    for (int i = 0; i < n; i++) {
      double v = col[rows[i] - 1];
      x[i] = v;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (hi <= lo + 1e-7) continue;
    visited++;
    if (random) {
      double t = R::runif(lo, hi);
      if (t == hi) t = lo;
      int nl = 0;
      for (int i = 0; i < n; i++) nl += x[i] <= t;
      if (nl >= min_leaf && n - nl >= min_leaf) {
        std::vector<ldouble> al(K, 0), ar(K, 0);
        ldouble wl = 0, wr = 0;
        if (regression) {
          // sum(w[m]), sum(w[m] * y[m]), sum(w[m] * y[m]^2) for each side
          for (int i = 0; i < n; i++) {
            int r = rows[i] - 1;
            double ww = w[r], yy = y[r];
            if (x[i] <= t) {
              al[0] += ww; al[1] += ww * yy; al[2] += ww * (yy * yy);
            } else {
              ar[0] += ww; ar[1] += ww * yy; ar[2] += ww * (yy * yy);
            }
          }
          wl = al[0];
          wr = ar[0];
        } else {
          for (int i = 0; i < n; i++) {
            int r = rows[i] - 1;
            if (x[i] <= t) { al[(int) y[r] - 1] += w[r]; wl += w[r]; }
            else { ar[(int) y[r] - 1] += w[r]; wr += w[r]; }
          }
        }
        for (int k = 0; k < K; k++) { L[k] = (double) al[k]; R[k] = (double) ar[k]; }
        double wld = (double) wl, wrd = (double) wr;
        double il, ir;
        if (regression) {
          il = impurity_reg(L[0], L[1], L[2]);
          ir = impurity_reg(R[0], R[1], R[2]);
        } else {
          il = impurity_cls(L.data(), K, crit);
          ir = impurity_cls(R.data(), K, crit);
        }
        double imp = (wld * il + wrd * ir) / (wld + wrd);
        if (-imp > best_score) {
          best_score = -imp;
          found = true;
          best_f = f + 1; best_t = t; best_imp = imp;
        }
      }
    } else {
      std::iota(o.begin(), o.end(), 0);
      std::stable_sort(o.begin(), o.end(),
                       [&](int a, int b) { return x[a] < x[b]; });
      for (int i = 0; i < n; i++) {
        int r = rows[o[i]] - 1;
        xs[i] = x[o[i]];
        ys[i] = y[r];
        ws[i] = w[r];
      }
      C.assign((size_t) n * K, 0.0);
      if (regression) {
        ldouble a = 0, b = 0, c = 0;
        for (int i = 0; i < n; i++) {
          a += ws[i];
          b += ws[i] * ys[i];
          c += ws[i] * (ys[i] * ys[i]);
          C[i] = (double) a;
          C[(size_t) n + i] = (double) b;
          C[(size_t) 2 * n + i] = (double) c;
        }
      } else {
        for (int k = 0; k < K; k++) {
          ldouble a = 0;
          for (int i = 0; i < n; i++) {
            if ((int) ys[i] - 1 == k) a += ws[i];
            C[(size_t) k * n + i] = (double) a;
          }
        }
      }
      for (int k = 0; k < K; k++) T[k] = C[(size_t) k * n + n - 1];
      double kbest = R_PosInf;
      int ibest = -1;
      for (int i = 1; i < n; i++) {  // i is R's 1-based position
        if (!(xs[i] > xs[i - 1] + 1e-7)) continue;
        if (i < min_leaf || i > n - min_leaf) continue;
        for (int k = 0; k < K; k++) {
          L[k] = C[(size_t) k * n + i - 1];
          R[k] = -L[k] + T[k];
        }
        double wl, wr, il, ir;
        if (regression) {
          wl = L[0]; wr = R[0];
          il = impurity_reg(L[0], L[1], L[2]);
          ir = impurity_reg(R[0], R[1], R[2]);
        } else {
          ldouble a = 0, b = 0;
          for (int k = 0; k < K; k++) { a += L[k]; b += R[k]; }
          wl = (double) a; wr = (double) b;
          il = impurity_cls(L.data(), K, crit);
          ir = impurity_cls(R.data(), K, crit);
        }
        double imp = (wl * il + wr * ir) / (wl + wr);
        if (!std::isnan(imp) && (ibest < 0 || imp < kbest)) {
          kbest = imp;
          ibest = i;
        }
      }
      if (ibest >= 0 && -kbest > best_score + 1e-12) {
        best_score = -kbest;
        double t = (xs[ibest - 1] + xs[ibest]) / 2;
        if (t == xs[ibest]) t = xs[ibest - 1];
        found = true;
        best_f = f + 1; best_t = t; best_imp = kbest;
      }
    }
    if (visited >= max_features) break;
  }
  Split out = {found, best_f, best_t, best_imp};
  return out;
}

// [[Rcpp::export(name = ".tree_find_split")]]
SEXP tree_find_split(const NumericMatrix& X, const NumericVector& y,
                     const NumericVector& w, const IntegerVector& rows,
                     const IntegerVector& features, bool regression,
                     int n_classes, int crit, int min_leaf, int max_features,
                     bool random) {
  std::vector<int> r(rows.begin(), rows.end());
  std::vector<int> f(features.begin(), features.end());
  Split b = find_split_impl(&X[0], X.nrow(), &y[0], &w[0], r, f, regression,
                            n_classes, crit, min_leaf, max_features, random);
  if (!b.found) return R_NilValue;
  return List::create(_["feature"] = b.feature, _["threshold"] = b.threshold,
                      _["child_impurity"] = b.child_impurity);
}

// sample.int(n) without replacement, drawn as R draws it
static std::vector<int> r_sample_int(int n) {
  std::vector<int> x(n), out(n);
  for (int i = 0; i < n; i++) x[i] = i;
  int m = n;
  for (int i = 0; i < n; i++) {
    int j = (int) R_unif_index(m);
    out[i] = x[j] + 1;
    x[j] = x[--m];
  }
  return out;
}

static void node_stats(const double* y, const double* w,
                       const std::vector<int>& rows, bool regression,
                       int K, std::vector<double>& s, double& weight) {
  int n = rows.size();
  ldouble tw = 0;
  for (int i = 0; i < n; i++) tw += w[rows[i] - 1];
  weight = (double) tw;
  if (regression) {
    ldouble b = 0, c = 0;
    for (int i = 0; i < n; i++) {
      int r = rows[i] - 1;
      b += w[r] * y[r];
    }
    for (int i = 0; i < n; i++) {
      int r = rows[i] - 1;
      c += w[r] * (y[r] * y[r]);
    }
    s[0] = weight; s[1] = (double) b; s[2] = (double) c;
    return;
  }
  std::vector<ldouble> acc(K, 0);
  for (int i = 0; i < n; i++) {
    int r = rows[i] - 1;
    acc[(int) y[r] - 1] += w[r];
  }
  for (int k = 0; k < K; k++) s[k] = (double) acc[k];
}

// The whole tree, grown breadth first as grow_tree() in R/tree.R grows it.
// [[Rcpp::export(name = ".tree_grow")]]
List tree_grow(const NumericMatrix& X, const NumericVector& y,
               const NumericVector& w, bool regression, int n_classes,
               int crit, double max_depth, double min_split, double min_leaf,
               double min_decrease, double max_features, bool random) {
  int N = X.nrow(), p = X.ncol();
  int K = regression ? 3 : n_classes;
  int V = regression ? 1 : n_classes;
  const double* Xp = &X[0];
  const double* yp = &y[0];
  const double* wp = &w[0];
  ldouble tot = 0;
  for (int i = 0; i < N; i++) tot += wp[i];
  double n_total = (double) tot;
  std::vector<int> feature, left, right, nn, depth;
  std::vector<double> threshold, weight, impurity, value;
  std::vector<std::vector<int> > node_rows;
  std::vector<double> imp_acc(p, 0.0);
  std::vector<double> s(K);
  auto add_node = [&](std::vector<int>&& rows, int d) {
    double wt;
    node_stats(yp, wp, rows, regression, K, s, wt);
    feature.push_back(0);
    threshold.push_back(NA_REAL);
    left.push_back(NA_INTEGER);
    right.push_back(NA_INTEGER);
    nn.push_back(rows.size());
    weight.push_back(wt);
    impurity.push_back(regression ? impurity_reg(s[0], s[1], s[2])
                                  : impurity_cls(s.data(), K, crit));
    depth.push_back(d);
    if (regression) {
      value.push_back(s[1] / s[0]);
    } else {
      ldouble a = 0;
      for (int k = 0; k < K; k++) a += s[k];
      double ad = (double) a;
      for (int k = 0; k < K; k++) value.push_back(s[k] / ad);
    }
    node_rows.push_back(std::move(rows));
    return (int) feature.size() - 1;
  };
  std::vector<int> all(N);
  for (int i = 0; i < N; i++) all[i] = i + 1;
  add_node(std::move(all), 0);
  int mf = (int) max_features;
  for (size_t id = 0; id < feature.size(); id++) {
    // nodes are created in queue order, so walking them in id order is the
    // first-in first-out queue of the R version
    std::vector<int> rows = std::move(node_rows[id]);
    node_rows[id].clear();
    node_rows[id].shrink_to_fit();
    int n = rows.size();
    if (depth[id] >= max_depth || n < min_split || n < 2 * min_leaf ||
        impurity[id] <= 1e-7) continue;
    std::vector<int> order = r_sample_int(p);
    Split b = find_split_impl(Xp, N, yp, wp, rows, order, regression,
                              n_classes, crit, (int) min_leaf, mf, random);
    if (!b.found) continue;
    double wt = weight[id];
    double decrease = wt / n_total * (impurity[id] - b.child_impurity);
    if (decrease + 1e-7 < min_decrease) continue;
    std::vector<int> lr, rr;
    const double* col = Xp + (size_t) (b.feature - 1) * N;
    for (int i = 0; i < n; i++) {
      if (col[rows[i] - 1] <= b.threshold) lr.push_back(rows[i]);
      else rr.push_back(rows[i]);
    }
    int l = add_node(std::move(lr), depth[id] + 1);
    int r = add_node(std::move(rr), depth[id] + 1);
    feature[id] = b.feature;
    threshold[id] = b.threshold;
    left[id] = l + 1;
    right[id] = r + 1;
    imp_acc[b.feature - 1] = imp_acc[b.feature - 1] +
      wt * impurity[id] - weight[l] * impurity[l] - weight[r] * impurity[r];
  }
  int M = feature.size();
  NumericMatrix val(M, V);
  for (int i = 0; i < M; i++)
    for (int k = 0; k < V; k++) val(i, k) = value[(size_t) i * V + k];
  return List::create(
    _["feature"] = wrap(feature), _["threshold"] = wrap(threshold),
    _["left"] = wrap(left), _["right"] = wrap(right), _["n"] = wrap(nn),
    _["weight"] = wrap(weight), _["impurity"] = wrap(impurity),
    _["depth"] = wrap(depth), _["value"] = val,
    _["raw_importances"] = wrap(imp_acc));
}

// leaf reached by each row
// [[Rcpp::export(name = ".tree_apply")]]
IntegerVector tree_apply_cpp(const NumericMatrix& X, const IntegerVector& feature,
                             const NumericVector& threshold,
                             const IntegerVector& left,
                             const IntegerVector& right) {
  int n = X.nrow();
  IntegerVector out(n);
  for (int i = 0; i < n; i++) {
    int node = 0;
    while (feature[node] > 0) {
      double v = X(i, feature[node] - 1);
      node = (v <= threshold[node] ? left[node] : right[node]) - 1;
    }
    out[i] = node + 1;
  }
  return out;
}
