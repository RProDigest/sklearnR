# Draws the sklearnR hex sticker: man/figures/logo.png
# Run from the package root, with sklearnR and ragg installed:
#   Rscript data-raw/logo.R
# The background is real output: decision regions of a random forest fitted by
# sklearnR to the first two principal components of iris.
library(grid)
library(sklearnR)
navy <- "#0B1F3A"; ink <- "#F8FAFC"; edge <- "#009E73"
region <- c("#17456B", "#0D4F4C", "#4A3A22")
point  <- c("#56B4E9", "#1FC796", "#E69F00")

# Fit the pipeline, then classify every cell of a fine grid
z <- PCA$new(2)$fit_transform(StandardScaler$new()$fit_transform(iris[, 1:4]))
forest <- RandomForestClassifier$new(n_estimators = 300, random_state = 42)
forest$fit(z, iris$Species)
px <- c(0.17, 0.83); py <- c(0.475, 0.785)     # canvas area holding the points
to_canvas <- function(v, r, p) p[1] + (v - r[1]) / diff(r) * diff(p)
to_data   <- function(u, r, p) r[1] + (u - p[1]) / diff(p) * diff(r)
rx <- range(z[, 1]); ry <- range(z[, 2])
base <- 0.42                                   # bottom of the coloured field
nx <- 520; ny <- 300
gx <- to_data((seq_len(nx) - 0.5) / nx, rx, px)
gy <- to_data(base + (1 - base) * (ny - seq_len(ny) + 0.5) / ny, ry, py)
cells <- as.matrix(expand.grid(PC2 = gy, PC1 = gx))[, c("PC1", "PC2")]
cls <- matrix(match(forest$predict(cells), forest$classes_), ny, nx)

w_px <- 1037; h_px <- 1200
ragg::agg_png("man/figures/logo.png", width = w_px, height = h_px, res = 600,
              background = "transparent")
# pointy-top regular hexagon filling the canvas (width / height = sqrt(3) / 2)
hex_xy <- function(r) {
  ang <- (90 + 60 * 0:5) * pi / 180
  list(x = 0.5 + r * cos(ang) / (sqrt(3) / 2), y = 0.5 + r * sin(ang))
}
outer <- hex_xy(0.5)
inner <- hex_xy(0.47)
grid.newpage()
grid.polygon(outer$x, outer$y, gp = gpar(fill = edge, col = NA))
grid.polygon(inner$x, inner$y, gp = gpar(fill = navy, col = NA))
pushViewport(viewport(clip = polygonGrob(inner$x, inner$y)))
grid.raster(matrix(region[cls], ny, nx), x = 0.5, y = base, width = 1,
            height = 1 - base, just = c("centre", "bottom"),
            interpolate = FALSE)
grid.points(to_canvas(z[, 1], rx, px), to_canvas(z[, 2], ry, py),
            default.units = "npc", pch = 21, size = unit(1.15, "mm"),
            gp = gpar(fill = point[as.integer(iris$Species)], col = navy,
                      lwd = 0.7))
popViewport()
grid.text("sklearnR", x = 0.5, y = 0.315,
          gp = gpar(col = ink, fontsize = 14.5, fontface = "bold",
                    fontfamily = "Inter"))
grid.text("fit  \u2022  transform  \u2022  predict", x = 0.5, y = 0.222,
          gp = gpar(col = point[2], fontsize = 5.2, fontfamily = "Inter"))
invisible(dev.off())
