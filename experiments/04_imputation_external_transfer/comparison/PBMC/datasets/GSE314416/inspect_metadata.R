args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("Expected baseline and followup RDS paths")
summarize_one <- function(path) {
  x <- readRDS(path)
  out <- list(file = basename(path), class = class(x), dimensions = dim(x), n_cells = NULL,
              column_names = NULL, columns = list(), row_names_present = !is.null(rownames(x)))
  if (is.data.frame(x) || is.matrix(x)) {
    out$n_cells <- nrow(x)
    out$column_names <- colnames(x)
    out$columns <- lapply(seq_along(colnames(x)), function(i) {
      v <- x[, i]
      vals <- unique(as.character(v))
      list(name = colnames(x)[i], class = class(v), n_unique = length(vals),
           examples = head(vals, 12))
    })
    names(out$columns) <- colnames(x)
    if (!is.null(rownames(x))) out$rowname_examples <- head(rownames(x), 5)
  }
  out
}
result <- list(baseline = summarize_one(args[1]), followup = summarize_one(args[2]))
cat(jsonlite::toJSON(result, auto_unbox = TRUE, pretty = TRUE, null = "null", dataframe = "rows"))
