args <- commandArgs(trailingOnly = TRUE)
input <- args[[1]]
output <- args[[2]]
object <- readRDS(input)
metadata <- attributes(object)[["meta.data"]]
if (is.null(metadata) || is.null(rownames(metadata)) || !"sample_id" %in% names(metadata)) {
  stop("Could not find cell barcodes and sample_id in the Seurat metadata")
}
cell_id <- rownames(metadata)
sample_id <- as.character(metadata[["sample_id"]])
barcode <- substr(cell_id, 1, nchar(cell_id) - nchar(sample_id) - 1)
write.csv(data.frame(cell_id, sample_id, barcode, stringsAsFactors = FALSE),
          output, row.names = FALSE, quote = TRUE)
cat("Exported", length(cell_id), "filtered healthy cells across",
    length(unique(sample_id)), "donors to", output, "\n")
