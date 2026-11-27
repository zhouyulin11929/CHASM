args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) stop("Expected baseline RDS, followup RDS, and output directory")
out_dir <- args[3]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
export_one <- function(path, label) {
  x <- readRDS(path)
  x$cell_id <- rownames(x)
  write.table(x, file.path(out_dir, paste0(label, "_metadata.tsv")),
              sep = "\t", quote = FALSE, row.names = FALSE, na = "")
}
export_one(args[1], "baseline")
export_one(args[2], "followup")
