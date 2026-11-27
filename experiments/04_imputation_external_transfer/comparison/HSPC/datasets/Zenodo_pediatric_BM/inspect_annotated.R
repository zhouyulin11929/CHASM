#!/usr/bin/env Rscript
suppressPackageStartupMessages(library(Seurat))
args <- commandArgs(trailingOnly = TRUE)
path <- if (length(args)) args[[1]] else "processed/20250502_Annotated_BM_map.RDS"
obj <- readRDS(path)
cat("class:", paste(class(obj), collapse = ","), "\n")
cat("cells:", ncol(obj), "\n")
cat("assays:", paste(Assays(obj), collapse = ","), "\n")
for (assay in Assays(obj)) {
  cat("assay", assay, "features", nrow(obj[[assay]]), "cells", ncol(obj[[assay]]), "\n")
}
meta <- obj[[]]
cat("metadata columns:\n", paste(names(meta), collapse = "\n"), "\n")
candidate <- grep("donor|sample|orig|library|patient|individual|age|enrichment|status|assignment|celltype|cell_type|annot|label|cluster|lineage|broad|level",
                  names(meta), ignore.case = TRUE, value = TRUE)
for (column in candidate) {
  vals <- as.character(meta[[column]])
  n <- length(unique(vals[!is.na(vals)]))
  cat("\nmetadata", column, "unique", n, "\n")
  if (n <= 60) print(sort(table(vals, useNA = "ifany")))
}
write.table(meta, "processed/annotated_object_metadata.tsv", sep = "\t",
            quote = FALSE, col.names = TRUE, row.names = TRUE)
