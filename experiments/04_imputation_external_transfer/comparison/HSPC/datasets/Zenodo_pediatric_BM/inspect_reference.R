#!/usr/bin/env Rscript
suppressPackageStartupMessages(library(Seurat))
args <- commandArgs(trailingOnly = TRUE)
path <- if (length(args)) args[[1]] else "processed/healthy_ref_combined_9donors.RDS"
obj <- readRDS(path)
cat("class:", paste(class(obj), collapse = ","), "\n")
cat("cells:", ncol(obj), "\n")
cat("assays:", paste(Assays(obj), collapse = ","), "\n")
for (assay in Assays(obj)) {
  cat("assay", assay, "features", nrow(obj[[assay]]), "cells", ncol(obj[[assay]]), "\n")
  layers <- tryCatch(Layers(obj[[assay]]), error = function(e) character())
  if (length(layers)) cat("layers", assay, paste(layers, collapse = ","), "\n")
  if (assay %in% c("ADT", "Protein", "protein")) {
    write.table(data.frame(feature = rownames(obj[[assay]])),
                "processed/adt_features_author_object.tsv", sep = "\t",
                row.names = FALSE, quote = FALSE)
  }
}
meta <- obj[[]]
cat("metadata columns:", paste(names(meta), collapse = ","), "\n")
candidate <- grep("donor|sample|orig|library|patient|individual|demux|age|enrichment|status|assignment|celltype|cell_type|annot|label",
                  names(meta), ignore.case = TRUE, value = TRUE)
for (column in candidate) {
  vals <- as.character(meta[[column]])
  n <- length(unique(vals[!is.na(vals)]))
  cat("metadata", column, "unique", n, "\n")
  if (n <= 40) print(sort(table(vals, useNA = "ifany")))
}
cat("\nDonor by age:\n")
print(table(meta$individual, meta$age))
cat("\nDonor by enrichment fraction:\n")
print(table(meta$individual, meta$enrichment))
cat("\nDonor by CellRanger library:\n")
print(table(meta$individual, meta$orig.ident))
donor <- aggregate(meta$nCount_RNA, list(individual = meta$individual, age = meta$age), length)
names(donor)[[3]] <- "cells"
write.table(donor, "processed/donor_summary.tsv", sep = "\t",
            row.names = FALSE, quote = FALSE)
