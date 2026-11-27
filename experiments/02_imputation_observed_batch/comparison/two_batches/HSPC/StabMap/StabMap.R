script_file <- sub("^--file=", "", grep("^--file=", commandArgs(), value=TRUE)[1])
setwd(dirname(dirname(normalizePath(script_file))))
library(SingleCellMultiModal)
library(StabMap)
library(MultiAssayExperiment)
library(scater)
library(scran)


library(Matrix)
library(RcppCNPy)
library(MuData)

mdata <- readH5MU(path.expand(file.path(Sys.getenv("MOSAIC_ROOT"), "data/HSPC/data_hvg.h5mu")))

batch_masks <- c('donor_13176_cite', 'donor_31800_cite')

rna <- mdata@ExperimentList$rna
atac <- mdata@ExperimentList$atac
adt <- mdata@ExperimentList$protein

assayNames(rna) <- "counts"
assayNames(atac) <- "counts"
assayNames(adt) <- "counts"

rna$batch <- as.character(rna$batch)
atac$batch <- as.character(atac$batch)
adt$batch <- as.character(adt$batch)

cells_mask <- subset(adt, , batch %in% batch_masks) |> colnames()

adt  <- subset(adt, , !(batch %in% batch_masks))

rna_exp <- SummarizedExperiment(list("counts" =  rna |> assay(1) |> as.matrix()), colData = rna |> assay(1) |> colnames())

rna_lognorm <- logNormCounts(rna_exp)

decomp <- modelGeneVar(rna_lognorm)

hvgs <- rownames(decomp)[decomp$mean>0.01 & decomp$p.value <= 0.1]

rna_lognorm <- rna_lognorm[hvgs, ]

atac_exp <- SummarizedExperiment(list("counts" =  atac |> assay(1) |> as.matrix()), colData = atac |> assay(1) |> colnames())

atac_lognorm <- logNormCounts(atac_exp)

library(matrixStats)

vars <- rowVars(
    as.matrix(assay(atac_lognorm, "logcounts"))
)

hvps <- names(sort(
    vars,
    decreasing = TRUE
))[1:1000]

atac_lognorm <- atac_lognorm[hvps, ]

adt_exp <- SummarizedExperiment(list("counts" =  adt |> assay(1) |> as.matrix()), colData = adt |> assay(1) |> colnames())

library(SingleCellExperiment)
library(scuttle)
library(Matrix)

adt_counts <- assay(adt_exp)

# 找到有ADT信号的cells
keep <- Matrix::colSums(adt_counts) > 0

# 正常化非零cells
adt_nonzero <- adt_exp[, keep]

adt_nonzero <- logNormCounts(adt_nonzero)

# 创建完整矩阵
logmat <- matrix(
    0,
    nrow = nrow(adt_exp),
    ncol = ncol(adt_exp),
    dimnames = dimnames(adt_exp)
)

logmat[, keep] <- assays(adt_nonzero)[['logcounts']]

# 加回assay
assay(adt_exp, "logcounts") <- logmat

adt_lognorm = adt_exp

batches_rna <- rna@colData$batch |> unique()
batches_atac <- atac@colData$batch |> unique()
batches_adt <- adt@colData$batch |> unique()
batches_all <- c(batches_adt, batches_atac, batches_rna) |> unique() |> sort()

assay_list <- list()

for(batch in batches_all){
    if(batch %in% batches_rna) rna_bat <- assays(rna_lognorm[, rna$batch == batch])[["logcounts"]] else rna_bat <- NULL
    if(batch %in% batches_atac) atac_bat <- assays(atac_lognorm[, atac$batch == batch])[["logcounts"]] else atac_bat <- NULL
    if(batch %in% batches_adt) adt_bat <- assays(adt_lognorm[, adt$batch == batch])[["logcounts"]] else adt_bat <- NULL
    
    assay_list[[batch]] <- rbind(rna_bat, atac_bat, adt_bat)
}

library("sparseMatrixStats")
library("DelayedMatrixStats")

assay_list <- lapply(assay_list, function(m) {
  if (inherits(m, "dgTMatrix")) {
    as(m, "dgCMatrix")
  } else if (inherits(m, "matrix")) {
    ## 如果是不稠密 matrix，按需转稀疏（可选）
    as(Matrix(m, sparse = TRUE), "dgCMatrix")
  } else if (inherits(m, "CsparseMatrix")) {
    ## 确保是 dgCMatrix（有些可能是别的 Csparse 子类）
    as(m, "dgCMatrix")
  } else {
    m
  }
})

ref_batch <- batches_adt[1]

stab = stabMap(assay_list, reference_list = ref_batch, plot = FALSE)

query_cells <- c(colnames(assay_list[[batch_masks[1]]]), colnames(assay_list[[batch_masks[2]]]))

imp <- imputeEmbedding(
  assay_list,
  stab,
  reference = colnames(assay_list[[ref_batch]]),
  query = query_cells
)

protein_imp <- imp[[1]][grep("^protein", rownames(imp[[1]])), ] |> as.matrix() |> t()
rownames(protein_imp) <- query_cells
colnames(protein_imp) <- paste0('protein_', 0:(ncol(protein_imp) - 1))

write.csv(protein_imp, 'StabMap/pred_StabMap.csv')


