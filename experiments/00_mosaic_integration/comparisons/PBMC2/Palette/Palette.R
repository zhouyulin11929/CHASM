script_file <- sub("^--file=", "", grep("^--file=", commandArgs(), value=TRUE)[1])
setwd(dirname(dirname(normalizePath(script_file))))

## comparisons rep/seed protocol (auto-injected; see README.md)
REP_DIR <- Sys.getenv("REP_DIR")
dir.create(REP_DIR, recursive = TRUE, showWarnings = FALSE)
SEED <- as.integer(Sys.getenv("REP_SEED"))
stopifnot(length(SEED) == 1L, !is.na(SEED), SEED >= 0L)
set.seed(SEED)
if (requireNamespace("torch", quietly = TRUE)) try(torch::torch_manual_seed(as.integer(Sys.getenv("REP_SEED"))), silent = TRUE)
## end comparisons seed/rep protocol

library(MultiAssayExperiment)
library(MuData)
library(PaletteSC)

mdata <- readH5MU(file.path(Sys.getenv("MOSAIC_ROOT"), "data/PBMC2/data_hvg.h5mu"))
rna <- mdata@ExperimentList$rna
atac <- mdata@ExperimentList$atac
adt <- mdata@ExperimentList$protein

batches_rna <- rna@colData$batch |> unique()
batches_atac <- atac@colData$batch |> unique()
batches_adt <- adt@colData$batch |> unique()

rna_list <- list()
for (i in 1:length(batches_rna)) rna_list[[i]] <- rna[, rna$batch == batches_rna[i]] |> assay(1) |> as.matrix()
atac_list <- list()
for (i in 1:length(batches_atac)) atac_list[[i]] <- atac[, atac$batch == batches_atac[i]] |> assay(1) |> as.matrix()
adt_list <- list()
for (i in 1:length(batches_adt)) adt_list[[i]] <- adt[, adt$batch == batches_adt[i]] |> assay(1) |> as.matrix()

data.list = c(rna_list, atac_list, adt_list)
samples = c(batches_rna, batches_atac, batches_adt)
modals = c(rep('rna', length(batches_rna)), rep('atac', length(batches_atac)), rep('adt', length(batches_adt)))

obj <- Create.Palette.Object(data.list = data.list, samples = samples, modals = modals)
obj <- Normalize.Data(obj,modal = "rna",normal.method = "LogNormalize")
obj <- IDFLog.Data(obj,modal = "atac")
obj <- Normalize.Data(obj,modal = "adt",normal.method = "CLR",margin = 2)
obj <- Add.HVFs(obj, modal = "rna")
obj <- Add.HVFs(obj, modal = "atac")
obj <- Add.HVFs(obj, modal = "adt")

## corrected params per official unsupervised tutorial: rna, adt, atac / PCA,PCA,SVD
obj <- Find.Cluster(object = obj,
                    modal = c("rna",'adt','atac'),
                    method = c("PCA",'PCA','SVD'))

obj <- Find.Subspace(obj, seed = SEED, modal = c("rna",'adt','atac'),
                     lambda = list(0.8,0.8,0.5),
                     joint = TRUE,
                     sub.dims = list(1:40,1:30,1:30),
                     Angle.var = c(15,15,20),
                     pre.reduce = FALSE,
                     RP_thresh = 10000)

obj <- Run.Palette(obj, origin.infer = TRUE, seed = SEED)


saveRDS(obj, file.path(REP_DIR, "res.rds"))

int_res <- obj@Int.result$bind

write.csv(int_res, file.path(REP_DIR, "integ.csv"))
