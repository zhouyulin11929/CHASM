script_file <- sub("^--file=", "", grep("^--file=", commandArgs(), value=TRUE)[1])
setwd(dirname(dirname(normalizePath(script_file))))
library(MultiAssayExperiment)
library(MuData)
library(PaletteSC)

mdata <- readH5MU(path.expand(file.path(Sys.getenv("MOSAIC_ROOT"), "data/BMMC/data_hvg.h5mu")))

batch_masks <- c('s1d1_cite', 's1d2_cite')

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

obj <- Find.Subspace(obj, modal = c("rna",'adt','atac'),
                     lambda = list(0.8,0.8,0.5),
                     joint = TRUE,
                     sub.dims = list(1:40,1:30,1:30),
                     Angle.var = c(15,15,20),
                     pre.reduce = FALSE,
                     RP_thresh = 10000)

obj <- Run.Palette(obj,origin.infer = TRUE)

protein_imp1 <- obj@Assays[['adt_s1d1-cite']]@data |> as.matrix() |> t()
protein_imp2 <- obj@Assays[['adt_s1d2-cite']]@data |> as.matrix() |> t()

protein_imp <- rbind(protein_imp1, protein_imp2)
rownames(protein_imp) <- cells_mask
colnames(protein_imp) <- paste0('protein_', 0:(ncol(protein_imp) - 1))

write.csv(protein_imp, 'Palette/pred_Palette.csv')


