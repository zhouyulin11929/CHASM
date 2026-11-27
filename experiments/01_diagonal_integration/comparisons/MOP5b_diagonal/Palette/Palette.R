script_file <- sub("^--file=", "", grep("^--file=", commandArgs(), value=TRUE)[1])
setwd(dirname(dirname(normalizePath(script_file))))
REP_DIR <- Sys.getenv('REP_DIR')
stopifnot(nchar(REP_DIR) > 0)
dir.create(REP_DIR, recursive=TRUE, showWarnings=FALSE)
SEED <- as.integer(Sys.getenv("REP_SEED"))
stopifnot(length(SEED) == 1L, !is.na(SEED), SEED >= 0L)
set.seed(SEED)

suppressMessages({library(Matrix); library(PaletteSC); library(Seurat); library(reticulate)})
np <- import('numpy', convert = FALSE)
load_np <- function(f) as.matrix(np$load(f))

ds <- 'MOP5b'
script_file <- sub('^--file=', '', grep('^--file=', commandArgs(), value=TRUE)[1])
method_dir <- REP_DIR
inp <- file.path(method_dir, 'palette_in')

rna_hvg  <- load_np(file.path(inp, 'rna_hvg_full.npy'))
rna_norm <- load_np(file.path(inp, 'rna_norm_co.npy'))   # co_genes x rna_cells (log-norm)
ga_norm  <- load_np(file.path(inp, 'ga_co.npy'))         # co_genes x atac_cells (log-norm gene activity)
atac_lsi <- load_np(file.path(inp, 'atac_lsi.npy'))      # 49 x atac_cells (dims 2:50)
co_names <- readLines(file.path(inp, 'co_genes.txt'))
rna_genes<- readLines(file.path(inp, 'rna_genes.txt'))
rna_cells<- readLines(file.path(inp, 'rna_cells.txt'))
atac_cells<-readLines(file.path(inp, 'atac_cells.txt'))
cat('rna_hvg', dim(rna_hvg), 'rna_norm', dim(rna_norm), 'ga_norm', dim(ga_norm), '\n')
cat('co_genes', length(co_names), 'rna genes', length(rna_genes), 'rna cells', length(rna_cells), 'atac cells', length(atac_cells), '\n')

quantile_norm <- function(mat) {
  idx <- apply(mat, 2, order, method = 'radix')
  sorted <- apply(mat, 2, sort, method = 'radix')
  ref <- rowMeans(sorted)
  out <- mat
  for (j in seq_len(ncol(mat))) out[idx[, j], j] <- ref
  out
}
sub <- cbind(rna_norm, ga_norm)
sub_n <- quantile_norm(sub)
rna_q  <- sub_n[, seq_len(ncol(rna_norm)), drop = FALSE]
atac_q <- sub_n[, (ncol(rna_norm)+1):ncol(sub_n), drop = FALSE]
colnames(rna_q) <- rna_cells
colnames(atac_q)<- atac_cells
rownames(rna_q) <- rownames(atac_q) <- co_names
cat('rna_q', dim(rna_q), 'atac_q', dim(atac_q), '\n')

atac_cells_suf <- paste0(atac_cells, '_ATAC')   # 避免与 rna 共享 barcode 造成 Tname 重复

rownames(rna_hvg) <- rna_genes
colnames(rna_hvg) <- rna_cells
rownames(rna_norm) <- co_names
colnames(rna_norm) <- rna_cells
colnames(atac_q) <- atac_cells_suf
rownames(atac_lsi) <- paste0('dim_', seq_len(nrow(atac_lsi)))
colnames(atac_lsi) <- atac_cells_suf
# 同步 atac_q（用于 co）与 rna_q 的列名
colnames(rna_q) <- rna_cells
colnames(atac_q) <- atac_cells_suf

obj <- Create.Palette.Object(
  data.list = list(rna_hvg, rna_q, atac_lsi, atac_q),
  samples   = c('Batch1','Batch1','Batch2','Batch2'),
  modals    = c('rna','co','atac','co')
)
cat('created object. assays:', length(obj@Assays), '\n')
obj <- Normalize.Data(obj, modal = 'rna', normal.method = 'LogNormalize')
for (i in c(2,3,4)) obj@Assays[[i]]@data <- obj@Assays[[i]]@Raw
obj <- Add.HVFs(obj, modal = 'atac')
obj <- Add.HVFs(obj, modal = 'rna')
obj <- Add.HVFs(obj, modal = 'co')
cat('HVFs added\n')

obj <- Find.Cluster(object = obj, modal = c('co'), dims = list(1:50), method = c('PCA'))
cat('clustered\n')

obj <- IsolatedModalEmbedding(obj, modal = 'rna', method = c('PCA'), dims = list(1:30))
obj@Assays[[3]]@embedding <- as.matrix(obj@Assays[[3]]@Raw[1:30, ])
cat('embeddings done\n')

obj <- Find.Subspace(obj, seed = SEED, modal = c('co'),
                     lambda = list(0.9), sub.dims = list(1:30),
                     Angle.var = c(30), max.Angle = c(60))
cat('subspace done\n')

obj <- Run.Palette(obj, seed = SEED)
cat('Run.Palette done\n')

integ <- as.matrix(obj@Int.result[['bind']])
# 去掉 atac 细胞加的后缀，恢复原始 barcode（允许与 rna 共享 barcode 重复，SCOT 亦然）
rownames(integ) <- sub('_ATAC$', '', rownames(integ))
out <- file.path(method_dir, 'integ.csv')
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
write.csv(integ, out)
cat('saved', out, dim(integ), 'rownames[:3]:', head(rownames(integ),3), '\n')
saveRDS(obj, file.path(method_dir, 'res.rds'))
