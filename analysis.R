# Base R independently scores Python predictions and explores development images.
options(stringsAsFactors = FALSE)
set.seed(1033)
classes <- c("Unripe", "Ripe", "Overripe")
read_result <- function(name) read.csv(file.path("results", paste0(name, ".csv")))
save_result <- function(x, name) write.csv(x, file.path("results", paste0(name, ".csv")),
                                          row.names = FALSE)
metrics <- function(x) {
  m <- table(factor(x$label, levels = classes), factor(x$predicted, levels = classes))
  stopifnot(sum(m) == nrow(x), all(rowSums(m) > 0), !anyDuplicated(x$id))
  recall <- diag(m) / rowSums(m)
  f1 <- 2 * diag(m) / (rowSums(m) + colSums(m))
  data.frame(accuracy = sum(diag(m)) / sum(m), macro_f1 = mean(f1),
             unripe = recall[1], ripe = recall[2], overripe = recall[3], row.names = NULL)
}

validation <- read_result("validation")
test <- read_result("test")
stopifnot(!any(validation$id %in% test$id))
folds <- do.call(rbind, lapply(split(validation, list(validation$model, validation$fold)),
                              function(x) data.frame(model=x$model[1], fold=x$fold[1], metrics(x))))
save_result(folds, "folds")
comparison <- do.call(rbind, lapply(unique(validation$model), function(name) {
  f <- subset(folds, model == name)
  stopifnot(nrow(f) == 5)
  scores <- metrics(subset(test, model == name))
  names(scores) <- paste0("test_", names(scores))
  data.frame(model=name, cv_accuracy=mean(f$accuracy), sd_accuracy=sd(f$accuracy),
             cv_f1=mean(f$macro_f1), sd_f1=sd(f$macro_f1), scores)
}))
save_result(comparison, "comparison")

# Only the image matrix is passed to PCA or k-means. Join labels afterwards.
pixels <- as.matrix(read.csv("data/pixels.csv", header=FALSE))
pca <- prcomp(pixels, center=TRUE, scale.=FALSE, rank.=10)
share <- pca$sdev^2 / sum(pca$sdev^2)
save_result(data.frame(pc=1:10, share=share[1:10]), "scree")
coords <- pca$x[,1:10]
view <- data.frame(PC1=coords[,1], PC2=coords[,2])
for (k in 2:4) {
  km <- kmeans(coords, centers=k, nstart=25, iter.max=100)
  view[[paste0("k",k)]] <- km$cluster
  view[[paste0("d",k)]] <- rowSums((coords - km$centers[km$cluster,])^2)
}
meta <- read.csv("data/dev.csv")
stopifnot(nrow(meta) == nrow(view), setequal(meta$id, validation$id))
save_result(cbind(meta, view), "pca")
writeLines(R.version.string, "results/r_version.txt")
