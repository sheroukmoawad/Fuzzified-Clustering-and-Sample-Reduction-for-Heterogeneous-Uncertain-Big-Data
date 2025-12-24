# ===============================================
# Classifier Evaluation on Clustered Samples
# Weighted Fuzzy vs. Stratified SRS
# Author: [Your Name]
# Date: 2025-12-24
# Dataset: SUSY (adaptable to Higgs/HepMass)
# ===============================================

# -----------------------------
# Load libraries
# -----------------------------
library(caret)
library(pROC)
library(foreach)
library(doParallel)
library(nnet)
library(naivebayes)
library(randomForest)
library(rpart)

# -----------------------------
# Settings
# -----------------------------
dataset_name <- "susy"
k <- 3   # number of clusters

# Test set
x_test <- readRDS(paste0("x_test", dataset_name, ".RData"))
y_test <- readRDS(paste0("y_test", dataset_name, ".RData"))
x_test <- as.data.frame(x_test)
y_test <- as.factor(y_test)

# -----------------------------
# Load cluster samples
# -----------------------------
load_cluster_samples <- function(type = c("weighted", "srs"), dataset_name, k) {
  type <- match.arg(type)
  x_list <- list()
  y_list <- list()
  
  for(i in 1:k) {
    x_file <- paste0("x_", type, "_", i, "_", dataset_name, ".RData")
    y_file <- paste0("y_", type, "_", i, "_", dataset_name, ".RData")
    x_list[[i]] <- as.data.frame(readRDS(x_file))
    y_list[[i]] <- as.factor(readRDS(y_file))
  }
  
  list(x = x_list, y = y_list)
}

weighted_samples <- load_cluster_samples("weighted", dataset_name, k)
srs_samples      <- load_cluster_samples("srs", dataset_name, k)

# -----------------------------
# Evaluation function
# -----------------------------
evaluate_predictions <- function(preds, y_true) {
  cm <- confusionMatrix(preds, y_true, positive = '1')
  tbl <- table(y_true, preds)
  diag <- diag(tbl)
  n <- sum(tbl)
  rowsums <- apply(tbl, 1, sum)
  colsums <- apply(tbl, 2, sum)
  precision <- diag / colsums
  recall <- diag / rowsums
  f1 <- 2 * precision * recall / (precision + recall)
  accuracy <- sum(diag) / n
  specificity <- as.numeric(cm$byClass[2])
  macroPrecision <- mean(precision, na.rm = TRUE)
  macroRecall <- mean(recall, na.rm = TRUE)
  macroF1 <- mean(f1, na.rm = TRUE)
  auc <- tryCatch({
    multiclass.roc(as.numeric(y_true), as.numeric(preds)) %>% auc()
  }, error = function(e) NA)
  
  data.frame(accuracy, macroPrecision, macroRecall, macrospecificity = specificity, macroF1, auc)
}

# -----------------------------
# Train and evaluate function
# -----------------------------
train_and_evaluate <- function(x_list, y_list, x_test, y_test, classifiers = c("multinom", "naive_bayes", "randomForest", "rpart")) {
  
  results <- list()
  c <- parallel::detectCores()
  cl <- makePSOCKcluster(c)
  registerDoParallel(cl)
  
  for(cls_type in classifiers) {
    cat("Training classifier:", cls_type, "\n")
    model_list <- list()
    
    # Train models per cluster
    fit_control <- trainControl(method = "repeatedcv", number = 5, repeats = 5)
    
    for(i in seq_along(x_list)) {
      data_i <- cbind(y_list[[i]], x_list[[i]])
      colnames(data_i)[1] <- "y"
      
      if(cls_type == "multinom") {
        model_list[[i]] <- train(y ~ ., data = data_i, method = "multinom", trControl = fit_control, trace = FALSE)
      } else if(cls_type == "naive_bayes") {
        grid <- expand.grid(laplace = 0, usekernel = TRUE, adjust = 1)
        model_list[[i]] <- train(y ~ ., data = data_i, method = "naive_bayes", trControl = fit_control, tuneGrid = grid)
      } else if(cls_type == "randomForest") {
        model_list[[i]] <- randomForest(y ~ ., data = data_i, ntree = 500)
      } else if(cls_type == "rpart") {
        model_list[[i]] <- rpart(y ~ ., data = data_i)
      }
    }
    
    # Assign each test instance to cluster with max membership
    w <- readRDS(paste0("w", dataset_name, ".RData"))
    maximum <- max.col(as.data.frame(w))
    
    preds <- sapply(1:nrow(x_test), function(j) {
      predict(model_list[[maximum[j]]], x_test[j, , drop = FALSE], type = if(cls_type == "rpart") "class" else "raw")
    })
    preds <- factor(preds, levels = levels(y_test))
    
    # Evaluate
    results[[cls_type]] <- evaluate_predictions(preds, y_test)
  }
  
  stopCluster(cl)
  results
}

# -----------------------------
# Evaluate Weighted Fuzzy Samples
# -----------------------------
cat("Evaluating Weighted Fuzzy Samples\n")
results_weighted <- train_and_evaluate(weighted_samples$x, weighted_samples$y, x_test, y_test)

# -----------------------------
# Evaluate Stratified SRS Samples
# -----------------------------
cat("Evaluating Stratified SRS Samples\n")
results_srs <- train_and_evaluate(srs_samples$x, srs_samples$y, x_test, y_test)

# -----------------------------
# Save results
# -----------------------------
saveRDS(results_weighted, file = paste0("results_weighted_", dataset_name, ".RData"))
saveRDS(results_srs, file = paste0("results_srs_", dataset_name, ".RData"))

# Also save CSV for GitHub
write.csv(do.call(rbind, lapply(results_weighted, as.data.frame)), paste0("results_weighted_", dataset_name, ".csv"), row.names = TRUE)
write.csv(do.call(rbind, lapply(results_srs, as.data.frame)), paste0("results_srs_", dataset_name, ".csv"), row.names = TRUE)
