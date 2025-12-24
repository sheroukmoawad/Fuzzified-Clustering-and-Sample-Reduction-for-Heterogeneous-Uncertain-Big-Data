# ===============================================
# Cluster-based Sampling: Weighted vs. Stratified SRS
# Author: [Your Name]
# Date: 2025-12-24
# Purpose: Compare fuzzy-weighted sampling with SRS per cluster
# Dataset: Higgs, SUSY, HepMass
# ===============================================

# -----------------------------
# Load required libraries
# -----------------------------
library(Rfast)
library(cluster)
library(wrswoR)   # Weighted random sampling
library(dplyr)
library(purrr)

# -----------------------------
# Function: Preprocess dataset
# -----------------------------
preprocess_data <- function(df, target_col, scale_features = TRUE) {
  df <- na.omit(df)
  x <- df[, -target_col, drop = FALSE]
  y <- df[, target_col, drop = FALSE]
  
  if(scale_features) x <- scale(x)
  
  list(x = as.matrix(x), y = as.numeric(y))
}

# -----------------------------
# Example: select dataset
# -----------------------------
dataset_name <- "susy"  # options: "higgs", "susy", "hepmas"
k <- 3  # number of clusters

if(dataset_name == "susy") {
  data_list <- preprocess_data(susy, target_col = 1)
} else if(dataset_name == "higgs") {
  data_list <- preprocess_data(higgs, target_col = 1)
} else if(dataset_name == "hepmas") {
  data_list <- preprocess_data(hipmas, target_col = 1)
}

x <- data_list$x
y <- data_list$y
n <- nrow(x)
p <- ncol(x)

# -----------------------------
# Step 1: Cluster the data (CLARA)
# -----------------------------
set.seed(123)
clustering <- clara(x, k, metric = "euclidean")
clusters <- clustering$clustering
cluster_sizes <- table(clusters)

# -----------------------------
# Step 2: Compute fuzzy membership
# -----------------------------
euc_dist <- lapply(1:k, function(i) {
  dista(t(as.matrix(clustering$medoids[i, ])), x, type = "euclidean", trans = FALSE)
})

IQRo <- sapply(euc_dist, IQR)
euc_dist_mat <- matrix(unlist(euc_dist), ncol = k)

dist_list <- lapply(1:k, function(i) {
  euc_dist_mat[clusters == i, i]
})

VR <- sapply(1:k, function(i) IQR(dist_list[[i]]) / IQRo[i])
maxbox <- sapply(1:k, function(i) quantile(dist_list[[i]], 0.75) + 1.5 * IQR(dist_list[[i]]))

# Membership function
membership <- sapply(1:k, function(i) {
  euc <- euc_dist_mat[, i]
  threshold <- min(maxbox[i], max(dist_list[[i]]))
  ifelse(euc <= (threshold - VR[i]), 1,
         ifelse(euc <= (threshold + VR[i]),
                1 - ((1 / (2 * VR[i])) * (euc - threshold + VR[i])),
                0))
})

membership <- as.data.frame(membership)
sigma_mu <- sapply(membership, sd)  # SD per cluster

# -----------------------------
# Step 3: Weighted fuzzy sampling & Stratified SRS
# -----------------------------
samples_weighted <- list()
samples_srs <- list()

for(i in 1:k) {
  idx_cluster <- which(clusters == i)
  n_cluster <- length(idx_cluster)
  
  # Fraction for cluster
  f_j <- sigma_mu[i] * (n_cluster / n)
  s_i <- min(ceiling(f_j * n_cluster), n_cluster)
  
  # --- Weighted fuzzy sampling ---
  weights_i <- round(membership[idx_cluster, i], 2)
  selected_idx_weighted <- sample_int_expj(
    n = length(weights_i),
    size = s_i,
    prob = weights_i
  )
  samples_weighted[[i]] <- list(
    x = x[idx_cluster[selected_idx_weighted], , drop = FALSE],
    y = y[idx_cluster[selected_idx_weighted]]
  )
  
  # --- Stratified SRS ---
  selected_idx_srs <- sample(idx_cluster, s_i, replace = FALSE)
  samples_srs[[i]] <- list(
    x = x[selected_idx_srs, , drop = FALSE],
    y = y[selected_idx_srs]
  )
}

# -----------------------------
# Step 4: Save results
# -----------------------------
saveRDS(membership, file = paste0("membership_", dataset_name, ".RData"))

for(i in 1:k) {
  # Weighted
  saveRDS(samples_weighted[[i]]$x, file = paste0("x_weighted_", i, "_", dataset_name, ".RData"))
  saveRDS(samples_weighted[[i]]$y, file = paste0("y_weighted_", i, "_", dataset_name, ".RData"))
  
  # Stratified SRS
  saveRDS(samples_srs[[i]]$x, file = paste0("x_srs_", i, "_", dataset_name, ".RData"))
  saveRDS(samples_srs[[i]]$y, file = paste0("y_srs_", i, "_", dataset_name, ".RData"))
}
