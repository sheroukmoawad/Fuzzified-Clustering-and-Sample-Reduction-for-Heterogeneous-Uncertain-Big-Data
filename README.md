# Fuzzified-Clustering-and-Sample-Reduction-for-Heterogeneous-Uncertain-Big-Data (FCPC)

This repository implements the **FCPC methodology**: *Fuzzified Clustering and Sample Reduction for Intelligent High Performance Distributed Classification of Heterogeneous Uncertain Big Data*.  
It is designed for **high-dimensional datasets** (e.g., Higgs, SUSY, HepMass) and leverages **fuzzy clustering, weighted fuzzy sampling, stratified SRS, and parallelized classifier training**.

This work corresponds to the paper:

> Sherouk Samir Moawad, Magued Osman, Ahmed Shawky Moussa (2025).  
> *Fuzzified Clustering and Sample Reduction for Intelligent High Performance Distributed Classification of Heterogeneous Uncertain Big Data*.  
> **Statistics, Optimization & Information Computing**. DOI: [0.19139/soic-2310-5070-2275](https://api.semanticscholar.org/CorpusID:276331812)

---

## Repository Structure

data/ # See README inside folder for instructions on downloading datasets
scripts/
├─ sampling.R # Computes fuzzy membership, performs weighted fuzzy sampling, and stratified SRS per cluster
└─ classification.R # Trains classifiers per cluster in parallel and evaluates performance
results/ # Empty folder. Outputs from sampling and classification will be saved here

## FCPC Pipeline Overview

The FCPC methodology follows these steps:

1. **Fuzzy Clustering**  
   Compute fuzzy membership values for each data point across clusters to capture uncertainty and overlapping regions.

2. **Weighted Fuzzy Sampling**  
   Reduce the dataset while preserving cluster structure, giving higher sampling weights to points with higher membership values.

3. **Stratified Simple Random Sampling (SRS) per Cluster**  
   Further balance the dataset by stratifying within each cluster.

4. **Parallel Classifier Training**  
   Train multiple classifiers (multinomial logistic regression, Naive Bayes, Random Forest, Decision Tree) on cluster-specific samples in parallel.

5. **Evaluation**  
   Aggregate predictions from cluster-level classifiers and evaluate performance on the test set.

> ⚠️ **Important:** The sampling step **must** be performed first. The classification script uses the output from the sampling script to train and test classifiers.

---

## Workflow Diagram

Raw Data (downloaded into data/)
│
▼
Fuzzy Clustering
│
▼
Weighted Fuzzy Sampling
│
▼
Stratified SRS per Cluster
│
▼
Parallel Classifier Training
│
▼
Predictions & Evaluation
│
▼
Performance Metrics (saved in results/)