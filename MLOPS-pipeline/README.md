# MLOPS Project — Pipeline & Automation Layer

This repository contains the **Pipeline & Automation** implementation for the MLOps project.  
The pipeline orchestrates the full machine learning lifecycle using **Prefect**, following a strict team contract and role separation.

---

## 🎯 Purpose

The pipeline coordinates the following stages of the ML lifecycle:

1. Feature Engineering
2. Data Validation (Preflight)
3. Model Training
4. Model Evaluation
5. Model Registration (MLflow)

It does **not** implement ML logic itself — it **orchestrates** existing components written by other team members.

---

## 🧱 Role Responsibility

**Role:** Pipeline & Automation Engineer  

This layer is responsible for:
- Orchestrating execution order
- Enforcing data & schema contracts
- Managing retries and logging
- Ensuring end-to-end reproducibility
- Supporting dummy mode for isolated testing

This layer does **not**:
- Load raw datasets
- Engineer features
- Train or evaluate models
- Serve models via API

---

## 📁 Project Structure

