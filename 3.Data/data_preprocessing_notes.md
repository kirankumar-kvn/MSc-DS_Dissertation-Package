# Data Preprocessing Notes

This project uses a **synthetic dataset** designed to mimic the Kaggle Credit Card Fraud Detection dataset.

## Dataset Schema
- **Time**: Seconds elapsed between transactions (0–172792)
- **V1–V28**: PCA-like transformed features generated from multivariate normal distribution
- **Amount**: Transaction amount (positively skewed distribution, mean ≈ 100)
- **Class**: Target variable (0 = Non-Fraud, 1 = Fraud)

## Key Preprocessing Steps (as per dissertation report)
1. **Feature Scaling**:
   - StandardScaler applied to `Time` and `Amount`
   - V1–V28 left unchanged (already PCA-like normalized)

2. **Handling Class Imbalance**:
   - Original fraud ratio ≈ 0.172% preserved in synthetic dataset
   - **SMOTE (Synthetic Minority Oversampling Technique)** applied during training to balance fraud vs non-fraud

3. **Train/Test Split**:
   - 70:30 stratified split
   - Random seed fixed at 42 for reproducibility

4. **Pipeline Compatibility**:
   - Dataset schema identical to Kaggle (`Time`, `V1`...`V28`, `Amount`, `Class`)
   - Ensures reproducibility with provided scripts and notebooks

## Notes
- The provided `creditcard(Synthetic-Dataset_with-50,000-rows).csv` is a **50,000-row sample** for demonstration and submission purposes only.
- The full Kaggle Credit Card Fraud Detection dataset : 'creditcard(Original-Kaggle-Dataset).csv' used in experiments has **2,84,807 rows**.

