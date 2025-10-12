# MSc Data Science Dissertation Submission Package

## Project Title
**Explainable AI for Financial Security: An Interpretable Machine Learning Framework for Credit Card Fraud Detection**

This repository contains the complete submission package for the M.Sc. Data Science Semester 4 Dissertation.  
It includes the dissertation report, source code, synthetic dataset generator & presentation slides.

---

## Folder Structure

- **1.Project-Report/**
  - `23039142528-K.V.N.Kiran Kumar.pdf` : Main dissertation report

- **2.Source-Code/**
  - All project code: 
    - Jupyter notebooks: 'fraud-xai-full-pipeline-with-gcp-deployment.ipynb'
	- Python scripts: 'fraud-xai-full-pipeline-with-gcp-deployment.py'
	- requirements: 'requirements.txt'
	- environment files: 'environment.yml'
  - See [README_Code.md](2.Source-Code/README_Code.md) for detailed instructions

- **3.Data/** 
  - 'creditcard(Original-Kaggle-Dataset).csv' : The original Kaggle dataset (147 MB) has not been included in this package due to size limits. It
     can be downloaded directly from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
  - `creditcard(Synthetic-Dataset_with-50,000-rows)` : Synthetic Dataset with 50,000 rows
  - `data_preprocessing_notes.md` : Dataset details and preprocessing notes

- **4.Presentation/**
  - `23039142528-K.V.N.Kiran Kumar.pptx` : Presentation slides
 
- **README.md** : Master readme: describes folder structure & contents

---

## How to Start
1. First read the dissertation report in **1.Project-Report/**
2. Review the **presentation slides** in **4.Presentation/**
3. Review the dataset files in **3.Data/** (details in `data_preprocessing_notes.md`)
4. Explore and run the source code in **2.Source-Code/** (instructions in `README_Code.md`)

---

## Notes
- The dataset with 50,000 rows is **synthetic**, generated to mimic the Kaggle Credit Card Fraud dataset (ensures reproducibility).
- The package is structured to meet **M.Sc. Dissertation submission guidelines** (report + code + data + presentation).
- All results and explanations using the provided synthetic data are reproducable.

---

**Author:** K.V.N.Kiran Kumar  
**Program:** M.Sc. Data Science (Semester 4 Dissertation Project)  
