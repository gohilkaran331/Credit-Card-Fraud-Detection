# Credit Card Fraud Detection using Machine Learning

## Project Overview
This project implements a machine learning–based system to detect fraudulent credit card transactions from historical transaction data. The focus is on handling highly imbalanced data and accurately identifying fraudulent activity.

## Project Purpose and Key Functionalities
The purpose of this project is to build and evaluate supervised machine learning models that can classify credit card transactions as either legitimate or fraudulent. Using a real-world dataset with anonymized features, the project performs exploratory data analysis, preprocesses transaction data, addresses class imbalance, and trains classification models such as Logistic Regression and Random Forest. The system evaluates model performance using metrics suitable for imbalanced datasets, including precision, recall, F1-score, and confusion matrices, with special emphasis on minimizing missed fraud cases.

## Setup and Execution Instructions

### Prerequisites
Ensure that you have the following installed on your system:
- Python 3.8 or higher
- Jupyter Notebook or JupyterLab

### Required Libraries
Install the required Python libraries using pip:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

### Project Files
- `Credit_Card_Fraud_Detection.ipynb` – Main Jupyter Notebook containing data analysis, model training, and evaluation
- `README.md` – Project documentation

### Running the Code
1. Clone or download the project repository to your local machine.
2. Place the Kaggle *Credit Card Fraud Detection* dataset (`creditcard.csv`) in the project directory (or update the file path in the notebook).
3. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
4. Open `Credit_Card_Fraud_Detection.ipynb`.
5. Run all cells sequentially from top to bottom.

## Reproducing the Results
To reproduce the results presented in this project:
1. Use the same dataset version from Kaggle (284,807 transactions with PCA features V1–V28).
2. Do not modify the random seed values used for train-test splitting and model initialization.
3. Execute all notebook cells in order to ensure consistent preprocessing, model training, and evaluation.
4. Compare evaluation metrics (precision, recall, F1-score, and confusion matrix) with those reported in the notebook output.

Following these steps will allow you to fully reproduce the experiments and results obtained in this project.

