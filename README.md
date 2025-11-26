# ⚗️ Melting Point AI

A Machine Learning Web Application built with Streamlit that predicts the thermodynamic Melting Point of chemical compounds based on their molecular structure.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0%2B-red)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange)

## 📖 Overview
This project uses XGBoost Regressor to analyze molecular structures (SMILES strings). Users can input single molecules or upload datasets to instantly predict melting temperatures ($T_m$), helping researchers in drug discovery and material science filter candidates without expensive physical synthesis.

Approach & Algorithms

This project utilizes advanced regression techniques to capture the complex, non-linear relationships between molecular structure and thermodynamic properties:

Feature Engineering (RDKit): Transforming raw text (SMILES) into quantitative physics (Molecular Weight, LogP, H-Bond Donors/Acceptors).

XGBoost Regressor: The primary model used for its efficiency and accuracy in handling structured chemical data.

SHAP Analysis: Integrated for model explainability, visualizing feature contributions (e.g., how aromatic rings increase melting point).

📊 Dataset

Input: SMILES strings (Simplified Molecular Input Line Entry System) converted into 8 physicochemical descriptors.

Target: Melting Point ($^\circ$C converted to Kelvin).

Source:

Jean-Claude Bradley Open Melting Point Dataset (Organic compounds).

Chemical Elements Dataset (Raw elements).

📂 Project Structure

├── datasets/
│   ├── BradleyDoublePlusGoodMeltingPointDataset.csv  # Organic training data
│   └── Elements melting point .csv                   # Inorganic training data
├── app.py                                            # Main Streamlit Web Application
├── data_prep.py                                      # Script for data merging & cleaning
├── train.py                                          # (Optional) Model training script
├── xgb_melting_point.pkl                             # Serialized Model Artifact
├── requirements.txt                                  # List of dependencies
└── README.md                                         # Project documentation


✨ Features

Interactive Web Interface: Built with Streamlit for easy user interaction.

Smart Search: Auto-resolves common names (e.g., "Aspirin") to chemical structures using PubChem.

Dual Analysis Modes:

Single Prediction: Analyze one molecule with SHAP visualizations.

Batch Validation: Process bulk CSV datasets and generate accuracy reports (Parity Plots).

🛠️ Installation & Setup

Clone the repository:

git clone [https://github.com/your-username/melting-point-prediction.git](https://github.com/your-username/melting-point-prediction.git)
cd melting-point-prediction


Create a Virtual Environment:

# Mac/Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
.\venv\Scripts\activate


Install Dependencies:

pip install -r requirements.txt


Run the Application:

streamlit run app.py


