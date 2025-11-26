⚗️ Melting Point AIAdvanced Thermodynamic Prediction System using Machine LearningMelting Point AI is a Machine Learning application designed to predict the thermodynamic melting temperature ($T_m$) of chemical compounds instantly. By analyzing molecular structures (SMILES strings), it eliminates the need for expensive and time-consuming physical synthesis during the early stages of drug discovery and material science.🚀 Features1. 🧪 Single Molecule AnalysisSmart Input: Accepts raw SMILES strings or Common Names (e.g., "Aspirin", "Cholesterol").Auto-Identification: Uses PubChemPy to reverse-search and identify chemicals automatically.Physics Simulation: Calculates real-time physicochemical descriptors (Molecular Weight, LogP, H-Bonds) using RDKit.Explainable AI (XAI): integrated SHAP (SHapley Additive exPlanations) waterfall plots to visualize why the model predicted a specific temperature.2. 📊 Batch Validation EngineBulk Processing: Upload CSV datasets containing thousands of compounds.Automated Accuracy Reports: Calculates Mean Absolute Error (MAE) and $R^2$ Correlation on the fly.Visual Analytics: Generates Parity Plots (Actual vs. Predicted) and Error Distribution Histograms.Hybrid Data Support: Tested on organic drugs (Bradley Dataset) and raw chemical elements.🛠️ Tech StackFrontend: Streamlit (Custom CSS, Nature Palette)Machine Learning: XGBoost RegressorCheminformatics: RDKit, PubChemPyData Manipulation: Pandas, NumPyVisualization: Matplotlib, Seaborn, SHAP📂 Project Structuremelting-point-ai/
│
├── app.py                   # Main Streamlit Application
├── data_prep.py             # Script to merge Bradley & Elements datasets
├── train.py                 # (Optional) Model training script
├── requirements.txt         # Project dependencies
├── xgb_melting_point.pkl    # Trained XGBoost Model (Artifact)
│
└── datasets/
    ├── BradleyDoublePlusGoodMeltingPointDataset.csv
    └── Elements_melting_point.csv
⚡ Installation & Setup1. Clone the Repositorygit clone [https://github.com/your-username/melting-point-ai.git](https://github.com/your-username/melting-point-ai.git)
cd melting-point-ai
2. Create a Virtual Environment# Mac/Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
.\venv\Scripts\activate
3. Install Dependenciespip install -r requirements.txt
4. Run the Applicationstreamlit run app.py
