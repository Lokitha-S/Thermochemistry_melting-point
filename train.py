import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.model_selection import train_test_split

print("--- Starting Training Script ---")

# 1. Check for Data (or create dummy data if missing)
try:
    df = pd.read_csv('train.csv')
    print("Loaded real dataset 'train.csv'")
except FileNotFoundError:
    print("⚠️ 'train.csv' not found. Generating DUMMY data for demonstration...")
    # Create fake data so the pipeline works
    data = {
        'SMILES': ['C', 'CC', 'CCC', 'CCO', 'CC(=O)O'] * 100,
        'Tm': [100, 150, 200, 250, 300] * 100
    }
    df = pd.DataFrame(data)

# 2. Define Feature Extraction
def get_features(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            return [
                Descriptors.MolWt(mol),
                Descriptors.MolLogP(mol),
                Descriptors.NumHDonors(mol),
                Descriptors.NumHAcceptors(mol),
                Descriptors.NumRotatableBonds(mol),
                Descriptors.TPSA(mol),
                Descriptors.RingCount(mol),
                Descriptors.NumAromaticRings(mol)
            ]
        return [0]*8
    except:
        return [0]*8

print("Extracting features from SMILES...")
feature_cols = ['MolWt', 'LogP', 'H_Donors', 'H_Acceptors', 
                'Rotatable_Bonds', 'TPSA', 'Num_Rings', 'Aromatic_Rings']

X_data = [get_features(s) for s in df['SMILES']]
X = pd.DataFrame(X_data, columns=feature_cols)
y = df['Tm']

# 3. Train Model
print("Training XGBoost Model...")
model = xgb.XGBRegressor(n_estimators=100)
model.fit(X, y)

# 4. Save Model
joblib.dump(model, 'xgb_melting_point.pkl')
print("✅ Success! Model saved as 'xgb_melting_point.pkl'")