import pandas as pd
import numpy as np

def clean_and_merge():
    print("🔄 Loading Datasets...")
    
    # 1. Load the Organic Dataset (Bradley)
    # Columns detected: key, name, smiles, mpC, ...
    try:
        df_org = pd.read_csv('BradleyDoublePlusGoodMeltingPointDataset.csv')
        # Select only relevant cols
        df_org = df_org[['name', 'smiles', 'mpC']].copy()
        df_org.columns = ['Name', 'SMILES', 'Tm_C']
        df_org['Type'] = 'Organic'
        print(f"   ✅ Loaded {len(df_org)} organic compounds")
    except FileNotFoundError:
        print("   ❌ Error: Bradley dataset not found.")
        return

    # 2. Load the Elements Dataset
    # Columns detected: Melting- point (C), Name chemical element, Symbol, ...
    try:
        df_elem = pd.read_csv('Elements melting point .csv')
        # Clean column names (remove extra spaces if any)
        df_elem.columns = [c.strip() for c in df_elem.columns]
        
        # Select relevant cols
        # Note: 'Symbol' will be our SMILES, 'Melting- point (C)' is target
        df_elem = df_elem[['Name chemical element', 'Symbol', 'Melting- point (C)']].copy()
        df_elem.columns = ['Name', 'SMILES', 'Tm_C']
        
        # CRITICAL: Transform Symbols to explicit Atoms for RDKit
        # "C" -> "[C]" (Elemental Carbon), otherwise RDKit thinks it's Methane (CH4)
        df_elem['SMILES'] = df_elem['SMILES'].apply(lambda x: f"[{x}]")
        
        df_elem['Type'] = 'Element'
        print(f"   ✅ Loaded {len(df_elem)} elements")
    except FileNotFoundError:
        print("   ❌ Error: Elements dataset not found.")
        return

    # 3. Merge Datasets
    print("🔄 Merging...")
    df_final = pd.concat([df_org, df_elem], axis=0, ignore_index=True)

    # 4. Cleaning & Conversion
    # Convert to Numeric (force errors to NaN)
    df_final['Tm_C'] = pd.to_numeric(df_final['Tm_C'], errors='coerce')
    
    # Drop rows with missing targets or SMILES
    df_final.dropna(subset=['Tm_C', 'SMILES'], inplace=True)
    
    # Convert Celsius to Kelvin (K = C + 273.15)
    # This is efficient for the model as it avoids negative numbers for most compounds
    df_final['Tm_K'] = df_final['Tm_C'] + 273.15
    
    # Shuffle the dataset (Good for ML training)
    df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)

    # 5. Save Output
    output_filename = 'Final_Training_Dataset.csv'
    # Save only the columns needed for the App
    df_final[['Name', 'SMILES', 'Tm_K', 'Type']].to_csv(output_filename, index=False)
    
    print(f"🎉 Success! Created '{output_filename}' with {len(df_final)} rows.")
    print("   Columns: Name, SMILES, Tm_K, Type")

if __name__ == "__main__":
    clean_and_merge()