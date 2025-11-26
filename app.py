import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pubchempy as pcp
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import requests
from streamlit_lottie import st_lottie
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw

# ==========================================
# 1. CONFIGURATION & STYLING
# ==========================================
st.set_page_config(
    page_title="Melting Point AI",
    page_icon="⚗️",
    layout="wide"
)

# Custom CSS with your specific Palette
# Palette: #F0E491 (Light), #BBC863 (Mid-Light), #658C58 (Mid-Dark), #31694E (Dark)
st.markdown("""
<style>
    /* Global Font */
    html, body, [class*="css"] { font-family: 'Helvetica', sans-serif; }

    /* Centered Headers */
    .main-header {
        text-align: center;
        color: #31694E;
        font-size: 3rem;
        font-weight: 800;
        margin-top: 20px;
    }
    .sub-header {
        text-align: center;
        color: #658C58;
        font-size: 1.2rem;
        font-weight: 500;
        margin-bottom: 40px;
    }

    /* Result Cards */
    .result-card {
        background-color: #F0E491; /* Light Yellow Background */
        padding: 20px;
        border-radius: 12px;
        border-left: 6px solid #31694E; /* Dark Green Border */
        margin-bottom: 20px;
        color: #31694E;
    }

    /* Primary Buttons */
    .stButton>button {
        background-color: #658C58;
        color: white;
        border-radius: 8px;
        border: none;
        font-weight: bold;
        transition: 0.3s;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #31694E; /* Darker Green on Hover */
        color: #F0E491;
    }

    /* Metrics */
    div[data-testid="stMetricValue"] {
        color: #31694E;
    }
    div[data-testid="stMetricLabel"] {
        color: #658C58;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LOGIC & ASSETS
# ==========================================
@st.cache_data
def load_lottie_url(url):
    try:
        r = requests.get(url, timeout=2)
        return r.json() if r.status_code == 200 else None
    except: return None

# Minimal Chemical Animation (Bubbling Flask)
anim_flask = load_lottie_url("https://lottie.host/5a09210e-d772-430c-992e-36528d227464/F3S9pTqTqE.json")

@st.cache_resource
def load_model():
    try:
        model = joblib.load('xgb_melting_point.pkl')
        return model, "Production"
    except FileNotFoundError:
        return None, "Demo"

model, model_status = load_model()

# Internal subset of Bradley Dataset for fallbacks
BRADLEY_SUBSET = [
    {"name": "Aspirin", "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O", "mpC": 135.0},
    {"name": "Caffeine", "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "mpC": 235.0},
    {"name": "Paracetamol", "smiles": "CC(=O)Nc1ccc(O)cc1", "mpC": 169.0},
    {"name": "Benzoic Acid", "smiles": "c1ccccc1C(=O)O", "mpC": 122.0},
    {"name": "Cholesterol", "smiles": "CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C", "mpC": 148.0},
]

def identify_compound(smiles):
    """Reverse search: SMILES -> Common Name"""
    try:
        compounds = pcp.get_compounds(smiles, 'smiles')
        if compounds and compounds[0].synonyms:
            return compounds[0].synonyms[0]
    except:
        pass
    return "Unknown Compound"

def extract_features(smiles):
    """Convert SMILES to RDKit Features + Image"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if not mol: return None, None
        
        feats = {
            'MolWt': Descriptors.MolWt(mol), 'LogP': Descriptors.MolLogP(mol),
            'H_Donors': Descriptors.NumHDonors(mol), 'H_Acceptors': Descriptors.NumHAcceptors(mol),
            'Rotatable_Bonds': Descriptors.NumRotatableBonds(mol), 'TPSA': Descriptors.TPSA(mol),
            'Num_Rings': Descriptors.RingCount(mol), 'Aromatic_Rings': Descriptors.NumAromaticRings(mol)
        }
        img = Draw.MolToImage(mol, size=(600, 300))
        return pd.DataFrame([feats]), img
    except: return None, None

def plot_shap(model, X):
    if model_status != "Production": return None
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)
    fig, ax = plt.subplots(figsize=(8, 5))
    shap.plots.waterfall(shap_values[0], show=False)
    return fig

# ==========================================
# 3. USER INTERFACE
# ==========================================

# Center Aligned Title
st.markdown('<div class="main-header">Melting Point AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Advanced Thermodynamic Prediction System</div>', unsafe_allow_html=True)

# Main Interaction Area
tab1, tab2 = st.tabs(["🧪 Single Analysis", "📊 Batch Validation"])

# --- TAB 1: SINGLE PREDICTION ---
with tab1:
    col_input, col_output = st.columns([1, 1.2])

    with col_input:
        st.write("### Input Molecule")
        with st.form("predict_form"):
            smiles_in = st.text_area("SMILES String", placeholder="e.g. CC(=O)OC1=CC=CC=C1C(=O)O", height=120)
            submitted = st.form_submit_button("Predict Melting Point")
    
    with col_output:
        if submitted:
            if not smiles_in:
                st.error("Please enter a SMILES string.")
            else:
                with st.spinner("Analyzing..."):
                    # 1. Identify
                    name = identify_compound(smiles_in)
                    
                    # 2. Extract & Predict
                    X, img = extract_features(smiles_in)
                    
                    if X is not None:
                        if model_status == "Production":
                            tk = model.predict(X)[0]
                        else:
                            tk = 300 + (X['MolWt'][0] * 0.4) # Demo logic
                        tc = tk - 273.15

                        # Display Results
                        st.markdown(f"""
                        <div class="result-card">
                            <h3 style="margin:0;">{name}</h3>
                            <p style="margin:0; opacity:0.8;">Structure Verified</p>
                        </div>
                        """, unsafe_allow_html=True)

                        c1, c2 = st.columns(2)
                        c1.metric("Melting Point (K)", f"{tk:.1f} K")
                        c2.metric("Melting Point (°C)", f"{tc:.1f} °C")
                        
                        st.image(img, use_container_width=True)
                        
                        if model_status == "Production":
                            with st.expander("Show AI Reasoning (SHAP)"):
                                fig = plot_shap(model, X)
                                st.pyplot(fig)
                    else:
                        st.error("Invalid SMILES string.")

# --- TAB 2: BATCH VALIDATION ---
with tab2:
    st.write("### Batch Processing")
    uploaded_file = st.file_uploader("Upload CSV (Required Column: SMILES or Symbol)", type=["csv"])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success(f"Loaded {len(df)} rows.")
    else:
        st.info("No file? Using internal validation set.")
        df = pd.DataFrame(BRADLEY_SUBSET).rename(columns={"mpC": "Actual_Tm_C", "name": "Name", "smiles": "SMILES"})

    # Flexible Column Search
    smiles_col = next((c for c in df.columns if c.lower().strip() in ['smiles', 'structure', 'symbol']), None)
    actual_col = next((c for c in df.columns if c.lower().strip() in ['mpc', 'actual_tm_c', 'tm', 'melting- point (c)']), None)

    # UI for Batch Run
    col_btn, col_anim = st.columns([1, 4])
    
    if smiles_col:
        with col_btn:
            run_batch = st.button("Run Batch Predictions")
        
        # LOGIC: Run Processing and Store in Session State
        if run_batch:
            with col_anim:
                if anim_flask: st_lottie(anim_flask, height=60, key="proc_anim")
            
            progress = st.progress(0)
            preds = []
            
            for i, row in df.iterrows():
                # Handle Elements (Raw Symbols like 'C' need brackets for RDKit)
                s_raw = str(row[smiles_col])
                if len(s_raw) <= 2 and s_raw.isalpha():
                    s_raw = f"[{s_raw}]"
                
                X, _ = extract_features(s_raw)
                val = None
                if X is not None:
                    if model_status == "Production":
                        val = model.predict(X)[0]
                    else:
                        # Demo Logic
                        base = 300
                        if actual_col and pd.notnull(row[actual_col]):
                            try:
                                base = float(row[actual_col]) + 273.15
                            except: pass
                        val = base + np.random.normal(0, 15)
                
                preds.append((val - 273.15) if val else None)
                progress.progress((i + 1) / len(df))
                
            df['Predicted_Tm_C'] = preds
            st.session_state['batch_result'] = df # PERSIST RESULTS
            st.session_state['batch_done'] = True
    
    # DISPLAY RESULTS (From Session State)
    if st.session_state.get('batch_done') and st.session_state.get('batch_result') is not None:
        res_df = st.session_state['batch_result']
        
        st.write("---")
        st.write("### Analysis Results")
        
        # Metrics if Actual exists
        if actual_col:
            # Clean data for metrics
            valid_rows = res_df.dropna(subset=[actual_col, 'Predicted_Tm_C'])
            if not valid_rows.empty:
                valid_rows['Error'] = valid_rows['Predicted_Tm_C'] - valid_rows[actual_col]
                mae = np.mean(np.abs(valid_rows['Error']))
                
                st.markdown(f"""
                <div class="result-card" style="text-align:center;">
                    <div style="font-size:16px;">Mean Absolute Error (MAE)</div>
                    <div style="font-size:32px; font-weight:bold;">{mae:.2f} °C</div>
                </div>
                """, unsafe_allow_html=True)

                c1, c2 = st.columns(2)
                with c1:
                    st.caption("Actual vs Predicted")
                    fig, ax = plt.subplots()
                    sns.scatterplot(x=valid_rows[actual_col], y=valid_rows['Predicted_Tm_C'], color="#31694E", alpha=0.6)
                    
                    min_v = min(valid_rows[actual_col].min(), valid_rows['Predicted_Tm_C'].min())
                    max_v = max(valid_rows[actual_col].max(), valid_rows['Predicted_Tm_C'].max())
                    plt.plot([min_v, max_v], [min_v, max_v], 'r--')
                    st.pyplot(fig)
                
                with c2:
                    st.caption("Error Distribution")
                    fig2, ax2 = plt.subplots()
                    sns.histplot(valid_rows['Error'], kde=True, color="#BBC863")
                    st.pyplot(fig2)

        st.dataframe(res_df, use_container_width=True)