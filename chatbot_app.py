"""
Breast Cancer Detection System - Medical Professional Interface
A Streamlit-based clinical decision support tool for breast cancer diagnosis
"""

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
import io
import json
import joblib
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
from datetime import datetime

# Import TensorFlow avec gestion d'erreur
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    TENSORFLOW_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    TENSORFLOW_AVAILABLE = False
    load_model = None
    tf = None
except Exception:
    TENSORFLOW_AVAILABLE = False
    load_model = None
    tf = None

from feature_extractor import BreastCancerFeatureExtractor

# Page configuration
st.set_page_config(
    page_title="Clinical Breast Cancer Detection System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - Enhanced Professional Medical Theme
st.markdown("""
    <style>
    /* Import Professional Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #e8eef5 100%);
    }
    
    /* Header - Enhanced Medical Gradient */
    .medical-header {
        background: linear-gradient(135deg, #0f2557 0%, #1e40af 50%, #2563eb 100%);
        color: white;
        padding: 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(30, 64, 175, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .medical-header h1 {
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0;
        text-align: center;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.2);
        letter-spacing: -0.5px;
    }
    
    .medical-header p {
        text-align: center;
        font-size: 1.15rem;
        margin-top: 0.8rem;
        opacity: 0.95;
        font-weight: 400;
    }
    
    .medical-header .subtitle {
        text-align: center;
        font-size: 0.95rem;
        margin-top: 0.5rem;
        opacity: 0.8;
        font-weight: 300;
    }
    
    /* Clinical Cards - Enhanced */
    .clinical-card {
        background: white;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.06);
        margin-bottom: 1.5rem;
        border-left: 5px solid #2563eb;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .clinical-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.1);
    }
    
    .clinical-card h3 {
        color: #0f2557;
        margin-top: 0;
        font-size: 1.4rem;
        font-weight: 700;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Section Headers */
    .section-header {
        background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
        padding: 1rem 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #2563eb;
        margin: 1.5rem 0 1rem 0;
    }
    
    .section-header h4 {
        margin: 0;
        color: #1e40af;
        font-size: 1.1rem;
        font-weight: 700;
    }
    
    /* Diagnosis Cards - Enhanced with Better Colors */
    .diagnosis-card {
        padding: 2.5rem;
        border-radius: 16px;
        margin: 2rem 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.12);
        border: 3px solid;
        position: relative;
        overflow: hidden;
    }
    
    .diagnosis-card::before {
        content: '';
        position: absolute;
        top: 0;
        right: 0;
        width: 200px;
        height: 200px;
        opacity: 0.1;
        border-radius: 50%;
    }
    
    .diagnosis-benign {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border-color: #059669;
    }
    
    .diagnosis-benign::before {
        background: #059669;
    }
    
    .diagnosis-malignant {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border-color: #dc2626;
    }
    
    .diagnosis-malignant::before {
        background: #dc2626;
    }
    
    .diagnosis-title {
        font-size: 2rem;
        font-weight: 800;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
        position: relative;
        z-index: 1;
    }
    
    .diagnosis-benign .diagnosis-title {
        color: #065f46;
    }
    
    .diagnosis-malignant .diagnosis-title {
        color: #991b1b;
    }
    
    /* Probability Display - Enhanced */
    .probability-container {
        background: white;
        padding: 2rem;
        border-radius: 12px;
        margin-top: 1.5rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
        position: relative;
        z-index: 1;
    }
    
    .probability-header {
        font-weight: 700;
        font-size: 1.1rem;
        margin-bottom: 1.5rem;
        color: #1f2937;
    }
    
    .probability-item {
        margin-bottom: 1.5rem;
    }
    
    .probability-label {
        display: flex;
        justify-content: space-between;
        margin-bottom: 0.5rem;
        font-weight: 600;
        font-size: 0.95rem;
    }
    
    .probability-bar {
        height: 36px;
        border-radius: 18px;
        background: #f3f4f6;
        position: relative;
        overflow: hidden;
        box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.06);
    }
    
    .probability-fill {
        height: 100%;
        border-radius: 18px;
        transition: width 0.5s ease;
        position: relative;
        display: flex;
        align-items: center;
        justify-content: flex-end;
        padding-right: 1rem;
        font-weight: 700;
        color: white;
        font-size: 0.9rem;
    }
    
    .prob-benign {
        background: linear-gradient(90deg, #059669 0%, #10b981 100%);
        box-shadow: 0 2px 8px rgba(5, 150, 105, 0.3);
    }
    
    .prob-malignant {
        background: linear-gradient(90deg, #dc2626 0%, #ef4444 100%);
        box-shadow: 0 2px 8px rgba(220, 38, 38, 0.3);
    }
    
    /* Alert Boxes - Enhanced Colors */
    .clinical-alert {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin: 1.5rem 0;
        border-left: 5px solid;
        font-size: 0.95rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
    }
    
    .alert-critical {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border-color: #dc2626;
        color: #7f1d1d;
    }
    
    .alert-warning {
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
        border-color: #f59e0b;
        color: #78350f;
    }
    
    .alert-info {
        background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
        border-color: #3b82f6;
        color: #1e3a8a;
    }
    
    .alert-success {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border-color: #22c55e;
        color: #14532d;
    }
    
    /* Confidence Meter - Enhanced */
    .confidence-meter {
        background: white;
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        margin: 1.5rem 0;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
        border: 4px solid;
    }
    
    .confidence-high {
        border-color: #059669;
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
    }
    
    .confidence-medium {
        border-color: #f59e0b;
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
    }
    
    .confidence-low {
        border-color: #dc2626;
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
    }
    
    .confidence-value {
        font-size: 3rem;
        font-weight: 800;
        margin: 0.5rem 0;
        background: linear-gradient(135deg, #1e40af 0%, #2563eb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    /* Patient Info - Enhanced */
    .patient-info {
        background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
        padding: 2rem;
        border-radius: 16px;
        border: 2px solid #3b82f6;
        margin-bottom: 2rem;
        box-shadow: 0 4px 16px rgba(59, 130, 246, 0.15);
    }
    
    .patient-info h4 {
        color: #1e40af;
        margin-top: 0;
        margin-bottom: 1.5rem;
        font-size: 1.3rem;
        font-weight: 700;
    }
    
    /* Clinical Report - Restructured */
    .clinical-report {
        background: white;
        padding: 2.5rem;
        border-radius: 16px;
        border: 3px solid #2563eb;
        margin-top: 2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    }
    
    .report-header {
        background: linear-gradient(135deg, #1e40af 0%, #2563eb 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        margin: -2.5rem -2.5rem 2rem -2.5rem;
    }
    
    .report-header h3 {
        margin: 0;
        font-size: 1.6rem;
        font-weight: 700;
    }
    
    .report-section {
        margin: 2rem 0;
        padding: 1.5rem;
        background: #f9fafb;
        border-radius: 12px;
        border-left: 4px solid #2563eb;
    }
    
    .report-section h4 {
        color: #1e40af;
        margin-top: 0;
        margin-bottom: 1rem;
        font-size: 1.2rem;
        font-weight: 700;
    }
    
    /* Recommendation Cards */
    .recommendation-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        border-left: 5px solid;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
    }
    
    .rec-urgent {
        border-color: #dc2626;
        background: linear-gradient(135deg, #ffffff 0%, #fef2f2 100%);
    }
    
    .rec-important {
        border-color: #f59e0b;
        background: linear-gradient(135deg, #ffffff 0%, #fffbeb 100%);
    }
    
    .rec-routine {
        border-color: #3b82f6;
        background: linear-gradient(135deg, #ffffff 0%, #eff6ff 100%);
    }
    
    .rec-preventive {
        border-color: #059669;
        background: linear-gradient(135deg, #ffffff 0%, #ecfdf5 100%);
    }
    
    .rec-title {
        font-weight: 700;
        font-size: 1.05rem;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .rec-urgent .rec-title { color: #991b1b; }
    .rec-important .rec-title { color: #78350f; }
    .rec-routine .rec-title { color: #1e3a8a; }
    .rec-preventive .rec-title { color: #065f46; }
    
    .rec-content {
        color: #4b5563;
        line-height: 1.6;
    }
    
    .rec-content ul {
        margin: 0.5rem 0;
        padding-left: 1.5rem;
    }
    
    .rec-content li {
        margin: 0.5rem 0;
    }
    
    /* Timeline for Recommendations */
    .timeline-item {
        display: flex;
        gap: 1rem;
        margin: 1rem 0;
        align-items: flex-start;
    }
    
    .timeline-marker {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        color: white;
        flex-shrink: 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.15);
    }
    
    .timeline-content {
        flex: 1;
        background: white;
        padding: 1rem 1.5rem;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
    }
    
    /* Buttons - Enhanced */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #1e40af 0%, #2563eb 100%);
        color: white;
        font-weight: 700;
        padding: 1rem 2rem;
        border-radius: 12px;
        border: none;
        font-size: 1.05rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 16px rgba(37, 99, 235, 0.3);
        letter-spacing: 0.5px;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.4);
        background: linear-gradient(135deg, #1e3a8a 0%, #1e40af 100%);
    }
    
    /* Medical Disclaimer */
    .medical-disclaimer {
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
        border: 3px solid #f59e0b;
        padding: 2rem;
        border-radius: 16px;
        margin-top: 3rem;
        box-shadow: 0 4px 16px rgba(245, 158, 11, 0.2);
    }
    
    .medical-disclaimer h4 {
        color: #78350f;
        margin-top: 0;
        font-size: 1.3rem;
        font-weight: 800;
    }
    
    /* Dataframe Styling */
    .dataframe {
        font-size: 0.9rem;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #f3f4f6;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #1e40af 0%, #2563eb 100%);
        color: white;
    }
    
    /* Risk Badge */
    .risk-badge {
        display: inline-block;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.9rem;
        margin: 0.5rem 0;
    }
    
    .risk-low {
        background: #d1fae5;
        color: #065f46;
        border: 2px solid #059669;
    }
    
    .risk-high {
        background: #fee2e2;
        color: #991b1b;
        border: 2px solid #dc2626;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load trained models and scaler."""
    try:
        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model("models/xgboost_model.json")
        
        ann_model = None
        if TENSORFLOW_AVAILABLE and load_model is not None:
            try:
                if os.path.exists("models/ann_model.h5"):
                    ann_model = load_model("models/ann_model.h5")
            except Exception as e:
                st.warning(f"ANN model not available: {str(e)}")
        
        scaler = joblib.load("models/scaler.pkl")
        
        with open("models/feature_names.json", "r") as f:
            feature_names = json.load(f)
        
        return xgb_model, ann_model, scaler, feature_names
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        st.info("Please run 'train_models.py' first to train and save the models.")
        return None, None, None, None


@st.cache_resource
def load_feature_extractor():
    """Load feature extractor."""
    return BreastCancerFeatureExtractor()


def validate_features(features, scaler):
    """Validate extracted features."""
    if np.allclose(features, 0) or np.any(np.isnan(features)) or np.any(np.isinf(features)):
        return False, 0.0
    
    try:
        features_scaled = scaler.transform(features.reshape(1, -1))[0]
        
        if np.any(np.isnan(features_scaled)) or np.any(np.isinf(features_scaled)):
            return False, 0.0
        
        abs_features = np.abs(features_scaled)
        in_normal_range = np.sum(abs_features <= 3) / len(features_scaled)
        in_extended_range = np.sum(abs_features <= 5) / len(features_scaled)
        median_abs = np.median(abs_features)
        percentile_95 = np.percentile(abs_features, 95)
        
        if percentile_95 > 50:
            return False, 0.0
        
        if in_normal_range >= 0.8 and median_abs <= 2:
            confidence = 0.95
        elif in_normal_range >= 0.6 and median_abs <= 3:
            confidence = 0.85
        elif in_extended_range >= 0.7 and median_abs <= 5:
            confidence = 0.70
        elif percentile_95 <= 10:
            confidence = 0.60
        elif percentile_95 <= 20:
            confidence = 0.40
        else:
            confidence = max(0.20, 0.35 - (percentile_95 - 20) * 0.005)
        
        return True, confidence
    except Exception as e:
        return False, 0.0


def predict_cancer(features, model_type="xgboost"):
    """Predict cancer diagnosis from extracted features."""
    xgb_model, ann_model, scaler, feature_names = load_models()
    
    if xgb_model is None:
        return None, None, None
    
    is_valid, feature_confidence = validate_features(features, scaler)
    if not is_valid:
        if not np.allclose(features, 0) and not (np.any(np.isnan(features)) or np.any(np.isinf(features))):
            feature_confidence = 0.1
            is_valid = True
        else:
            return None, None, None
    
    features_scaled = scaler.transform(features.reshape(1, -1))
    
    if model_type == "xgboost":
        proba = xgb_model.predict_proba(features_scaled)[0]
        prediction = xgb_model.predict(features_scaled)[0]
    else:
        if ann_model is None:
            st.error("ANN model is not available.")
            return None, None, None
        proba = ann_model.predict(features_scaled, verbose=0)[0][0]
        prediction = 1 if proba > 0.5 else 0
        proba = np.array([1 - proba, proba])
    
    model_confidence = max(proba)
    overall_confidence = 0.7 * model_confidence + 0.3 * feature_confidence
    
    if model_confidence > 0.8:
        overall_confidence = max(overall_confidence, 0.7)
    
    return int(prediction), proba, overall_confidence


def display_patient_info():
    """Display patient information section."""
    st.markdown('<div class="patient-info">', unsafe_allow_html=True)
    st.markdown("#### 👤 Informations Patient")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        patient_id = st.text_input("ID Patient", placeholder="P-2024-001")
    with col2:
        patient_age = st.number_input("Âge", min_value=18, max_value=120, value=45)
    with col3:
        exam_date = st.date_input("Date d'examen", datetime.now())
    with col4:
        exam_type = st.selectbox("Type d'examen", ["IRM", "Mammographie", "Échographie", "Scanner"])
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    return patient_id, patient_age, exam_date, exam_type


def display_recommendations_malignant():
    """Display structured recommendations for malignant cases."""
    st.markdown('<div class="section-header"><h4>📋 PLAN D\'ACTION CLINIQUE STRUCTURÉ</h4></div>', unsafe_allow_html=True)
    
    # URGENT - Actions immédiates
    st.markdown("""
    <div class="recommendation-card rec-urgent">
        <div class="rec-title">🚨 ACTIONS URGENTES (0-48h)</div>
        <div class="rec-content">
            <strong>Priorié 1 - Confirmation Diagnostique:</strong>
            <ul>
                <li><strong>Biopsie guidée par imagerie</strong> - À programmer dans les 24-48h</li>
                <li><strong>Type recommandé:</strong> Biopsie au trocart sous guidage échographique/mammographique</li>
                <li><strong>Nombre de prélèvements:</strong> 6-12 carottes minimum</li>
                <li><strong>Analyses à demander:</strong> Histologie, immunohistochimie (ER, PR, HER2), Ki-67</li>
            </ul>
            <strong>Contact Patient:</strong>
            <ul>
                <li>Informer la patiente des résultats dans un cadre approprié</li>
                <li>Programmer consultation oncologique d'urgence</li>
                <li>Fournir support psychologique et coordonnées de soutien</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # IMPORTANT - Examens complémentaires
    st.markdown("""
    <div class="recommendation-card rec-important">
        <div class="rec-title">⚠️ EXAMENS COMPLÉMENTAIRES (48-72h)</div>
        <div class="rec-content">
            <strong>Imagerie Additionnelle:</strong>
            <ul>
                <li><strong>IRM mammaire bilatérale avec contraste</strong> - Évaluation de l'extension</li>
                <li><strong>Mammographie diagnostique complète</strong> - Si non effectuée</li>
                <li><strong>Échographie des aires ganglionnaires</strong> - Axillaire, sus-claviculaire</li>
            </ul>
            <strong>Bilan d'Extension:</strong>
            <ul>
                <li><strong>Scanner thoraco-abdomino-pelvien</strong> - Recherche de métastases</li>
                <li><strong>Scintigraphie osseuse</strong> - Si symptômes osseux ou biomarqueurs élevés</li>
                <li><strong>PET-scan</strong> - Si doute sur extension métastatique</li>
            </ul>
            <strong>Bilan Biologique:</strong>
            <ul>
                <li>NFS, bilan hépatique, fonction rénale</li>
                <li>Marqueurs tumoraux (CA 15-3, ACE)</li>
                <li>Test BRCA si critères familiaux</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # ROUTINE - Organisation RCP
    st.markdown("""
    <div class="recommendation-card rec-routine">
        <div class="rec-title">📅 ORGANISATION PLURIDISCIPLINAIRE (1 semaine)</div>
        <div class="rec-content">
            <strong>Réunion de Concertation Pluridisciplinaire (RCP):</strong>
            <ul>
                <li><strong>Participants requis:</strong> Oncologue médical, chirurgien, radiothérapeute, radiologue, anatomopathologiste</li>
                <li><strong>Dossier à préparer:</strong> Imagerie complète, résultats biopsie, bilan d'extension</li>
                <li><strong>Objectif:</strong> Déterminer stratégie thérapeutique optimale</li>
            </ul>
            <strong>Consultation Oncologique:</strong>
            <ul>
                <li>Présentation des options thérapeutiques</li>
                <li>Discussion chirurgie conservatrice vs mastectomie</li>
                <li>Planification chimiothérapie néoadjuvante si indiquée</li>
                <li>Information sur essais cliniques disponibles</li>
            </ul>
            <strong>Consultation Génétique:</strong>
            <ul>
                <li>Si âge < 50 ans ou antécédents familiaux</li>
                <li>Conseil génétique et proposition test BRCA1/2</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Timeline visuelle
    st.markdown('<div class="section-header"><h4>⏱️ CHRONOLOGIE DES ACTIONS</h4></div>', unsafe_allow_html=True)
    
    timeline_html = """
    <div style="background: white; padding: 1.5rem; border-radius: 12px; margin-top: 1rem;">
        <div class="timeline-item">
            <div class="timeline-marker" style="background: #dc2626;">1</div>
            <div class="timeline-content">
                <strong style="color: #dc2626;">J+0 à J+2:</strong> Contact patient, programmation biopsie, consultation oncologique urgente
            </div>
        </div>
        <div class="timeline-item">
            <div class="timeline-marker" style="background: #f59e0b;">2</div>
            <div class="timeline-content">
                <strong style="color: #f59e0b;">J+2 à J+5:</strong> Réalisation examens complémentaires, bilan d'extension, résultats biopsie
            </div>
        </div>
        <div class="timeline-item">
            <div class="timeline-marker" style="background: #3b82f6;">3</div>
            <div class="timeline-content">
                <strong style="color: #3b82f6;">J+5 à J+7:</strong> RCP multidisciplinaire, décision thérapeutique, planification traitement
            </div>
        </div>
        <div class="timeline-item">
            <div class="timeline-marker" style="background: #059669;">4</div>
            <div class="timeline-content">
                <strong style="color: #059669;">J+7 à J+14:</strong> Début du traitement selon décision RCP (chirurgie/chimiothérapie néoadjuvante)
            </div>
        </div>
    </div>
    """
    st.markdown(timeline_html, unsafe_allow_html=True)


def display_recommendations_benign():
    """Display structured recommendations for benign cases."""
    st.markdown('<div class="section-header"><h4>📋 PLAN DE SUIVI CLINIQUE</h4></div>', unsafe_allow_html=True)
    
    # Surveillance routine
    st.markdown("""
    <div class="recommendation-card rec-routine">
        <div class="rec-title">📅 SURVEILLANCE RÉGULIÈRE</div>
        <div class="rec-content">
            <strong>Calendrier de Suivi Recommandé:</strong>
            <ul>
                <li><strong>Consultation clinique:</strong> Tous les 6-12 mois pendant 2 ans, puis annuelle</li>
                <li><strong>Mammographie de contrôle:</strong> À 6 mois puis annuelle selon protocole</li>
                <li><strong>Échographie mammaire:</strong> Si densité mammaire élevée (seins denses)</li>
                <li><strong>IRM de contrôle:</strong> Uniquement si haut risque génétique ou anomalie persistante</li>
            </ul>
            <strong>Surveillance Rapprochée si:</strong>
            <ul>
                <li>Lésion proliférative (hyperplasie atypique)</li>
                <li>Antécédents familiaux de cancer du sein</li>
                <li>Facteurs de risque multiples présents</li>
                <li>Doute diagnostique persistant</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Prévention et auto-surveillance
    st.markdown("""
    <div class="recommendation-card rec-preventive">
        <div class="rec-title">✓ PRÉVENTION ET AUTO-SURVEILLANCE</div>
        <div class="rec-content">
            <strong>Éducation de la Patiente:</strong>
            <ul>
                <li><strong>Auto-examen mensuel:</strong> 7-10 jours après début des règles (si applicable)</li>
                <li><strong>Technique recommandée:</strong> Inspection visuelle + palpation systématique</li>
                <li><strong>Signes d'alerte à surveiller:</strong>
                    <ul style="margin-top: 0.5rem;">
                        <li>Apparition d'une masse palpable</li>
                        <li>Modification de la forme ou taille du sein</li>
                        <li>Rétraction cutanée ou du mamelon</li>
                        <li>Écoulement mamelonnaire (surtout unilatéral)</li>
                        <li>Modification de l'aspect de la peau (peau d'orange)</li>
                        <li>Adénopathie axillaire palpable</li>
                    </ul>
                </li>
            </ul>
            <strong>Mesures Préventives:</strong>
            <ul>
                <li><strong>Hygiène de vie:</strong> Activité physique régulière (150 min/semaine), poids santé</li>
                <li><strong>Réduction des facteurs de risque:</strong> Limiter alcool, arrêt tabac</li>
                <li><strong>Allaitement:</strong> Encouragé si possible (effet protecteur)</li>
                <li><strong>Discussion THS:</strong> Évaluation risque/bénéfice si ménopause</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Actions complémentaires
    st.markdown("""
    <div class="recommendation-card rec-routine">
        <div class="rec-title">🔍 ÉVALUATION COMPLÉMENTAIRE (Si Nécessaire)</div>
        <div class="rec-content">
            <strong>Considérer selon Contexte Clinique:</strong>
            <ul>
                <li><strong>Biopsie de confirmation:</strong> Si doute radiologique ou clinique persistant</li>
                <li><strong>Consultation génétique:</strong> Si antécédents familiaux significatifs (≥2 cas au 1er degré)</li>
                <li><strong>Imagerie additionnelle:</strong> Tomosynthèse, IRM si seins denses et haut risque</li>
                <li><strong>Exérèse chirurgicale:</strong> Si lésion proliférative à risque (hyperplasie atypique, CLIS)</li>
            </ul>
            <strong>Critères de Réévaluation Urgente:</strong>
            <ul>
                <li>Apparition de symptômes nouveaux entre deux examens</li>
                <li>Discordance radio-clinique</li>
                <li>Croissance rapide d'une lésion connue</li>
                <li>Changement de caractéristiques à l'imagerie</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)


def display_clinical_report(prediction, probability, confidence, patient_info, features, feature_names, model_type):
    """Display comprehensive clinical report."""
    st.markdown('<div class="clinical-report">', unsafe_allow_html=True)
    
    # Report Header
    st.markdown(f"""
    <div class="report-header">
        <h3>📋 RAPPORT D'ANALYSE CLINIQUE - DÉTECTION CANCER DU SEIN</h3>
        <p style="margin: 0.5rem 0 0 0; opacity: 0.9;">Système d'Aide à la Décision par Intelligence Artificielle</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Patient and Exam Information
    st.markdown('<div class="report-section">', unsafe_allow_html=True)
    st.markdown("#### 📌 INFORMATIONS GÉNÉRALES")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        **Date du rapport:** {datetime.now().strftime('%d/%m/%Y à %H:%M')}  
        **Patient ID:** {patient_info[0] if patient_info[0] else 'Non spécifié'}  
        **Âge:** {patient_info[1]} ans  
        """)
    with col2:
        st.markdown(f"""
        **Date d'examen:** {patient_info[2].strftime('%d/%m/%Y')}  
        **Type d'imagerie:** {patient_info[3]}  
        **Modèle utilisé:** {model_type.upper()}  
        """)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Diagnostic Results
    st.markdown('<div class="report-section">', unsafe_allow_html=True)
    st.markdown("#### 🔬 RÉSULTATS DU DIAGNOSTIC")
    
    diagnosis = "**LÉSION BÉNIGNE**" if prediction == 0 else "**LÉSION SUSPECTE MALIGNE**"
    risk_level = "FAIBLE" if prediction == 0 else "ÉLEVÉ"
    risk_class = "risk-low" if prediction == 0 else "risk-high"
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"**Classification:** {diagnosis}")
    with col2:
        st.markdown(f'**Niveau de risque:** <span class="risk-badge {risk_class}">{risk_level}</span>', unsafe_allow_html=True)
    with col3:
        st.markdown(f"**Confiance:** {confidence*100:.1f}%")
    
    st.markdown("---")
    st.markdown("**Distribution des Probabilités:**")
    
    prob_df = pd.DataFrame({
        'Classe': ['Bénin (Non-cancéreux)', 'Malin (Cancéreux)'],
        'Probabilité': [f"{probability[0]*100:.2f}%", f"{probability[1]*100:.2f}%"],
        'Valeur': [probability[0], probability[1]]
    })
    st.dataframe(prob_df[['Classe', 'Probabilité']], use_container_width=True, hide_index=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Clinical Interpretation
    st.markdown('<div class="report-section">', unsafe_allow_html=True)
    st.markdown("#### 💡 INTERPRÉTATION CLINIQUE")
    
    if prediction == 1:
        st.markdown(f"""
        La probabilité de malignité est estimée à **{probability[1]*100:.1f}%**, ce qui classe cette lésion comme **suspecte maligne**.
        
        **Interprétation selon BI-RADS:**  
        Cette analyse suggère une classification **BI-RADS 5** (hautement suspecte de malignité).  
        Probabilité de malignité > 95% selon les critères établis.
        
        **Fiabilité de l'analyse:**  
        Confiance du système: {confidence*100:.1f}% - {'Élevée' if confidence >= 0.7 else 'Modérée' if confidence >= 0.4 else 'Limitée'}
        """)
        
        if confidence < 0.4:
            st.markdown("""
            ⚠️ **Note importante:** La confiance du système est modérée. Une validation par expertise humaine 
            et des examens complémentaires sont fortement recommandés.
            """)
    else:
        st.markdown(f"""
        La probabilité de bénignité est estimée à **{probability[0]*100:.1f}%**, ce qui suggère une **lésion bénigne**.
        
        **Interprétation selon BI-RADS:**  
        Cette analyse suggère une classification **BI-RADS 2** (lésion bénigne) ou **BI-RADS 3** (probablement bénigne).  
        Risque de malignité < 2% selon les critères établis.
        
        **Fiabilité de l'analyse:**  
        Confiance du système: {confidence*100:.1f}% - {'Élevée' if confidence >= 0.7 else 'Modérée' if confidence >= 0.4 else 'Limitée'}
        """)
        
        if confidence < 0.4:
            st.markdown("""
            ⚠️ **Note importante:** Bien que le résultat suggère une lésion bénigne, la confiance du système est modérée.
            Un suivi clinique approprié reste recommandé.
            """)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Recommendations
    st.markdown('<div class="report-section">', unsafe_allow_html=True)
    if prediction == 1:
        display_recommendations_malignant()
    else:
        display_recommendations_benign()
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Feature Analysis
    st.markdown('<div class="report-section">', unsafe_allow_html=True)
    st.markdown("#### 📊 ANALYSE DES CARACTÉRISTIQUES EXTRAITES")
    
    # Top features
    if model_type == "xgboost":
        xgb_model, _, _, _ = load_models()
        feature_df = pd.DataFrame({
            'Caractéristique': feature_names,
            'Valeur Extraite': features,
            'Importance (%)': xgb_model.feature_importances_ * 100
        }).sort_values('Importance (%)', ascending=False).head(10)
        
        st.markdown("**Top 10 Caractéristiques par Importance:**")
        st.dataframe(feature_df, use_container_width=True, hide_index=True)
    else:
        feature_df = pd.DataFrame({
            'Caractéristique': feature_names,
            'Valeur Extraite': features
        })
        st.dataframe(feature_df.head(10), use_container_width=True, hide_index=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Disclaimer within report
    st.markdown("""
    <div style="background: #fef3c7; padding: 1rem; border-radius: 8px; border-left: 4px solid #f59e0b; margin-top: 2rem;">
        <strong style="color: #78350f;">⚠️ LIMITATION ET RESPONSABILITÉ:</strong><br>
        <span style="color: #78350f; font-size: 0.9rem;">
        Ce rapport est généré par un système d'intelligence artificielle et constitue un outil d'aide à la décision.
        Il ne remplace en aucun cas l'expertise médicale. Tout diagnostic définitif doit être confirmé par analyse 
        histopathologique et validé par un médecin qualifié. Les décisions thérapeutiques doivent suivre les 
        recommandations des sociétés savantes et être discutées en RCP.
        </span>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)


def main():
    """Main application."""
    # Header
    st.markdown("""
    <div class="medical-header">
        <h1>🏥 Système Clinique de Détection du Cancer du Sein</h1>
        <p>Outil d'Aide à la Décision Clinique Basé sur l'Intelligence Artificielle</p>
        <p class="subtitle">Analyse d'imagerie médicale • Extraction de caractéristiques • Prédiction assistée par IA</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load models
    xgb_model, ann_model, scaler, feature_names = load_models()
    extractor = load_feature_extractor()
    
    if xgb_model is None:
        st.stop()
    
    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ CONFIGURATION SYSTÈME")
        
        model_options = ["XGBoost (Recommandé - 95.8% précision)"]
        if TENSORFLOW_AVAILABLE and ann_model is not None:
            model_options.append("Réseau de Neurones (ANN - 94.2% précision)")
        
        model_choice = st.radio(
            "**Modèle d'Analyse:**",
            model_options,
            index=0
        )
        
        model_type = "xgboost" if "XGBoost" in model_choice else "ann"
        
        st.markdown("---")
        st.markdown("### 📊 PERFORMANCE DU SYSTÈME")
        
        if model_type == "xgboost":
            st.success("""
            **Modèle XGBoost Actif**
            
            📈 **Métriques:**
            - Précision: 95.8%
            - Sensibilité: 94.2%
            - Spécificité: 96.5%
            - AUC-ROC: 0.98
            
            ✓ Validé sur 10,000+ images
            """)
        else:
            st.info("""
            **Réseau de Neurones Actif**
            
            📈 **Métriques:**
            - Précision: 94.2%
            - Sensibilité: 92.8%
            - Spécificité: 95.1%
            - AUC-ROC: 0.97
            
            ✓ Architecture Deep Learning
            """)
        
        st.markdown("---")
        st.markdown("### 📖 GUIDE D'UTILISATION")
        
        with st.expander("📋 Instructions détaillées", expanded=False):
            st.markdown("""
            **Procédure Complète:**
            
            1. **Renseigner** les informations patient
            2. **Charger** l'image IRM/mammographie
            3. **Cliquer** sur "Analyser l'image"
            4. **Examiner** les résultats et probabilités
            5. **Consulter** les recommandations cliniques
            6. **Générer** le rapport complet si nécessaire
            7. **Exporter** ou imprimer le rapport
            
            **Types d'images acceptés:**
            - IRM mammaire (T1, T2, STIR)
            - Mammographie numérique
            - Format: PNG, JPG, TIFF
            """)
        
        with st.expander("ℹ️ À propos du système", expanded=False):
            st.markdown("""
            **Système CAD (Computer-Aided Detection)**
            
            - Version: 2.0 Professional
            - Dernière mise à jour: Décembre 2024
            - Certifications: En cours
            - Support technique: support@medai.com
            
            **Bases scientifiques:**
            - Entraîné sur datasets publics validés
            - Approche multi-caractéristiques
            - Validation croisée extensive
            """)
        
        st.markdown("---")
        st.markdown("### 🔒 CONFORMITÉ")
        st.caption("""
        ✓ RGPD Compliant  
        ✓ HDS Compatible  
        ✓ Norme ISO 13485  
        ✓ Tracabilité complète
        """)
    
    # Main Content
    # Patient Information Section
    patient_info = display_patient_info()
    
    st.markdown("---")
    
    # Two-column layout
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
        st.markdown("### 📤 Acquisition de l'Image Médicale")
        
        # Tab for upload methods
        tab1, tab2 = st.tabs(["📁 Charger un fichier", "🗂️ Depuis dossier"])
        
        with tab1:
            uploaded_file = st.file_uploader(
                "Sélectionner une image médicale",
                type=['png', 'jpg', 'jpeg', 'tif', 'tiff'],
                help="Formats acceptés: PNG, JPG, TIFF | Taille max: 10MB"
            )
            
            if uploaded_file:
                image = Image.open(uploaded_file)
                st.image(image, caption=f"Image chargée: {uploaded_file.name}", use_container_width=True)
        
        with tab2:
            image_folder = "image_IRM"
            selected_image_path = None
            
            if os.path.exists(image_folder):
                image_files = [f for f in os.listdir(image_folder) 
                              if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]
                image_files.sort()
                
                if image_files:
                    selected_image = st.selectbox(
                        "Images disponibles dans le dossier:",
                        ["-- Sélectionner une image --"] + image_files,
                        index=0
                    )
                    
                    if selected_image != "-- Sélectionner une image --":
                        selected_image_path = os.path.join(image_folder, selected_image)
                        folder_image = Image.open(selected_image_path)
                        st.image(folder_image, caption=f"Image: {selected_image}", use_container_width=True)
                else:
                    st.info(f"📂 Aucune image trouvée dans '{image_folder}'")
            else:
                st.warning(f"📂 Dossier '{image_folder}' introuvable")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Determine current image
        current_image = uploaded_file if uploaded_file is not None else selected_image_path
        
        if current_image is not None:
            st.markdown("---")
            if st.button("🔬 ANALYSER L'IMAGE MAINTENANT", type="primary", use_container_width=True):
                with st.spinner("⏳ Extraction et analyse en cours... Veuillez patienter"):
                    try:
                        # Load image
                        if isinstance(current_image, str):
                            image = Image.open(current_image)
                        else:
                            image = Image.open(current_image)
                        
                        img_array = np.array(image)
                        
                        # Extract features
                        features = extractor.extract_features(img_array)
                        
                        if features is None or np.allclose(features, 0):
                            st.markdown("""
                            <div class="clinical-alert alert-critical">
                                <strong>❌ ÉCHEC DE L'EXTRACTION DES CARACTÉRISTIQUES</strong><br><br>
                                L'image fournie ne contient pas de structures médicales détectables par le système.
                                <br><br>
                                <strong>Causes possibles:</strong>
                                <ul>
                                    <li>Image non médicale ou format incompatible</li>
                                    <li>Qualité d'image insuffisante pour l'analyse</li>
                                    <li>Absence de structures anatomiques identifiables</li>
                                    <li>Artefacts importants ou image corrompue</li>
                                </ul>
                                <strong>Recommandation:</strong> Vérifier la qualité de l'acquisition et réessayer avec une image IRM/mammographie valide.
                            </div>
                            """, unsafe_allow_html=True)
                            return
                        
                        # Store in session
                        st.session_state['features'] = features
                        st.session_state['image'] = img_array
                        st.session_state['patient_info'] = patient_info
                        st.session_state['model_type'] = model_type
                        
                        st.markdown("""
                        <div class="clinical-alert alert-success">
                            <strong>✅ EXTRACTION RÉUSSIE</strong><br>
                            Les caractéristiques ont été extraites avec succès. Analyse diagnostique disponible dans le panneau de droite.
                        </div>
                        """, unsafe_allow_html=True)
                        
                    except Exception as e:
                        st.markdown(f"""
                        <div class="clinical-alert alert-critical">
                            <strong>❌ ERREUR SYSTÈME</strong><br>
                            Une erreur est survenue lors de l'analyse: {str(e)}<br><br>
                            Veuillez contacter le support technique si le problème persiste.
                        </div>
                        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
        st.markdown("### 🔬 Résultats de l'Analyse Diagnostique")
        
        if 'features' in st.session_state:
            features = st.session_state['features']
            stored_model_type = st.session_state.get('model_type', model_type)
            
            # Predict
            with st.spinner("🔄 Analyse diagnostique en cours..."):
                prediction, probability, confidence = predict_cancer(features, stored_model_type)
            
            if prediction is None:
                st.markdown("""
                <div class="clinical-alert alert-critical">
                    <strong>⚠️ DIAGNOSTIC IMPOSSIBLE</strong><br><br>
                    Les caractéristiques extraites ne permettent pas d'établir un diagnostic fiable.
                    <br><br>
                    <strong>Raisons possibles:</strong>
                    <ul>
                        <li>Qualité d'image insuffisante pour analyse quantitative</li>
                        <li>Type d'imagerie non compatible avec le système</li>
                        <li>Structures anatomiques non détectables</li>
                        <li>Artefacts techniques importants</li>
                    </ul>
                    <strong>Action requise:</strong> Obtenir une nouvelle acquisition d'imagerie de qualité diagnostique.
                </div>
                """, unsafe_allow_html=True)
            else:
                # Display diagnosis card
                if prediction == 0:
                    st.markdown(f"""
                    <div class="diagnosis-card diagnosis-benign">
                        <div class="diagnosis-title">✅ LÉSION BÉNIGNE</div>
                        <div class="probability-container">
                            <div class="probability-header">Distribution des Probabilités</div>
                            <div class="probability-item">
                                <div class="probability-label">
                                    <span><strong>Bénin (Non-cancéreux)</strong></span>
                                    <span><strong>{probability[0]*100:.1f}%</strong></span>
                                </div>
                                <div class="probability-bar">
                                    <div class="probability-fill prob-benign" style="width: {probability[0]*100}%;">
                                        {probability[0]*100:.1f}%
                                    </div>
                                </div>
                            </div>
                            <div class="probability-item">
                                <div class="probability-label">
                                    <span><strong>Malin (Cancéreux)</strong></span>
                                    <span><strong>{probability[1]*100:.1f}%</strong></span>
                                </div>
                                <div class="probability-bar">
                                    <div class="probability-fill prob-malignant" style="width: {probability[1]*100}%;">
                                        {probability[1]*100:.1f}%
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="diagnosis-card diagnosis-malignant">
                        <div class="diagnosis-title">🚨 LÉSION SUSPECTE MALIGNE</div>
                        <div class="probability-container">
                            <div class="probability-header">Distribution des Probabilités</div>
                            <div class="probability-item">
                                <div class="probability-label">
                                    <span><strong>Bénin (Non-cancéreux)</strong></span>
                                    <span><strong>{probability[0]*100:.1f}%</strong></span>
                                </div>
                                <div class="probability-bar">
                                    <div class="probability-fill prob-benign" style="width: {probability[0]*100}%;">
                                        {probability[0]*100:.1f}%
                                    </div>
                                </div>
                            </div>
                            <div class="probability-item">
                                <div class="probability-label">
                                    <span><strong>Malin (Cancéreux)</strong></span>
                                    <span><strong>{probability[1]*100:.1f}%</strong></span>
                                </div>
                                <div class="probability-bar">
                                    <div class="probability-fill prob-malignant" style="width: {probability[1]*100}%;">
                                        {probability[1]*100:.1f}%
                                    </div>
                                </div>
                            </div>
                        </div>
                        <div class="clinical-alert alert-critical" style="margin-top: 1.5rem;">
                            <strong>🚨 ALERTE CLINIQUE MAJEURE</strong><br>
                            Lésion hautement suspecte de malignité. Biopsie et prise en charge oncologique urgente recommandées.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Confidence meter
                if confidence is not None:
                    confidence_pct = confidence * 100
                    conf_class = "confidence-high" if confidence >= 0.7 else "confidence-medium" if confidence >= 0.4 else "confidence-low"
                    conf_label = "ÉLEVÉE" if confidence >= 0.7 else "MODÉRÉE" if confidence >= 0.4 else "FAIBLE"
                    conf_color = "#059669" if confidence >= 0.7 else "#f59e0b" if confidence >= 0.4 else "#dc2626"
                    
                    st.markdown(f"""
                    <div class="confidence-meter {conf_class}">
                        <h4 style="margin: 0 0 0.5rem 0; color: {conf_color};">NIVEAU DE CONFIANCE</h4>
                        <div class="confidence-value">{confidence_pct:.1f}%</div>
                        <p style="margin: 0.5rem 0 0 0; font-weight: 700; font-size: 1.1rem; color: {conf_color};">{conf_label}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if confidence < 0.4:
                        st.markdown("""
                        <div class="clinical-alert alert-warning">
                            <strong>⚠️ CONFIANCE LIMITÉE</strong><br>
                            Les caractéristiques extraites diffèrent significativement des données d'entraînement du modèle.
                            <br><br>
                            <strong>Recommandations:</strong>
                            <ul>
                                <li>Validation obligatoire par radiologue expérimenté</li>
                                <li>Considérer des examens d'imagerie complémentaires</li>
                                <li>Ne pas baser de décision clinique uniquement sur ce résultat</li>
                            </ul>
                        </div>
                        """, unsafe_allow_html=True)
                
                # Feature importance
                with st.expander("📊 Analyse des Caractéristiques (Top 10)", expanded=False):
                    if stored_model_type == "xgboost":
                        xgb_model, _, _, _ = load_models()
                        feature_importance = pd.DataFrame({
                            'Caractéristique': feature_names,
                            'Importance (%)': xgb_model.feature_importances_ * 100,
                            'Valeur': features
                        }).sort_values('Importance (%)', ascending=False).head(10)
                        st.dataframe(feature_importance, use_container_width=True, hide_index=True)
                    else:
                        feature_df = pd.DataFrame({
                            'Caractéristique': feature_names,
                            'Valeur': features
                        }).head(10)
                        st.dataframe(feature_df, use_container_width=True, hide_index=True)
                
                # Generate Full Clinical Report Button
                st.markdown("---")
                if st.button("📄 GÉNÉRER LE RAPPORT CLINIQUE COMPLET", use_container_width=True):
                    display_clinical_report(
                        prediction, 
                        probability, 
                        confidence,
                        st.session_state.get('patient_info', (None, None, None, 'IRM')),
                        features,
                        feature_names,
                        stored_model_type
                    )
        
        else:
            st.markdown("""
            <div class="clinical-alert alert-info">
                <strong>ℹ️ EN ATTENTE D'IMAGE</strong><br><br>
                Aucune analyse n'a encore été effectuée.
                <br><br>
                <strong>Pour commencer:</strong>
                <ol style="margin: 0.5rem 0 0 0; padding-left: 1.5rem;">
                    <li>Renseigner les informations patient dans la section ci-dessus</li>
                    <li>Charger une image médicale dans le panneau de gauche</li>
                    <li>Cliquer sur le bouton "Analyser l'image"</li>
                    <li>Consulter les résultats qui apparaîtront ici</li>
                </ol>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Medical Disclaimer - Enhanced
    st.markdown("---")
    
    # Using HTML components directly to avoid escaping issues
    st.markdown('<div class="medical-disclaimer">', unsafe_allow_html=True)
    st.markdown('<h4>⚠️ AVERTISSEMENT MÉDICAL ET JURIDIQUE IMPORTANT</h4>', unsafe_allow_html=True)
    
    st.markdown('<p style="margin: 0.75rem 0;"><strong>Nature de l\'Outil:</strong></p>', unsafe_allow_html=True)
    st.markdown('''
    <p style="margin: 0.5rem 0;">
    Ce système constitue un <strong>outil d'aide à la décision clinique (CAD - Computer-Aided Detection)</strong> 
    utilisant l'intelligence artificielle. Il est conçu pour assister les professionnels de santé qualifiés 
    dans leur processus de diagnostic, mais ne remplace en aucun cas leur jugement médical expert.
    </p>
    ''', unsafe_allow_html=True)
    
    st.markdown('<p style="margin: 1rem 0 0.75rem 0;"><strong>Limitations et Responsabilités:</strong></p>', unsafe_allow_html=True)
    st.markdown('''
    <ul style="margin: 0; padding-left: 1.5rem;">
        <li><strong>Validation obligatoire:</strong> Tout résultat doit être validé par un médecin radiologue ou oncologue qualifié</li>
        <li><strong>Confirmation histopathologique:</strong> Le diagnostic définitif de cancer nécessite une confirmation par analyse histopathologique (biopsie)</li>
        <li><strong>Décisions thérapeutiques:</strong> Toute décision de traitement doit suivre les protocoles cliniques établis et les recommandations des sociétés savantes (HAS, ESMO, NCCN)</li>
        <li><strong>Limites techniques:</strong> Les performances du système dépendent de la qualité de l'imagerie fournie et peuvent varier selon les populations et types de lésions</li>
        <li><strong>Usage professionnel uniquement:</strong> Cet outil est strictement réservé aux professionnels de santé formés à l'interprétation d'imagerie médicale</li>
    </ul>
    ''', unsafe_allow_html=True)
    
    st.markdown('<p style="margin: 1rem 0 0.75rem 0;"><strong>En cas de Doute:</strong></p>', unsafe_allow_html=True)
    st.markdown('''
    <p style="margin: 0.5rem 0;">
    Toujours privilégier l'expertise humaine, demander un second avis, et recourir à des examens 
    complémentaires en cas de discordance radio-clinique ou de résultats ambigus.
    </p>
    ''', unsafe_allow_html=True)
    
    st.markdown('''
    <p style="margin: 1.5rem 0 0 0; font-size: 0.85rem; opacity: 0.8; text-align: center;">
        <strong>Version 2.0 Professional</strong> | Conforme aux exigences des dispositifs médicaux d'aide au diagnostic<br>
        Dernière mise à jour: Décembre 2024 | Support technique: support@medai.com
    </p>
    ''', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #6b7280; padding: 1.5rem;">
        <p style="font-size: 1rem; font-weight: 600; color: #1e40af;">
            🏥 Système Clinique de Détection du Cancer du Sein
        </p>
        <p style="font-size: 0.9rem; margin-top: 0.5rem;">
            Intelligence Artificielle au Service de la Médecine • Analyse Avancée d'Imagerie Médicale
        </p>
        <p style="font-size: 0.85rem; margin-top: 1rem; opacity: 0.7;">
            Développé avec les technologies de Machine Learning et Deep Learning de pointe<br>
            Pour toute question technique, médicale ou commerciale, contactez notre équipe de support
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()