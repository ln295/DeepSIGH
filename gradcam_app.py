"""
Interactive GradCAM explorer — Streamlit app
Run with:  streamlit run gradcam_app.py
"""

import os
import io
import base64
import hashlib
from scipy.ndimage import uniform_filter1d
from skimage.filters import gaussian as sk_gaussian

import numpy as np
import torch
import torchxrayvision as xrv
import torchvision.transforms as T
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions

# ── Config ────────────────────────────────────────────────────────────────────
WEIGHTS        = 'densenet121-res224-nih'
THRESHOLD      = 0.60
CONTOUR_LEVELS = [0.4, 0.6, 0.8]
EXAMPLE_IMAGE  = os.path.join(os.path.dirname(__file__), 'example_pneumonia.png')
CHROMA_PATH    = os.path.join(os.path.dirname(__file__), 'chroma_radiology_db')
EMBED_MODEL    = 'text-embedding-3-small'
RAG_TOP_K      = 4

# ── Step 9 thresholds ─────────────────────────────────────────────────────────
THRESHOLD_HIGH       = 0.50
THRESHOLD_BORDERLINE = 0.20
NORMAL_SAFETY_GATE   = 0.70
UNCERTAINTY_FLOOR    = 0.25
OOD_TOP_SCORE_FLOOR  = 0.35
CONSOLIDATION_PNEUMONIA_THRESHOLD = 0.63

# ── Step 7: Challenge-class mapping ───────────────────────────────────────────
CHALLENGE_CLASSES = {
    'Normal':       ['No Finding'],
    'Pneumonia':    ['Pneumonia', 'Consolidation', 'Infiltration'],
    'Cardiac':      ['Cardiomegaly', 'Edema', 'Enlarged Cardiomediastinum'],
    'Pleural':      ['Effusion', 'Pleural_Thickening', 'Pneumothorax'],
    'Interstitial': ['Fibrosis', 'Emphysema', 'Atelectasis'],
    'Lesion':       ['Nodule', 'Mass', 'Lung Lesion'],
    'Other':        ['Fracture', 'Hernia'],
}

URGENCY_COLOURS = {
    'Normal':       ('#1a5c3a', '#e6f4eb'),
    'Pneumonia':    ('#8b1a1a', '#fce8e8'),
    'Cardiac':      ('#003e74', '#e8eef5'),
    'Pleural':      ('#003e74', '#e8eef5'),
    'Indeterminate':('#4e5d7a', '#f2ede4'),
}

RADIOLOGY_SYS = (
    'You are a NHS consultant radiologist with 10 years experience generating a structured chest X-ray report. '
    'You will receive a vector of probability scores (0-1) for 18 radiological findings '
    'from a pre-trained DenseNet-121 model (TorchXRayVision). '
    'Use this exact pipe-delimited format with NO section labels or numbering inside the values: '
    'CHEST X-RAY REPORT | IMAGE QC | PRIMARY FINDING | SECONDARY FINDINGS | CLINICAL SIGNIFICANCE | URGENCY | RECOMMENDATION. '
    'Each value must contain only the content, not the section name repeated. '
    'IMAGE QC must contain exactly three sub-fields separated by semicolons, with NO numbering or sub-field labels: '
    'first the modality and region (e.g. "Plain radiograph; Chest"); '
    'second the orientation (e.g. "PA projection, scapulae cleared"); '
    'third the film limitation (e.g. "No significant limitation"). '
    'Report borderline scores (0.20-0.40) and recommend follow-up investigations where relevant. '
    'If any image is not obviously a chest X-Ray, report "Image is not a chest X-Ray." '
    'Do not exceed 5 sentences. Be clinically precise. '
    'Base all RECOMMENDATIONS exclusively on NICE guidelines cited by name and year. '
    'Append: "AI-generated. Requires countersignature by a qualified radiologist before clinical use."'
)

RAG_DOCUMENTS = [
    {'id': 'cks_pneumonia_2024', 'text': (
        'NICE CKS — Pneumonia (2024): CXR confirms CAP. CURB-65 ≥3: hospital admission. '
        'CRP >100 mg/L: antibiotics. First-line oral amoxicillin. Follow-up CXR at 6 weeks for >50 or persistent symptoms.'),
     'metadata': {'pathology': 'Pneumonia', 'source': 'NICE CKS', 'guideline_year': '2024'}},
    {'id': 'nice_ng106_heart_failure_2023', 'text': (
        'NICE NG106 — Chronic Heart Failure (2023): CXR: cardiomegaly (CTR >0.50 PA), pulmonary congestion, Kerley B lines, effusions. '
        'BNP >400 pg/mL: specialist referral within 2 weeks.'),
     'metadata': {'pathology': 'Edema', 'source': 'NICE NG106', 'guideline_year': '2023'}},
    {'id': 'nice_ng115_copd_2019', 'text': (
        'NICE NG115 — COPD (2019): CXR excludes other diagnoses. Emphysema: hyperinflation, flattened diaphragms, bullae. '
        'Diagnosis requires spirometry FEV1/FVC <0.70.'),
     'metadata': {'pathology': 'Emphysema', 'source': 'NICE NG115', 'guideline_year': '2019'}},
    {'id': 'nice_ng12_lung_cancer_2021', 'text': (
        'NICE NG12 — Suspected Cancer (2021): Urgent CXR within 2 weeks for adults ≥40 with ≥2 symptoms. '
        'Suspicious CXR: immediate CT chest + 2-week-wait MDT referral.'),
     'metadata': {'pathology': 'Nodule', 'source': 'NICE NG12', 'guideline_year': '2021'}},
    {'id': 'cks_pleural_effusion_2024', 'text': (
        'NICE CKS — Pleural Effusion (2024): New unilateral effusion without obvious cause: same-day hospital referral. '
        'Malignant effusion: urgent CT and respiratory referral.'),
     'metadata': {'pathology': 'Effusion', 'source': 'NICE CKS', 'guideline_year': '2024'}},
    {'id': 'cks_pneumothorax_2022', 'text': (
        'ACR / NICE CKS — Pneumothorax (2022): Tension pneumothorax: clinical diagnosis, do not delay needle decompression. '
        'Chest drain if symptomatic or >2 cm rim on CXR.'),
     'metadata': {'pathology': 'Pneumothorax', 'source': 'ACR / NICE CKS', 'guideline_year': '2022'}},
]

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title='DeepSIGH',
    layout='wide',
    initial_sidebar_state='collapsed',
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .stApp { background: #080c14; color: #dde1ed; }

  /* Hide Streamlit chrome */
  #MainMenu, footer, header { visibility: hidden; }
  [data-testid="stDecoration"] { display: none; }
  .block-container { padding-top: 2rem !important; }

  /* ── Title block ── */
  .title-block {
    display: flex;
    align-items: center;
    gap: 20px;
    padding: 0 0 24px 0;
    border-bottom: 1px solid #151c2e;
    margin-bottom: 28px;
  }
  .title-icon {
    width: 68px; height: 68px;
    background: linear-gradient(135deg, #1a3a6e 0%, #0a1a3a 100%);
    border: 1px solid #1e3a6e;
    border-radius: 16px;
    display: flex; align-items: center; justify-content: center;
    font-size: 2rem; flex-shrink: 0;
    box-shadow: 0 2px 16px rgba(30, 58, 110, 0.5);
  }
  .title-text h1 {
    font-size: 3.6rem; font-weight: 700; color: #edf0f8;
    margin: 0 0 6px; letter-spacing: -1px;
    background: linear-gradient(100deg, #ffffff 0%, #a8c4ff 45%, #7b9ef0 70%, #c084fc 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .title-text p {
    font-size: 0.72rem; color: #3a4460; margin: 0; letter-spacing: 0.04em;
  }
  .title-upload {
    margin-left: auto;
    display: flex;
    align-items: center;
  }

  /* ── Section labels ── */
  .label {
    font-size: 0.65rem; font-weight: 600; letter-spacing: 0.1em;
    text-transform: uppercase; color: #3d4a66; margin-bottom: 10px;
  }

  /* ── Pathology buttons ── */
  div[data-testid="stButton"] > button {
    background: #0f1521 !important;
    border: 1px solid #1a2238 !important;
    border-radius: 7px !important;
    color: #8a96b0 !important;
    font-size: 0.68rem !important;
    font-weight: 500 !important;
    padding: 7px 4px !important;
    transition: border-color 0.12s, color 0.12s, background 0.12s !important;
    width: 100% !important;
    line-height: 1.45 !important;
  }
  div[data-testid="stButton"] > button:hover {
    background: #141d30 !important;
    border-color: #2e4070 !important;
    color: #dde1ed !important;
  }
  div[data-testid="stButton"] > button:focus {
    background: #162040 !important;
    border-color: #3d6abf !important;
    color: #ffffff !important;
    box-shadow: 0 0 0 2px rgba(61,106,191,0.25) !important;
  }


  /* ── Score badge ── */
  .badge {
    display: inline-block; padding: 2px 9px; border-radius: 20px;
    font-size: 0.68rem; font-weight: 600; letter-spacing: 0.03em;
  }
  .badge-high { background: rgba(210,50,65,0.15); color: #e06070; border: 1px solid rgba(210,50,65,0.25); }
  .badge-low  { background: rgba(40,100,200,0.15); color: #5a90d0; border: 1px solid rgba(40,100,200,0.25); }

  /* ── Tabs ── */
  [data-testid="stTabs"] [role="tablist"] {
    border-bottom: 1px solid #151c2e;
    gap: 4px;
  }
  [data-testid="stTabs"] [role="tab"] {
    font-size: 0.78rem !important;
    color: #4a5570 !important;
    padding: 6px 14px !important;
    border-radius: 6px 6px 0 0 !important;
  }
  [data-testid="stTabs"] [aria-selected="true"] {
    color: #dde1ed !important;
    border-bottom: 2px solid #3d6abf !important;
  }

  /* ── Divider ── */
  hr { border-color: #151c2e !important; margin: 1.2rem 0 !important; }

  /* ── Upload widget ── */
  [data-testid="stFileUploader"] section {
    background: #0b1020 !important;
    border: 1px dashed #1a2238 !important;
    border-radius: 8px !important;
    padding: 6px 10px !important;
  }
  [data-testid="stFileUploader"] label { display: none !important; }

  /* ── Images ── */
  .stImage img { border-radius: 8px; }

  /* ── Fullscreen expand button — always visible, larger ── */
  /* Override Streamlit's parent-hover-gated visibility */
  [data-testid="StyledFullScreenButton"],
  *:not(:hover) > [data-testid="StyledFullScreenButton"],
  *:not(:hover) [data-testid="StyledFullScreenButton"],
  div:not(:hover) [data-testid="StyledFullScreenButton"] {
    opacity: 1 !important;
    visibility: visible !important;
    pointer-events: auto !important;
    width: 2.6rem !important;
    height: 2.6rem !important;
    min-width: 2.6rem !important;
    min-height: 2.6rem !important;
    background: rgba(20, 28, 48, 0.9) !important;
    border: 1px solid #3a4460 !important;
    border-radius: 7px !important;
    top: 8px !important;
    right: 8px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    z-index: 999 !important;
  }
  [data-testid="StyledFullScreenButton"] svg {
    width: 1.2rem !important;
    height: 1.2rem !important;
    color: #c8cfe0 !important;
    stroke: #c8cfe0 !important;
  }
  [data-testid="StyledFullScreenButton"]:hover {
    background: rgba(61, 106, 191, 0.5) !important;
    border-color: #3d6abf !important;
  }

  /* ── Responsive status banner ── */
  .pneumonia-status {
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
  }
  .pneumonia-status__sign {
    font-size: 1.08rem;
    font-weight: 800;
    line-height: 1.25;
  }
  .pneumonia-status__meta {
    font-size: 0.82rem;
    color: #c8cfe0;
    line-height: 1.55;
    text-align: right;
    min-width: 260px;
  }

  @media (max-width: 900px) {
    .block-container {
      padding-left: 1.2rem !important;
      padding-right: 1.2rem !important;
    }
    .title-block {
      gap: 14px;
      padding-bottom: 18px;
      margin-bottom: 20px;
    }
    .title-icon {
      width: 56px;
      height: 56px;
      border-radius: 12px;
      font-size: 1.55rem;
    }
    .title-text h1 {
      font-size: 2.65rem;
    }
    [data-testid="stTabs"] [role="tablist"] {
      overflow-x: auto;
      flex-wrap: nowrap;
      scrollbar-width: thin;
    }
    [data-testid="stTabs"] [role="tab"] {
      flex: 0 0 auto;
      white-space: nowrap;
    }
  }

  @media (max-width: 640px) {
    .block-container {
      padding-top: 1rem !important;
      padding-left: 0.75rem !important;
      padding-right: 0.75rem !important;
    }
    .title-block {
      align-items: flex-start;
      gap: 10px;
    }
    .title-icon {
      width: 44px;
      height: 44px;
      border-radius: 10px;
      font-size: 1.25rem;
    }
    .title-text h1 {
      font-size: 2rem;
      line-height: 1.05;
    }
    .title-text p {
      font-size: 0.66rem;
      line-height: 1.45;
    }
    .pneumonia-status {
      align-items: flex-start;
      padding: 12px 14px;
    }
    .pneumonia-status__sign {
      width: 100%;
      font-size: 1rem;
    }
    .pneumonia-status__meta {
      width: 100%;
      min-width: 0;
      text-align: left;
      font-size: 0.76rem;
    }
    [data-testid="stTabs"] [role="tab"] {
      font-size: 0.72rem !important;
      padding: 6px 10px !important;
    }
    div[data-testid="stButton"] > button {
      min-height: 42px !important;
      font-size: 0.72rem !important;
      white-space: normal !important;
    }
    [data-testid="stFileUploader"] section {
      padding: 8px !important;
    }
  }
</style>
""", unsafe_allow_html=True)

# ── Model ─────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner='Loading DenseNet-121…')
def load_model(weights):
    m = xrv.models.DenseNet(weights=weights)
    m.eval()
    return m

model       = load_model(WEIGHTS)
PATHOLOGIES = [p for p in model.pathologies if p]

# ── Step 7: RAG vector store ───────────────────────────────────────────────────
@st.cache_resource(show_spinner='Building RAG knowledge base…')
def build_vector_store(api_key):
    ef  = embedding_functions.OpenAIEmbeddingFunction(api_key=api_key, model_name=EMBED_MODEL)
    col = chromadb.PersistentClient(path=CHROMA_PATH).get_or_create_collection(
        name='radiology_rag', embedding_function=ef, metadata={'hnsw:space': 'cosine'})
    existing = set(col.get()['ids'])
    new_docs  = [d for d in RAG_DOCUMENTS if d['id'] not in existing]
    if new_docs:
        col.add(ids=[d['id'] for d in new_docs],
                documents=[d['text'] for d in new_docs],
                metadatas=[d['metadata'] for d in new_docs])
    return col


def retrieve_rag_context(full_findings, pred_class, rag_col):
    _HIGH, _BORDER = 0.50, 0.20
    high   = [f'{p} {v:.2f}' for p, v in full_findings.items() if v >= _HIGH]
    border = [f'{p} {v:.2f}' for p, v in full_findings.items() if _BORDER <= v < _HIGH]
    query  = ('Chest X-ray. '
              + (('High confidence: ' + ', '.join(high) + '. ') if high else '')
              + (('Borderline: '      + ', '.join(border) + '.') if border else '')
              or 'Normal chest X-ray.')
    res = rag_col.query(query_texts=[query], n_results=min(RAG_TOP_K, rag_col.count()))
    retrieved_ids, retrieved_texts = res['ids'][0], res['documents'][0]
    if full_findings.get('Pneumothorax', 0) >= _HIGH and 'cks_pneumothorax_2022' not in retrieved_ids:
        u = rag_col.get(ids=['cks_pneumothorax_2022'])
        if u['documents']:
            retrieved_texts.insert(0, u['documents'][0])
    retrieved_texts.sort(key=lambda t: 0 if pred_class.lower() in t.lower() else 1)
    return '\n\n---\n\n'.join(retrieved_texts[:RAG_TOP_K])


def predict_challenge_class_from_probs(probs):
    prob_dict    = dict(zip(model.pathologies, probs))
    class_scores = {cls: float(np.mean([prob_dict.get(m, 0.0) for m in members]))
                    for cls, members in CHALLENGE_CLASSES.items()}
    pred_class   = max(class_scores, key=class_scores.get)
    return pred_class, class_scores[pred_class], class_scores


@st.cache_data(show_spinner='Generating GPT report…')
def classify_and_report(img_hash, weights, _probs, api_key):
    full_findings = {p: round(float(v), 3) for p, v in zip(model.pathologies, _probs) if p}
    pred_class, confidence, _ = predict_challenge_class_from_probs(_probs)
    rag_col     = build_vector_store(api_key)
    rag_context = retrieve_rag_context(full_findings, pred_class, rag_col)
    prompt = (f'18-pathology probability scores: {full_findings}\n'
              f'Top challenge-class prediction: {pred_class} (confidence {confidence:.3f}).\n'
              'Generate a structured radiological report.\n\n'
              '=== RETRIEVED NICE / CKS GUIDELINES ===\n' + rag_context)
    client = OpenAI(api_key=api_key)
    r = client.chat.completions.create(
        model='gpt-4o-mini',
        messages=[{'role': 'system', 'content': RADIOLOGY_SYS},
                  {'role': 'user',   'content': prompt}],
        temperature=0.1, max_tokens=300,
    )
    return pred_class, confidence, full_findings, r.choices[0].message.content


# ── Step 9: Clinical guardrails ───────────────────────────────────────────────
def apply_guardrails(pred_class, confidence, full_findings):
    alerts = []
    pneu_raw = full_findings.get('Pneumonia', 0)
    consolidation_raw = full_findings.get('Consolidation', 0)
    pneumonia_sign = pneu_raw >= THRESHOLD or consolidation_raw >= CONSOLIDATION_PNEUMONIA_THRESHOLD
    if pneu_raw >= THRESHOLD_BORDERLINE:
        alerts.append(f'⚠ EXPEDITED REVIEW — Pneumonia score {pneu_raw:.2f}')
    if consolidation_raw >= CONSOLIDATION_PNEUMONIA_THRESHOLD:
        alerts.append(f'⚠ CONSOLIDATION PNEUMONIA FLAG — Consolidation score {consolidation_raw:.2f} ≥ {CONSOLIDATION_PNEUMONIA_THRESHOLD:.2f}; flag as pneumonia sign')
    if confidence < UNCERTAINTY_FLOOR:
        alerts.append(f'⚠ UNCERTAIN — Max composite score {confidence:.2f} < {UNCERTAINTY_FLOOR} — Senior Radiologist Review Required')
    if pred_class == 'Normal' and confidence < NORMAL_SAFETY_GATE:
        pred_class = 'Indeterminate'
        alerts.append(f'⚠ Normal withheld — confidence {confidence:.2f} < {NORMAL_SAFETY_GATE} safety threshold')
    borderline = [(p, v) for p, v in full_findings.items()
                  if THRESHOLD_BORDERLINE <= v < THRESHOLD_HIGH
                  and p not in ('Pneumonia', 'Consolidation', 'Effusion', 'Infiltration')]
    if borderline:
        bl_str = ', '.join(f'{p} ({v:.2f})' for p, v in sorted(borderline, key=lambda x: -x[1])[:3])
        alerts.append(f'ℹ Borderline secondary findings: {bl_str}')
    if pneumonia_sign:
        alerts.append(f'💊 RECOMMENDATION — Pneumonia sign threshold met: Pneumonia {pneu_raw:.2f} / Consolidation {consolidation_raw:.2f}. Urgent clinical review advised for appropriate anti-infective treatment')
    return pred_class, alerts


def assess_model_uncertainty(scores_dict):
    ranked = sorted(scores_dict.items(), key=lambda x: x[1], reverse=True)
    top_name, top_score = ranked[0]
    uncertain = top_score < OOD_TOP_SCORE_FLOOR
    reasons = []
    if top_score < OOD_TOP_SCORE_FLOOR:
        reasons.append(f"top pathology score is low ({top_name} {top_score:.2f})")
    return uncertain, reasons


def assess_plain_chest_xray_appearance(pil_img):
    """
    Lightweight modality/field-of-view screen.
    Flags images that look unlike a plain PA/AP chest radiograph, such as
    angiographic/MR-style vascular images on a black background.
    """
    img = np.array(pil_img.convert('L')).astype(np.float32) / 255.0
    lo, hi = np.percentile(img, [1, 99])
    if hi > lo:
        img = np.clip((img - lo) / (hi - lo), 0, 1)
    h, w = img.shape
    sm = sk_gaussian(img, sigma=1.2)

    gy, gx = np.gradient(sm)
    grad = np.sqrt(gx ** 2 + gy ** 2)

    def _count_parallel_bands(mask, min_gap=3, min_width=2):
        count, run = 0, 0
        last_counted = -min_gap
        for i, active in enumerate(mask):
            if active:
                run += 1
                continue
            if run >= min_width and i - run - last_counted >= min_gap:
                count += 1
                last_counted = i
            run = 0
        if run >= min_width and len(mask) - run - last_counted >= min_gap:
            count += 1
        return count

    dark_frac = float(np.mean(sm < 0.12))
    bright_frac = float(np.mean(sm > 0.62))
    midtone_frac = float(np.mean((sm > 0.18) & (sm < 0.62)))
    strong_edge_frac = float(np.mean(grad > 0.030))
    central_top = sm[:max(1, int(h * 0.36)), int(w * 0.36):max(int(w * 0.64), int(w * 0.36) + 1)]
    central_top_bright = float(np.mean(central_top > 0.55))
    chest_rows = slice(int(h * 0.16), int(h * 0.72))
    left_lung = sm[chest_rows, int(w * 0.12):int(w * 0.46)]
    right_lung = sm[chest_rows, int(w * 0.54):int(w * 0.88)]
    left_rib_edges = np.abs(np.gradient(left_lung, axis=0))
    right_rib_edges = np.abs(np.gradient(right_lung, axis=0))
    rib_edge_threshold = 0.020
    left_row_coverage = np.mean(left_rib_edges > rib_edge_threshold, axis=1)
    right_row_coverage = np.mean(right_rib_edges > rib_edge_threshold, axis=1)
    bilateral_rib_mask = (left_row_coverage > 0.08) & (right_row_coverage > 0.08)
    bilateral_rib_rows = float(np.mean(bilateral_rib_mask))
    parallel_bone_count = _count_parallel_bands(bilateral_rib_mask)
    border = np.concatenate([
        sm[:max(1, int(h * 0.08)), :].ravel(),
        sm[-max(1, int(h * 0.08)):, :].ravel(),
        sm[:, :max(1, int(w * 0.08))].ravel(),
        sm[:, -max(1, int(w * 0.08)):].ravel(),
    ])
    dark_border_frac = float(np.mean(border < 0.12))

    signals, score = [], 0
    if dark_frac > 0.36 and midtone_frac < 0.42:
        signals.append('large black background with limited radiographic soft-tissue field')
        score += 2
    if dark_border_frac > 0.58:
        signals.append('mostly black image border, atypical for a plain chest radiograph')
        score += 1
    if strong_edge_frac > 0.055 and bright_frac > 0.012:
        signals.append('prominent thin high-contrast branching/vascular structures')
        score += 2
    if central_top_bright > 0.045:
        signals.append('bright central superior vascular column, atypical for a plain chest X-ray')
        score += 1
    if dark_frac > 0.30 and bright_frac > 0.018 and strong_edge_frac > 0.040:
        signals.append('angiographic-style contrast pattern rather than a plain radiograph')
        score += 2
    if parallel_bone_count >= 4:
        signals.append(f'{parallel_bone_count} parallel bilateral rib-like bone bands detected, supporting chest X-ray field')
        score -= 3
    elif parallel_bone_count <= 1:
        signals.append(f'only {parallel_bone_count} parallel bilateral rib-like bone band(s) detected')
        score += 2
    elif bilateral_rib_rows < 0.035:
        signals.append('limited bilateral rib-like bone structure detected')
        score += 1

    if score >= 5:
        return {
            'flag': 'POSSIBLE_NON_CHEST',
            'signals': signals,
            'summary': (
                'POSSIBLE NON-CHEST / UNSUPPORTED IMAGE — Image appearance is not consistent '
                'with a plain adult chest radiograph, including insufficient repeated bilateral '
                'rib-like bone bands. It may be angiographic/MR-style vascular imaging, a '
                'non-chest study, or another unsupported modality.'
            ),
        }
    return {'flag': 'CLEAR', 'signals': [], 'summary': 'Image appearance is compatible with a plain chest radiograph screen.'}


def assess_input_suitability(scores_dict, chest_dim, image_type):
    uncertain, uncertainty_reasons = assess_model_uncertainty(scores_dict)
    alerts = []

    if image_type is not None and image_type['flag'] == 'POSSIBLE_NON_CHEST':
        alerts.append(f"⚠ {image_type['summary']}")
    elif chest_dim is None:
        alerts.append(
            '⚠ POSSIBLE NON-CHEST / UNSUPPORTED IMAGE — A plausible chest field could not be '
            'reliably detected. This may be a non-chest X-ray, a non-radiograph image, a heavily '
            'cropped film, or an image outside the adult PA chest X-ray training distribution.'
        )
    elif chest_dim is not None and chest_dim['flag'] != 'CLEAR':
        severity = 'INPUT SUITABILITY WARNING'
        if chest_dim['flag'] == 'LIKELY_PAEDIATRIC':
            severity = 'INFERENCE SHOULD BE WITHHELD'
        alerts.append(f"⚠ {severity} — {chest_dim['summary']}")
    elif uncertain:
        alerts.append(
            '⚠ MODEL UNCERTAINTY — '
            f"{'; '.join(uncertainty_reasons)}. "
            'Treat the result as indeterminate and check that the image is an adult PA chest X-ray.'
        )

    return alerts


# ── Step 10: Report card renderer ─────────────────────────────────────────────
def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight', facecolor='#0f1117')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def render_report_card_html(pred_class, confidence, full_findings, report, alerts, gradcam_fig, edge_warnings=None):
    fg, bg   = URGENCY_COLOURS.get(pred_class, ('#4e5d7a', '#f2ede4'))
    border   = '#8b1a1a' if alerts else fg

    alert_html = ''.join(
        f'<div style="background:#fce8e8;border-left:4px solid #8b1a1a;padding:10px 14px;'
        f'margin-bottom:8px;border-radius:0 4px 4px 0;font-weight:700;color:#8b1a1a">{a}</div>'
        for a in alerts)

    sections = [s.strip() for s in report.split('|')]
    has_qc   = (len(sections) >= 7 and any(k in sections[1].lower()
                for k in ('modality','plain','projection','ap','pa','radiograph','qc')))
    if has_qc:
        import re as _re
        def _clean_qc(s):
            # Strip leading numbering like "(1)", "1.", "IMAGE QC:", and label prefixes
            s = _re.sub(r'^\s*(?:IMAGE\s+QC\s*:?\s*)?(?:\(\d\)|\d\.)\s*', '', s)
            # Strip known label prefixes e.g. "Modality & Region:", "Orientation:", "Film Limitation:"
            s = _re.sub(r'^(?:Modality\s*&\s*Region|Orientation|Film\s+Limitation)\s*:\s*', '', s, flags=_re.I)
            return s.strip()
        qc_parts       = [_clean_qc(p) for p in sections[1].split(';')]
        qc_modality    = qc_parts[0] if len(qc_parts) > 0 else sections[1]
        qc_orientation = qc_parts[1] if len(qc_parts) > 1 else '—'
        qc_limitation  = qc_parts[2] if len(qc_parts) > 2 else '—'
        qc_html = f'''
        <tr style="background:#f7f8fc">
          <td colspan="2" style="padding:6px 14px 2px;font-size:11px;font-weight:700;
                                 letter-spacing:.1em;text-transform:uppercase;color:#4e5d7a">Image QC</td>
        </tr>
        <tr style="background:#f7f8fc">
          <td style="padding:2px 14px 2px 28px;font-size:12px;color:#4e5d7a;width:180px">Modality &amp; Region</td>
          <td style="padding:2px 14px;font-size:12px;color:#1a1a2e">{qc_modality}</td>
        </tr>
        <tr style="background:#f7f8fc">
          <td style="padding:2px 14px 2px 28px;font-size:12px;color:#4e5d7a">Orientation</td>
          <td style="padding:2px 14px;font-size:12px;color:#1a1a2e">{qc_orientation}</td>
        </tr>
        <tr style="background:#f7f8fc">
          <td style="padding:2px 14px 10px 28px;font-size:12px;color:#4e5d7a">Film Limitation</td>
          <td style="padding:2px 14px 10px;font-size:12px;color:#1a1a2e">{qc_limitation}</td>
        </tr>
        <tr><td colspan="2" style="padding:0;border-bottom:1px solid #d4d9e3"></td></tr>'''
        report_sections = sections[2:]
    else:
        qc_html         = ''
        report_sections = sections[1:]

    labels_ = ['Primary Finding', 'Secondary Findings', 'Clinical Significance', 'Urgency', 'Recommendation']
    _label_pattern = _re.compile(
        r'^(?:PRIMARY\s+FINDING|SECONDARY\s+FINDINGS?|CLINICAL\s+SIGNIFICANCE|URGENCY|RECOMMENDATION)\s*:\s*',
        _re.IGNORECASE)
    def _strip_label(s):
        return _label_pattern.sub('', s).strip()
    section_html = qc_html + ''.join(
        f'<tr><td style="padding:8px 14px;font-weight:700;color:{fg};white-space:nowrap;'
        f'vertical-align:top;width:180px">{labels_[i] if i < len(labels_) else ""}</td>'
        f'<td style="padding:8px 14px;color:#1a1a2e">{_strip_label(sec)}</td></tr>'
        for i, sec in enumerate(report_sections)
        if not sec.upper().startswith('CHEST X-RAY REPORT'))

    top6 = sorted(full_findings.items(), key=lambda x: -x[1])[:6]
    bars = ''.join(
        f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:4px">'
        f'<span style="width:170px;font-size:12px;color:#4e5d7a">{p}</span>'
        f'<div style="flex:1;background:#e8eef5;border-radius:3px;height:14px">'
        f'<div style="width:{v*100:.1f}%;background:{fg};height:14px;border-radius:3px"></div></div>'
        f'<span style="width:42px;font-size:12px;font-weight:700;color:{fg}">{v*100:.1f}%</span>'
        f'</div>'
        for p, v in top6)

    pneu_score = full_findings.get('Pneumonia',0)
    consol_score = full_findings.get('Consolidation',0)
    pneu_pos   = pneu_score >= THRESHOLD or consol_score >= CONSOLIDATION_PNEUMONIA_THRESHOLD
    pneu_label = 'Pneumonia sign' if pneu_pos else 'Non-pneumonia sign'
    pneu_fg    = '#8b1a1a' if pneu_pos else '#1a5c3a'
    pneu_bg    = '#fce8e8' if pneu_pos else '#e6f4eb'

    gradcam_b64 = fig_to_base64(gradcam_fig)
    edge_html   = ''
    if edge_warnings:
        channels = ', '.join(f'<strong>{c}</strong>' for c in edge_warnings)
        edge_html = (f'<div style="margin-top:10px;background:#fff8e6;border-left:4px solid #cc8800;'
                     f'padding:10px 14px;border-radius:0 4px 4px 0;font-size:12px;color:#7a5200">'
                     f'⚠ Activation near image edge detected in {channels} channel(s). '
                     f'Edge activations may reflect image artefacts rather than true pathology and are unlikely to be clinically meaningful.'
                     f'</div>')
    gradcam_html = (f'<div style="margin-top:16px;border-top:1px solid #d4d9e3;padding-top:14px">'
                    f'<div style="font-size:12px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;'
                    f'color:#4e5d7a;margin-bottom:8px">Combined Pneumonia GradCAM</div>'
                    f'<img src="data:image/png;base64,{gradcam_b64}" style="width:100%;border-radius:6px"/>'
                    f'{edge_html}'
                    f'</div>')

    return f'''
    <div style="border:2px solid {border};border-radius:8px;overflow:hidden;
                font-family:\'Segoe UI\',Calibri,Arial,sans-serif;margin:4px 0">
      <div style="background:#002147;padding:14px 20px;display:flex;
                  align-items:center;justify-content:space-between">
        <div>
          <div style="font-size:11px;letter-spacing:.14em;text-transform:uppercase;
                      color:#d4ae4a;margin-bottom:4px">DeepSIGH · DenseNet-121 ({WEIGHTS})</div>
          <div style="font-size:18px;font-weight:700;color:#fff">Radiology Report</div>
        </div>
        <div style="text-align:right">
          <div style="font-size:20px;font-weight:700;color:{pneu_fg};background:{pneu_bg};
                      padding:6px 16px;border-radius:4px">{pneu_label}</div>
          <div style="font-size:12px;color:rgba(255,255,255,.55);margin-top:4px">
            Pneumonia {pneu_score*100:.1f}% · Consolidation {consol_score*100:.1f}%</div>
        </div>
      </div>
      <div style="padding:14px 18px;background:#fff">
        {alert_html}
        <table style="width:100%;border-collapse:collapse;margin-bottom:14px">{section_html}</table>
        <div style="border-top:1px solid #d4d9e3;padding-top:12px">
          <div style="font-size:12px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;
                      color:#4e5d7a;margin-bottom:8px">Top Pathology Scores</div>
          {bars}
        </div>
        {gradcam_html}
      </div>
      <div style="background:#f2ede4;padding:8px 18px;font-size:11px;color:#4e5d7a;
                  border-top:1px solid #d4d9e3">
        ⚕ For radiologist review only · Not for autonomous clinical decision-making ·
        DeepSIGH · TorchXRayVision DenseNet-121 · GPT-4o-mini · Oxford Clinical AI Hackathon 2026
      </div>
    </div>'''

# ── Preprocessing ─────────────────────────────────────────────────────────────
_transform = T.Compose([
    xrv.datasets.XRayCenterCrop(),
    xrv.datasets.XRayResizer(224),
])

def preprocess(pil_img):
    img = np.array(pil_img.convert('L'))
    img = xrv.datasets.normalize(img, 255)
    img = img[None, ...]
    img = _transform(img)
    return torch.from_numpy(img).unsqueeze(0)

@st.cache_data
def run_inference(_img_tensor, img_hash, weights):
    with torch.no_grad():
        return torch.sigmoid(model(_img_tensor))[0].numpy()

# ── GradCAM ───────────────────────────────────────────────────────────────────
def gradcam(img_tensor, pathology):
    target_idx  = PATHOLOGIES.index(pathology)
    gradients, activations = [], []

    def _save_grad(grad): gradients.append(grad)
    def _save_act(module, inp, out):
        activations.append(out)
        out.register_hook(_save_grad)

    handle = model.features.denseblock4.register_forward_hook(_save_act)
    out    = torch.sigmoid(model(img_tensor))
    handle.remove()
    model.zero_grad()
    out[0, target_idx].backward(retain_graph=True)

    pooled = gradients[0].mean(dim=[0, 2, 3])
    act    = activations[0][0].clone()
    for i in range(act.shape[0]):
        act[i] *= pooled[i]
    heatmap = act.mean(0).detach().numpy()
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() > 0:
        heatmap /= heatmap.max()
    return heatmap

def assess_chest_dimensions(pil_img):
    """
    Measures chest width and height from a greyscale CXR and returns a
    structured flag dict. Returns None if chest walls cannot be detected.
    Flag levels: CLEAR | POSSIBLE_PAEDIATRIC | LIKELY_PAEDIATRIC | ATYPICAL_POSITIONING
    """
    img = np.array(pil_img.convert('L'))
    h, w = img.shape
    sm = sk_gaussian(img.astype(np.float32) / 255.0, sigma=3.0)

    # ── Width ──────────────────────────────────────────────────────────────
    band     = sm[int(h * 0.20):int(h * 0.80), :]
    col_prof = uniform_filter1d(band.mean(axis=0), size=10)
    col_grad = np.gradient(col_prof)

    left_edge  = int(np.argmax(col_grad[:w // 2]))
    right_edge = w // 2 + int(np.argmin(col_grad[w // 2:]))

    if right_edge - left_edge < int(w * 0.12):
        return None

    widest_span, widest_left, widest_right = 0, left_edge, right_edge
    margin = int(w * 0.18)

    for r in range(int(h * 0.20), int(h * 0.80)):
        rg  = np.gradient(sm[r, :])
        le  = int(np.argmax(rg[:min(left_edge + margin, w // 2)]))
        rs  = max(right_edge - margin, w // 2)
        re  = rs + int(np.argmin(rg[rs:]))
        span = re - le
        if span > widest_span and le < re:
            widest_span, widest_left, widest_right = span, le, re

    if widest_span < int(w * 0.10):
        return None

    # ── Height ─────────────────────────────────────────────────────────────
    inner_margin = widest_span // 4
    inner_l = max(0, widest_left  + inner_margin)
    inner_r = min(w, widest_right - inner_margin)

    row_prof = uniform_filter1d(sm[:, inner_l:inner_r].mean(axis=1), size=14)
    row_grad = np.gradient(row_prof)

    apex_row      = int(np.argmax(row_grad[:int(h * 0.45)]))
    lower_start   = int(h * 0.45)
    lower_end     = int(h * 0.88)   # cap at 88% height — avoids sub-diaphragm artefacts
    diaphragm_row = lower_start + int(np.argmin(row_grad[lower_start:lower_end]))

    chest_height_px = diaphragm_row - apex_row
    if chest_height_px < int(h * 0.08):
        return None

    # ── Derived metrics ─────────────────────────────────────────────────────
    hw_ratio            = round(chest_height_px / widest_span, 3)
    chest_to_image_frac = round(widest_span / w, 3)
    long_axis           = max(w, h)

    # ── Flagging ─────────────────────────────────────────────────────────────
    IMAGE_SMALL_PX  = 700
    IMAGE_BORDER_PX = 1000
    signals, score  = [], 0

    if long_axis < IMAGE_SMALL_PX:
        signals.append(f"small image ({long_axis}px long axis; adult PA CXR typically >{IMAGE_BORDER_PX}px)")
        score += 3
    elif long_axis < IMAGE_BORDER_PX:
        signals.append(f"moderately small image ({long_axis}px long axis)")
        score += 1

    if chest_to_image_frac < 0.55:
        signals.append(f"chest spans only {chest_to_image_frac:.0%} of image width (adult PA typically ≥65%)")
        score += 2
    elif chest_to_image_frac < 0.62:
        signals.append(f"chest-to-image width borderline ({chest_to_image_frac:.0%})")
        score += 1

    if hw_ratio > 0.95:
        signals.append(f"H:W ratio {hw_ratio} — nearly square chest (paediatric proportions or infant thymus)")
        score += 1
    elif hw_ratio < 0.70:
        signals.append(f"H:W ratio {hw_ratio} — very flat chest (AP/supine positioning or barrel chest)")
        score += 1

    very_flat = hw_ratio < 0.70
    if score <= 1:
        flag = 'CLEAR'
    elif very_flat and score <= 3:
        flag = 'ATYPICAL_POSITIONING'
    elif score <= 3:
        flag = 'POSSIBLE_PAEDIATRIC'
    else:
        flag = 'LIKELY_PAEDIATRIC'

    measurements = (f"chest width {widest_span}px, chest height {chest_height_px}px, "
                    f"H:W ratio {hw_ratio}, chest spans {chest_to_image_frac:.0%} of image width")

    if flag == 'CLEAR':
        summary = f"Chest dimensions within normal adult range. {measurements}."
    elif flag == 'ATYPICAL_POSITIONING':
        summary = (f"ATYPICAL POSITIONING — {'; '.join(signals)}. "
                   f"Model trained on PA erect films only. {measurements}.")
    elif flag == 'POSSIBLE_PAEDIATRIC':
        summary = (f"POSSIBLE PAEDIATRIC IMAGE — {'; '.join(signals)}. "
                   f"Model not validated for patients under 18. {measurements}.")
    else:
        summary = (f"LIKELY PAEDIATRIC IMAGE — {'; '.join(signals)}. "
                   f"Inference should be withheld. {measurements}.")

    return {'chest_width_px': widest_span, 'chest_height_px': chest_height_px,
            'hw_ratio': hw_ratio, 'chest_to_image_frac': chest_to_image_frac,
            'image_long_axis_px': long_axis, 'flag': flag,
            'signals': signals, 'summary': summary}

def resize_heatmap(h, size):
    return np.array(
        Image.fromarray((h * 255).astype(np.uint8)).resize(size, Image.BILINEAR)
    ) / 255.0

def get_active_edges(heatmap, border_frac=0.15, per_edge_threshold=0.28):
    """
    Returns dict mapping edge name → (cx, cy) in axes [0,1] coords,
    for each edge whose activation mass is ≥ per_edge_threshold of total.
    Centroid is the weighted centre of activation within that edge strip.
    """
    h, w = heatmap.shape
    bh, bw = max(1, int(h * border_frac)), max(1, int(w * border_frac))
    total = heatmap.sum()
    if total == 0:
        return {}

    # (slice into full heatmap, row-offset, col-offset)
    strips = {
        'top':    (heatmap[:bh,    :],    0,      0),
        'bottom': (heatmap[-bh:,   :],    h - bh, 0),
        'left':   (heatmap[bh:-bh, :bw],  bh,     0),
        'right':  (heatmap[bh:-bh, -bw:], bh,     w - bw),
    }

    active = {}
    for edge, (region, r_off, c_off) in strips.items():
        if region.sum() / total < per_edge_threshold:
            continue
        ys, xs = np.indices(region.shape)
        weights = region.ravel()
        if weights.sum() == 0:
            continue
        cy = float(np.average((ys + r_off).ravel(), weights=weights)) / h
        cx = float(np.average((xs + c_off).ravel(), weights=weights)) / w
        active[edge] = (cx, cy)

    return active

def is_edge_heavy(heatmap):
    return len(get_active_edges(heatmap)) > 0

def _add_edge_warnings(ax, active_edges):
    """Draw a red ⚠ at the weighted centroid of each flagged edge activation."""
    for cx, cy in active_edges.values():
        ax.text(cx, cy, '⚠', color='#ff3a3a', fontsize=18, fontweight='bold',
                ha='center', va='center', transform=ax.transAxes,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#1a0000',
                          edgecolor='#ff3a3a', alpha=0.85))

def _styled_fig(ncols, width=15, height=5):
    fig, axes = plt.subplots(1, ncols, figsize=(width, height))
    fig.patch.set_facecolor('#0f1117')
    for ax in (axes if ncols > 1 else [axes]):
        ax.set_facecolor('#0f1117')
        ax.axis('off')
    return fig, axes

def _add_contours(ax, hmap, colored=False):
    """White contour lines on heatmap; colour-coded inferno lines on X-ray overlay."""
    if colored:
        colours = [plt.cm.inferno(lvl) for lvl in CONTOUR_LEVELS]
        ax.contour(hmap, levels=CONTOUR_LEVELS, colors=colours, linewidths=1.2, alpha=0.95)
    else:
        ax.contour(hmap, levels=CONTOUR_LEVELS, colors='white', linewidths=0.6, alpha=0.75)

def render_gradcam(pil_img, pathologies, scores_dict):
    """Multi-pathology comparison: one row per pathology, 2 cols (heatmap | contour overlay)."""
    img_tensor = preprocess(pil_img)
    orig       = np.array(pil_img.convert('L'))
    n          = len(pathologies)

    fig, axes = plt.subplots(n, 2, figsize=(12, 5 * n))
    fig.patch.set_facecolor('#0f1117')
    # Normalise axes to always be 2-D array
    if n == 1:
        axes = np.array([axes])
    for row in axes:
        for ax in row:
            ax.set_facecolor('#0f1117')
            ax.axis('off')

    edge_warnings = []
    for i, pathology in enumerate(pathologies):
        hmap        = gradcam(img_tensor, pathology)
        hmap_r      = resize_heatmap(hmap, pil_img.size)
        score       = scores_dict[pathology]
        active_edges = get_active_edges(hmap)

        if active_edges:
            edge_warnings.append(pathology)

        axes[i, 0].imshow(hmap_r, cmap='inferno')
        _add_contours(axes[i, 0], hmap_r)
        axes[i, 0].set_title(f'GradCAM — {pathology}', color='#c8cfe0', fontsize=11, fontweight='500', pad=10)
        axes[i, 0].set_ylabel(f'score {score:.3f}', color='#6b7a99', fontsize=9, labelpad=8)

        axes[i, 1].imshow(orig, cmap='gray')
        _add_contours(axes[i, 1], hmap_r, colored=True)
        _add_edge_warnings(axes[i, 1], active_edges)
        axes[i, 1].set_title('Contour overlay', color='#c8cfe0', fontsize=11, fontweight='500', pad=10)

    fig.suptitle(WEIGHTS, color='#6b7a99', fontsize=10, y=1.01 if n > 1 else 0.02)
    plt.tight_layout()
    return fig, edge_warnings

def render_combined_pneumonia(pil_img, p_score, c_score):
    """Combined pneumonia: Pneumonia channel, Consolidation channel, weighted combined."""
    img_tensor = preprocess(pil_img)
    orig       = np.array(pil_img.convert('L'))

    h_pneu   = gradcam(img_tensor, 'Pneumonia')
    h_consol = gradcam(img_tensor, 'Consolidation')

    total    = p_score + c_score or 1.0
    combined = (p_score / total) * h_pneu + (c_score / total) * h_consol
    if combined.max() > 0:
        combined /= combined.max()

    edges_pneu   = get_active_edges(h_pneu)
    edges_consol = get_active_edges(h_consol)
    edges_comb   = get_active_edges(combined)
    edge_warnings = ([('Pneumonia',    edges_pneu)]   if edges_pneu   else []) + \
                    ([('Consolidation', edges_consol)] if edges_consol else []) + \
                    ([('Combined',     edges_comb)]    if edges_comb   else [])
    edge_warning_names = [ch for ch, _ in edge_warnings]

    h_pneu_r   = resize_heatmap(h_pneu,   pil_img.size)
    h_consol_r = resize_heatmap(h_consol, pil_img.size)
    combined_r = resize_heatmap(combined, pil_img.size)

    fig, axes = _styled_fig(3, width=17, height=5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02, wspace=0.04)

    # All three panels: X-ray + contour lines only
    axes[0].imshow(orig, cmap='gray')
    _add_contours(axes[0], h_pneu_r, colored=True)
    _add_edge_warnings(axes[0], edges_pneu)
    axes[0].set_title(f'Pneumonia channel\nscore {p_score:.3f}',
                      color='#c8cfe0', fontsize=10, fontweight='500', pad=10)

    axes[1].imshow(orig, cmap='gray')
    _add_contours(axes[1], h_consol_r, colored=True)
    _add_edge_warnings(axes[1], edges_consol)
    axes[1].set_title(f'Consolidation channel\nscore {c_score:.3f}',
                      color='#c8cfe0', fontsize=10, fontweight='500', pad=10)

    axes[2].imshow(orig, cmap='gray')
    _add_contours(axes[2], combined_r, colored=True)
    _add_edge_warnings(axes[2], edges_comb)
    axes[2].set_title(
        f'Combined  ({p_score/total*100:.0f}% Pneumonia  +  {c_score/total*100:.0f}% Consolidation)',
        color='#c8cfe0', fontsize=10, fontweight='500', pad=10)

    return fig, edge_warning_names

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="title-block">
  <div class="title-icon">🫁</div>
  <div class="title-text">
    <h1>DeepSIGH</h1>
    <p>TorchXRayVision DenseNet-121 &nbsp;·&nbsp; {WEIGHTS}</p>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Load image ────────────────────────────────────────────────────────────────
# Inject JS: make fullscreen buttons permanently visible and clickable
components.html("""
<script>
function fixFullscreenButtons() {
  const buttons = window.parent.document.querySelectorAll('[data-testid="StyledFullScreenButton"]');
  buttons.forEach(btn => {
    btn.style.setProperty('opacity', '1', 'important');
    btn.style.setProperty('visibility', 'visible', 'important');
    btn.style.setProperty('pointer-events', 'auto', 'important');
    btn.style.setProperty('width', '2.4rem', 'important');
    btn.style.setProperty('height', '2.4rem', 'important');
    btn.style.setProperty('display', 'flex', 'important');
    let parent = btn.parentElement;
    for (let i = 0; i < 5; i++) {
      if (!parent) break;
      parent.style.setProperty('opacity', '1', 'important');
      parent.style.setProperty('visibility', 'visible', 'important');
      parent = parent.parentElement;
    }
  });
}

function styleSelectedButtons() {
  const buttons = window.parent.document.querySelectorAll('[data-testid="stButton"] button');
  buttons.forEach(btn => {
    const isSelected = btn.innerText.trim().startsWith('✔');
    if (isSelected) {
      btn.style.setProperty('background', '#0e1e3a', 'important');
      btn.style.setProperty('border-color', '#3d6abf', 'important');
      btn.style.setProperty('border-width', '1.5px', 'important');
      btn.style.setProperty('color', '#a8c4ff', 'important');
      btn.style.setProperty('box-shadow', '0 0 10px rgba(61,106,191,0.4)', 'important');
    } else {
      btn.style.removeProperty('background');
      btn.style.removeProperty('border-color');
      btn.style.removeProperty('border-width');
      btn.style.removeProperty('color');
      btn.style.removeProperty('box-shadow');
    }
  });
}

function runAll() { fixFullscreenButtons(); styleSelectedButtons(); }
runAll();
const observer = new MutationObserver(runAll);
observer.observe(window.parent.document.body, { childList: true, subtree: true });
</script>
""", height=0)

uploaded = st.file_uploader('Upload a chest X-ray (JPG or PNG)', type=['jpg', 'jpeg', 'png'],
                             label_visibility='collapsed')

if uploaded:
    pil_img  = Image.open(uploaded)
    src_label = None
elif os.path.exists(EXAMPLE_IMAGE):
    pil_img   = Image.open(EXAMPLE_IMAGE)
    src_label = '**Example image** from test set (PNEUMONIA) — upload your own to replace it.'
else:
    pil_img = None

if pil_img is None:
    st.markdown('<div class="label"><p style="color:#6b7a99;text-align:center;padding:20px 0">Upload a chest X-ray above to begin.</p></div>', unsafe_allow_html=True)
    st.stop()

if src_label:
    st.caption(src_label)

# ── Inference ─────────────────────────────────────────────────────────────────
img_tensor = preprocess(pil_img)
img_hash   = hashlib.md5(pil_img.tobytes()).hexdigest()
probs      = run_inference(img_tensor, img_hash, WEIGHTS)
scores     = {p: float(v) for p, v in zip(PATHOLOGIES, probs) if p}
sorted_p   = sorted(scores, key=scores.get, reverse=True)
top_pred   = sorted_p[0]
top_score  = scores[top_pred]
pneumonia_score = scores.get('Pneumonia', 0.0)
consolidation_score = scores.get('Consolidation', 0.0)
pneumonia_positive = pneumonia_score >= THRESHOLD or consolidation_score >= CONSOLIDATION_PNEUMONIA_THRESHOLD
pneumonia_sign  = 'Pneumonia sign' if pneumonia_positive else 'Non-pneumonia sign'
consolidation_flag = consolidation_score >= CONSOLIDATION_PNEUMONIA_THRESHOLD

# ── Paediatric / positioning warning ─────────────────────────────────────────
_image_type = assess_plain_chest_xray_appearance(pil_img)
_dim = assess_chest_dimensions(pil_img)
input_suitability_alerts = assess_input_suitability(scores, _dim, _image_type)

if _image_type is not None and _image_type['flag'] == 'POSSIBLE_NON_CHEST':
    _signals_html = ''.join(f'<li>{s}</li>' for s in _image_type['signals'])
    st.markdown(f"""
    <div style="background:rgba(180,40,40,0.18);border:1.5px solid #cc3333;border-radius:10px;
                padding:16px 20px;margin-bottom:20px;">
      <div style="font-size:1.05rem;font-weight:700;color:#ff8080;margin-bottom:8px;">⚠ Possible Non-Chest / Unsupported Image</div>
      <div style="font-size:0.84rem;color:#e09090;line-height:1.65">
        This image does not look like a plain adult chest X-ray. The DenseNet model is not validated
        for angiographic/MR-style vascular images, non-chest studies, or other unsupported modalities;
        inference should be withheld or treated as invalid.<br><br>
        <strong style="color:#c8a080">Signals detected:</strong>
        <ul style="margin:6px 0 0 16px;color:#c09080">{_signals_html}</ul>
      </div>
    </div>
    """, unsafe_allow_html=True)

elif _dim is not None and _dim['flag'] in ('POSSIBLE_PAEDIATRIC', 'LIKELY_PAEDIATRIC', 'ATYPICAL_POSITIONING'):
    _flag = _dim['flag']
    _signals_html = ''.join(f'<li>{s}</li>' for s in _dim['signals'])

    if _flag == 'LIKELY_PAEDIATRIC':
        _colour, _border, _title = 'rgba(180,40,40,0.18)', '#cc3333', '🚨 Likely Paediatric X-Ray'
        _body = (f"Multiple signals indicate this image is likely from a paediatric patient. "
                 f"This model (<strong>{WEIGHTS}</strong>) was trained exclusively on adult chest X-ray datasets — "
                 f"inference results should be withheld.")
    elif _flag == 'POSSIBLE_PAEDIATRIC':
        _colour, _border, _title = 'rgba(180,100,20,0.18)', '#cc7722', '⚠ Possible Paediatric X-Ray'
        _body = (f"One or more signals suggest this may be a paediatric image. "
                 f"This model (<strong>{WEIGHTS}</strong>) is not validated for patients under 18 — "
                 f"results should be interpreted with caution.")
    else:  # ATYPICAL_POSITIONING
        _colour, _border, _title = 'rgba(60,80,180,0.18)', '#4466cc', '⚠ Atypical Positioning Detected'
        _body = (f"The chest proportions suggest AP/supine positioning or barrel chest morphology. "
                 f"This model (<strong>{WEIGHTS}</strong>) was trained on PA erect films — "
                 f"results may be unreliable.")

    st.markdown(f"""
    <div style="background:{_colour};border:1.5px solid {_border};border-radius:10px;
                padding:16px 20px;margin-bottom:20px;">
      <div style="font-size:1.05rem;font-weight:700;color:#ff8080;margin-bottom:8px;">{_title}</div>
      <div style="font-size:0.84rem;color:#e09090;line-height:1.65">{_body}<br><br>
        <strong style="color:#c8a080">Signals detected:</strong>
        <ul style="margin:6px 0 0 16px;color:#c09080">{_signals_html}</ul>
      </div>
    </div>
    """, unsafe_allow_html=True)

elif input_suitability_alerts:
    _alerts_html = ''.join(f'<li>{a}</li>' for a in input_suitability_alerts)
    st.markdown(f"""
    <div style="background:rgba(180,100,20,0.18);border:1.5px solid #cc7722;border-radius:10px;
                padding:16px 20px;margin-bottom:20px;">
      <div style="font-size:1.05rem;font-weight:700;color:#ffb36b;margin-bottom:8px;">⚠ Input Suitability Warning</div>
      <div style="font-size:0.84rem;color:#e0b080;line-height:1.65">
        <ul style="margin:6px 0 0 16px;color:#d8ad7a">{_alerts_html}</ul>
      </div>
    </div>
    """, unsafe_allow_html=True)

pneumonia_fg = '#ff8a8a' if pneumonia_positive else '#75d69c'
pneumonia_bg = 'rgba(180,40,40,0.18)' if pneumonia_positive else 'rgba(40,140,80,0.18)'
pneumonia_border = '#cc3333' if pneumonia_positive else '#2f9b5f'
consolidation_note = (
    f'<div style="font-size:0.8rem;color:#ffb36b;margin-top:8px;font-weight:650">'
    f'⚠ Consolidation pneumonia flag: {consolidation_score:.3f} ≥ {CONSOLIDATION_PNEUMONIA_THRESHOLD:.2f}.</div>'
    if consolidation_flag else ''
)
st.markdown(f"""
<div class="pneumonia-status" style="background:{pneumonia_bg};border:1.5px solid {pneumonia_border};">
  <div class="pneumonia-status__sign" style="color:{pneumonia_fg};">{pneumonia_sign}</div>
  <div class="pneumonia-status__meta">
    Pneumonia <strong>{pneumonia_score:.3f}</strong> · threshold <strong>{THRESHOLD:.2f}</strong>
    <span style="color:#6b7a99"> · Consolidation {consolidation_score:.3f} · consolidation threshold {CONSOLIDATION_PNEUMONIA_THRESHOLD:.2f}</span>
    {consolidation_note}
  </div>
</div>
""", unsafe_allow_html=True)

# ── Layout: slim left panel + wide main area ──────────────────────────────────
left, main = st.columns([1, 3], gap='large')

with left:
    st.markdown('<div class="label">X-Ray</div>', unsafe_allow_html=True)
    st.image(pil_img.convert('L'), use_container_width=True, clamp=True)

    st.markdown('<div style="margin-top:12px"><div class="label">Pathology scores</div></div>', unsafe_allow_html=True)
    fig_bar, ax = plt.subplots(figsize=(3.5, 5.5))
    fig_bar.patch.set_facecolor('#080c14')
    ax.set_facecolor('#080c14')
    vals    = [scores[p] for p in sorted_p]
    colours = ['#3a7bd5' for _ in vals]
    ax.barh(sorted_p[::-1], vals[::-1], color=colours[::-1], height=0.65)
    ax.set_xlim(0, 1)
    ax.set_xlabel('Probability', color='#6b7a99', fontsize=8)
    ax.tick_params(colors='#6b7a99', labelsize=7.5)
    for spine in ax.spines.values():
        spine.set_edgecolor('#2a3050')
    plt.tight_layout()
    st.pyplot(fig_bar, use_container_width=True)
    plt.close(fig_bar)

with main:
    tab_report, tab_explorer, tab_combined = st.tabs(['📋 Report Card', '🔬 18-Pathology Explorer', '🫁 Combined Pneumonia'])

    # ── Tab 1: Explorer ───────────────────────────────────────────────────────
    # ── Tab 0: Report Card ────────────────────────────────────────────────────
    with tab_report:
        api_key = os.environ.get('OPENAI_API_KEY', '')
        if not api_key:
            api_key = st.text_input('Enter OpenAI API key to generate report',
                                    type='password', key='openai_key')
        if not api_key:
            st.info('Add your OpenAI API key above to generate the radiology report card.')
        else:
            with st.spinner('Generating radiology report…'):
                try:
                    pred_class, confidence, full_findings, report = classify_and_report(
                        img_hash, WEIGHTS, probs, api_key)
                    pred_class, alerts = apply_guardrails(pred_class, confidence, full_findings)
                    alerts = input_suitability_alerts + alerts

                    # Generate combined pneumonia GradCAM for embedding
                    p_score_r = scores.get('Pneumonia', 0.0)
                    c_score_r = scores.get('Consolidation', 0.0)
                    gradcam_fig, edge_warn_report = render_combined_pneumonia(pil_img, p_score_r, c_score_r)

                    html = render_report_card_html(pred_class, confidence, full_findings,
                                                   report, alerts, gradcam_fig, edge_warn_report)
                    plt.close(gradcam_fig)
                    st.markdown(html, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f'Report generation failed: {e}')

    with tab_explorer:
        st.markdown('<div class="label" style="margin-bottom:10px">Select up to 3 pathologies — click to toggle</div>', unsafe_allow_html=True)

        # Initialise selection with top pathology
        if 'selected_multi' not in st.session_state:
            st.session_state['selected_multi'] = [sorted_p[0]]

        selected_multi = st.session_state['selected_multi']

        cols_per_row = 6
        for i in range(0, len(sorted_p), cols_per_row):
            btn_cols = st.columns(cols_per_row)
            for col, p in zip(btn_cols, sorted_p[i:i+cols_per_row]):
                is_selected = p in selected_multi
                prefix = '✔  ' if is_selected else ''
                if col.button(f'{prefix}{p}\n{scores[p]:.3f}', key=f'btn_{p}', use_container_width=True):
                    if is_selected:
                        if len(selected_multi) > 1:
                            st.session_state['selected_multi'] = [x for x in selected_multi if x != p]
                    elif len(selected_multi) < 3:
                        st.session_state['selected_multi'] = selected_multi + [p]
                    st.rerun()

        selected_pathologies = st.session_state['selected_multi']


        with st.spinner('Computing GradCAM…'):
            fig, edge_warn = render_gradcam(pil_img, selected_pathologies, scores)
            if edge_warn:
                st.warning(f'⚠ Activation near image edge detected for: **{", ".join(edge_warn)}**. '
                           f'Edge activations are unlikely to be clinically meaningful and may reflect image artefacts.')
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    # ── Tab 2: Combined Pneumonia ─────────────────────────────────────────────
    with tab_combined:
        p_score = scores.get('Pneumonia', 0.0)
        c_score = scores.get('Consolidation', 0.0)
        combined_score = max(p_score, c_score)
        pneumonia_positive = p_score >= THRESHOLD or c_score >= CONSOLIDATION_PNEUMONIA_THRESHOLD
        pneumonia_sign = 'Pneumonia sign' if pneumonia_positive else 'Non-pneumonia sign'
        verdict_cls = 'badge badge-high' if pneumonia_positive else 'badge badge-low'
        consolidation_cls = 'badge badge-high' if c_score >= CONSOLIDATION_PNEUMONIA_THRESHOLD else 'badge badge-low'

        st.markdown(f"""
        <div style="margin-bottom:16px;display:flex;align-items:center;gap:12px">
          <span style="font-size:0.9rem;color:#c8cfe0">Combined pneumonia score</span>
          <span class="score-badge {verdict_cls}">{combined_score:.3f}</span>
          <span class="score-badge {verdict_cls}">{pneumonia_sign}</span>
          <span class="score-badge {consolidation_cls}">Consolidation pneumonia flag {'on' if c_score >= CONSOLIDATION_PNEUMONIA_THRESHOLD else 'off'}</span>
          <span style="font-size:0.78rem;color:#6b7a99">
            Pneumonia {p_score:.3f} &nbsp;·&nbsp; Consolidation {c_score:.3f}
          </span>
        </div>
        """, unsafe_allow_html=True)

        with st.spinner('Computing combined GradCAM…'):
            fig, edge_warn = render_combined_pneumonia(pil_img, p_score, c_score)
            if edge_warn:
                st.warning(f'⚠ Activation near image edge detected in: **{", ".join(edge_warn)}** channel(s). '
                           f'Edge activations are unlikely to be clinically meaningful and may reflect image artefacts.')
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        total = p_score + c_score or 1.0
        st.markdown(f"""
        <div style="margin-top:10px;padding:12px 16px;background:#0d1220;border:1px solid #1a2238;
                    border-radius:8px;font-size:0.78rem;color:#6b7a99;line-height:1.6">
          <span style="color:#9aa3b8;font-weight:600">How the combined heatmap is computed</span><br>
          The combined activation map is a weighted average of the Pneumonia and Consolidation
          GradCAM heatmaps, where each channel's weight is proportional to its model score.
          Here, Pneumonia ({p_score:.3f}) contributes <span style="color:#c8cfe0;font-weight:600">{p_score/total*100:.0f}%</span>
          and Consolidation ({c_score:.3f}) contributes <span style="color:#c8cfe0;font-weight:600">{c_score/total*100:.0f}%</span>
          — so regions highlighted in the combined view reflect where both channels
          collectively localise the abnormality.
        </div>
        """, unsafe_allow_html=True)
