# DeepSIGH

**Deep Scan Interpretation & Guided Hypothesis** — a chest X-ray clinical decision-support tool built for the Oxford Clinical AI Hackathon 2026 (Challenge 4). **Awarded 1st place.**

## What it does

DeepSIGH takes a chest X-ray image and produces a structured radiological report with GradCAM explainability, safety guardrails, and RAG-augmented clinical recommendations grounded in NICE/CKS guidelines.

## Features

- **18-pathology classification** using TorchXRayVision DenseNet-121 (`densenet121-res224-nih`), focused on pneumonia triage
- **GradCAM heatmaps** — separate Pneumonia and Consolidation channels plus a score-weighted combined overlay
- **Edge activation warnings** — flags heatmap activations near image borders (likely artefactual) with warning markers at the centroid of the problematic region
- **Paediatric detection** — gradient-based chest wall analysis issues a warning when the model may be operating outside its training distribution (adult-only)
- **RAG-grounded report generation** — GPT-4o-mini retrieves relevant NICE/CKS guideline chunks from a local ChromaDB vector store and produces a structured clinical summary
- **Guardrails** — uncertainty floor, normal safety gate, and anti-infective recommendation trigger at pneumonia score ≥ 0.60
- **HTML report card** — embedded GradCAM, QC metadata, and clinical findings in a formatted downloadable report

## Tabs

| Tab | Description |
|-----|-------------|
| Report Card | AI-generated radiology report with embedded GradCAM and safety alerts |
| 18-Pathology Explorer | Full pathology probability breakdown with per-class GradCAM |
| Combined Pneumonia | Score-weighted Pneumonia + Consolidation heatmap overlay |

## Setup

```bash
pip install -r requirements.txt
```

Set your OpenAI API key:

```bash
export OPENAI_API_KEY=your_key_here
```

Run the app:

```bash
streamlit run gradcam_app.py
```

## Requirements

See `requirements.txt`. Key dependencies:

- `streamlit`
- `torchxrayvision`
- `torch` / `torchvision`
- `openai`
- `chromadb`
- `scikit-image`, `scipy`, `Pillow`, `matplotlib`

## Test images

- `test_images/` — 5 pneumonia and 5 normal chest X-rays
- `test_data_for_live_demo/` — 10 images used for live demonstration

## Model

TorchXRayVision `densenet121-res224-nih` — trained on NIH ChestX-ray14. Pneumonia prediction uses the maximum of the Pneumonia and Consolidation sigmoid scores with a threshold of 0.60.

> **Disclaimer:** This tool is for research and educational purposes only. It is not a validated medical device and should not be used for clinical decision-making without appropriate oversight.
