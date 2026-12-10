# Multimodal Breast Cancer Detection Pipeline with SHAP Explainability

A PyTorch pipeline that classifies breast cancer cases as **benign**, **malignant** or **normal** by fusing three data modalities, and explains its predictions with **SHAP**.

## Overview

Instead of relying on imaging alone, the model combines:

| Modality | Source | Encoder |
|---|---|---|
| Breast ultrasound images | `dataset/dataset1` | **SENB-4** (EfficientNet-B4 based) |
| Patient clinical history | `dataset/dataset2/patient_history_dataset.csv` | **DXM** (Dense-Xception model) |
| Molecular biomarkers | `dataset/dataset3/molecular_biomarker_dataset.csv` | **UMN-TT** (U-Mamba / Tab-Transformer) |

The three feature streams are merged with **modality attention fusion**, denoised with **SG-SL** (shearlet-based noise mitigation), and refined by **CA-RSN** (a rate spiking network) before classification. Patients are linked across modalities by their patient ID (e.g. `MB-0002`).

## Pipeline

1. **Preprocessing:** images resized to 224x224 and normalised with Z-score + Min-Max scaling; tabular data cleaned and encoded.
2. **Feature extraction:** SENB-4 for images, DXM for patient history, UMN-TT for biomarkers.
3. **Fusion:** modality attention weights each source per patient.
4. **Noise mitigation and refinement:** SG-SL followed by CA-RSN.
5. **Classification:** benign / malignant / normal.
6. **Explainability:** SHAP (GradientExplainer) shows which features drove each prediction.
7. **Visualisation:** PCA and t-SNE plots of each modality and of the fused features.

## Repository Structure

```
.
├── main.py                  # Full pipeline: preprocessing, models, training, SHAP, plots
├── dataset/
│   ├── dataset1/            # Ultrasound images and masks
│   │   ├── benign/          #   437 images + 437 masks
│   │   ├── malignant/       #   210 images + 210 masks
│   │   └── normal/          #   133 images + 133 masks
│   ├── dataset2/            # patient_history_dataset.csv
│   └── dataset3/            # molecular_biomarker_dataset.csv
├── graph/                   # Generated PCA / t-SNE / attention / SG-SL figures
├── best_model.pth           # Trained model weights
└── README.md
```

## Dataset

- **Images:** 780 breast ultrasound images (benign 437, malignant 210, normal 133) with segmentation masks.
- **Patient history:** age at diagnosis, surgery type, ER/HER2 status, histologic grade, tumor size and stage, lymph nodes, survival and relapse status, and more.
- **Molecular biomarkers:** cancer type, cellularity, PAM50 subtype, integrative cluster, 3-gene classifier subtype, PR status, and more.

> **Note:** this repository contains medical data. Make sure you have permission to share it, and keep the repository private if you do not.

## Requirements

- Python 3.9+
- PyTorch and torchvision (GPU recommended)
- `numpy`, `pandas`, `opencv-python`, `scikit-learn`, `matplotlib`, `Pillow`, `shap`

```bash
pip install torch torchvision numpy pandas opencv-python scikit-learn matplotlib pillow shap
```

## Usage

1. Clone the repository:
   ```bash
   git clone https://github.com/sruththirunagari/MULTIMODAL-BC-DETECTION-PIPELINE-WITH-SHAP-EXPLAINABILITY.git
   cd MULTIMODAL-BC-DETECTION-PIPELINE-WITH-SHAP-EXPLAINABILITY
   ```
2. Check the dataset path set in `main.py` so it points to the `dataset` folder.
3. Run the pipeline:
   ```bash
   python main.py
   ```

Training uses the Adam optimiser (learning rate 5e-5, batch size 4, 50 epochs) and uses a GPU automatically if one is available. Figures are saved to the `graph/` folder.

## Output Figures

The `graph/` folder includes:
- Raw sample images for benign, malignant and normal classes
- PCA and t-SNE of image, patient-history, biomarker and fused features
- Modality attention variation across patients
- Effect of SG-SL noise mitigation and feature variance reduction
- Final feature space after SG-SL + CA-RSN

## Author

**Shruthi** ([@sruththirunagari](https://github.com/sruththirunagari))
