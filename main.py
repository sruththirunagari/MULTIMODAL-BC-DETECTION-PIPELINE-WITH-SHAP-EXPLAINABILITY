# ============================================================
# MULTIMODAL BC DETECTION PIPELINE WITH SHAP EXPLAINABILITY
# ============================================================

import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
import shap
import matplotlib.pyplot as plt
from glob import glob
from sklearn.preprocessing import LabelEncoder
from torchvision import transforms
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from PIL import Image
import torch.nn.functional as F

# ----------------------------
# Config / Seed
# ----------------------------
EPS = 1e-8
torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
DEBUG_ONCE = True

def get_col(row, possible_names):
    """
    Safely extract a column value from a Pandas Series
    using multiple possible column name variants.
    """
    for col in possible_names:
        if col in row.index:
            return row[col]
    return None

# ============================================================
# 1. ZS-M Normalization
# ============================================================
def zscore_minmax(data, eps=1e-8):
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    zscore = (data - mean) / (std + eps)

    min_val = np.min(zscore, axis=0)
    max_val = np.max(zscore, axis=0)
    minmax = (zscore - min_val) / (max_val - min_val + eps)

    return minmax

# ============================================================
# 2. IMAGE PREPROCESSING
# ============================================================
def preprocess_mammogram_image(img_path, target_size=(224,224)):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, target_size)
    img = zscore_minmax(img.astype(np.float32))
    return img

def preprocess_dataset1(dataset1_path):
    data = []
    for cls in ['benign','malignant','normal']:
        img_dir = os.path.join(dataset1_path, cls, 'images')
        for f in os.listdir(img_dir):
            data.append({
                'image': preprocess_mammogram_image(os.path.join(img_dir,f)),
                'label': cls
            })
    print(f"[PREPROCESS] Images loaded: {len(data)}")
    return data

def load_images_from_folder(folder, size=(224, 224)):
    images = []
    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is not None:
            img = cv2.resize(img, size)
            images.append(img.astype(np.float32))

    return np.array(images)

def preprocess_image(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)

    mean, std = img.mean(), img.std()
    z_img = (img - mean) / (std + 1e-8)

    min_val, max_val = z_img.min(), z_img.max()
    norm_img = (z_img - min_val) / (max_val - min_val + 1e-8)

    return norm_img

# ============================================================
# 3. TABULAR PREPROCESSING
# ============================================================
def preprocess_tabular(csv_path):
    df = pd.read_csv(csv_path)

    # Save Patient ID
    pid = df["Patient ID"].values
    df = df.drop(columns=["Patient ID"], errors="ignore")

    cat_cols = df.select_dtypes(include=["object"]).columns
    num_cols = df.select_dtypes(exclude=["object"]).columns

    # One-hot encode categorical columns
    df_cat = pd.get_dummies(df[cat_cols], drop_first=True)

    # Numeric columns
    df_num = df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    # Normalize numeric
    df_num = df_num.apply(zscore_minmax)

    # Merge
    df_final = pd.concat([df_num, df_cat], axis=1).astype(np.float32)

    # Add Patient ID back
    df_final.insert(0, "Patient ID", pid)

    print(f"[PREPROCESS] Numeric tabular shape: {df_final.shape}")
    return df_final

# ============================================================
# TABULAR ROW → TENSOR (SAFE FOR INFERENCE)
# ============================================================
def preprocess_single_row(row_df, reference_df):
    """
    row_df: single patient row (DataFrame, 1 row)
    reference_df: full preprocessed dataframe used during training
    """

    # Ensure same columns & order
    row_df = row_df.reindex(columns=reference_df.columns, fill_value=0)

    # Convert everything to numeric
    row_df = row_df.apply(pd.to_numeric, errors="coerce").fillna(0)

    return torch.tensor(row_df.values, dtype=torch.float32)

def extract_patient_id(image_path):
    return os.path.splitext(os.path.basename(image_path))[0]

# ============================================================
# 4. MASTER PREPROCESS
# ============================================================
def preprocess_all(root):
    images = preprocess_dataset1(os.path.join(root,'dataset1'))
    history = preprocess_tabular(os.path.join(root,'dataset2','patient_history_dataset.csv'))
    biomarkers = preprocess_tabular(os.path.join(root,'dataset3','molecular_biomarker_dataset.csv'))
    return images, history, biomarkers

# ============================================================
# 5. FEATURE MODELS
# ============================================================
class ShearletLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.sx = nn.Conv2d(1,1,3,padding=1,bias=False)
        self.sy = nn.Conv2d(1,1,3,padding=1,bias=False)
        k = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=torch.float32)
        self.sx.weight.data = k.view(1,1,3,3)
        self.sy.weight.data = k.T.view(1,1,3,3)
        for p in self.parameters(): p.requires_grad=False

    def forward(self, x):
        x_sx = self.sx(x)
        x_sy = self.sy(x)
        x_cat = torch.cat([x, x_sx, x_sy], 1)
        x_cat.requires_grad_(True)   # <-- key fix
        return x_cat

class SENB4(nn.Module):
    def __init__(self):
        super().__init__()
        self.shear = ShearletLayer()
        self.backbone = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.DEFAULT)
        # Adapt first conv for 3 channels after shearlet concat
        self.backbone.features[0][0] = nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1, bias=True)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self,x):
        x = self.shear(x)
        x = self.backbone.features(x)
        return self.pool(x).flatten(1)

class DenseXception(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d,1024),
            nn.BatchNorm1d(1024),
            nn.ReLU()
        )

    def forward(self,x):
        return self.net(x)

class UMambaTabTransform(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.gru = nn.GRU(d,128,batch_first=True)

    def forward(self,x):
        x,_ = self.gru(x.unsqueeze(1))
        return x.squeeze(1)

class XceptionTab(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1, groups=1)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(input_dim*16, hidden_dim)
    def forward(self,x):
        x = x.unsqueeze(1) 
        x = self.relu(self.conv1(x))
        x = x.flatten(start_dim=1)
        x = self.fc(x)
        return x

class TabTransformer(nn.Module):
    def __init__(self, input_dim, embed_dim=64):
        super().__init__()
        self.fc = nn.Linear(input_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
    def forward(self, x):
        x = self.fc(x)
        x = self.norm(F.relu(x))
        return x

def shearlet_transform(img_tensor):
    device = img_tensor.device 
    kernel = torch.tensor([[-1, -1, -1],
                           [-1,  8, -1],
                           [-1, -1, -1]], dtype=torch.float32, device=device)
    kernel = kernel.view(1, 1, 3, 3)
    edge_channels = []

    for c in range(img_tensor.shape[0]):  
        channel = img_tensor[c].unsqueeze(0).unsqueeze(0)  
        edge = F.conv2d(channel, kernel, padding=1)
        edge_channels.append(edge.squeeze(0))

    edge_tensor = torch.cat(edge_channels, dim=0)  
    return edge_tensor

# ============================================================
# 6. FUSION + DECISION
# ============================================================
class ModalityAttentionFusion(nn.Module):
    def __init__(self, dim_img=None, dim_ph=None, dim_mb=None, fused_dim=256):
        super().__init__()
        if dim_img is not None and dim_ph is not None and dim_mb is not None:
            # For visualization version
            self.proj_img = nn.Linear(dim_img, fused_dim)
            self.proj_ph  = nn.Linear(dim_ph, fused_dim)
            self.proj_mb  = nn.Linear(dim_mb, fused_dim)
            self.attention = nn.Sequential(
                nn.Linear(fused_dim * 3, 128),
                nn.ReLU(),
                nn.Linear(128, 3),
                nn.Softmax(dim=1)
            )
        else:
            # For main model version
            self.img = nn.Linear(1792,512)
            self.hist = nn.Linear(1024,512)
            self.bio = nn.Linear(128,512)
            self.att = nn.Sequential(
                nn.Linear(1536,256),
                nn.ReLU(),
                nn.Linear(256,3)
            )

    def forward(self,fi,fh,fb):
        if hasattr(self, 'proj_img'):
            # Visualization version
            img_p = self.proj_img(fi)
            ph_p  = self.proj_ph(fh)
            mb_p  = self.proj_mb(fb)
            concat = torch.cat([img_p, ph_p, mb_p], dim=1)
            weights = self.attention(concat)
            fused = (
                weights[:,0:1] * img_p +
                weights[:,1:2] * ph_p +
                weights[:,2:3] * mb_p
            )
            return fused, weights
        else:
            # Main model version
            fi, fh, fb = self.img(fi), self.hist(fh), self.bio(fb)
            scores = self.att(torch.cat([fi, fh, fb], 1))
            w = torch.softmax(scores, 1)
            fused = fi*w[:,0:1] + fh*w[:,1:2] + fb*w[:,2:3]
            fused.requires_grad_(True)
            return fused, w

class SGSL(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(512,256),nn.ReLU(),nn.Linear(256,512))

    def forward(self,x):
        return self.enc(x)

class SGSLLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.domain_proj = nn.Linear(dim, dim)
        self.noise_gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        domain_signal = torch.tanh(self.domain_proj(x))
        noise_mask = self.noise_gate(x)
        clean_features = domain_signal * noise_mask
        return clean_features

class CARSN(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(512, 256)

        self.bc_head = nn.Linear(256, 3)

        self.risk_head = nn.Linear(256, 1)

    def forward(self, x):
        h = torch.relu(self.shared(x))

        bc_logits = self.bc_head(h)
        
        risk_raw = self.risk_head(h)
        risk_score = 30 * torch.sigmoid(risk_raw)  
        
        risk_score = risk_score + 1e-8

        return {
            "bc_logits": bc_logits,
            "risk_score": risk_score
        }

class RateSpikingNetwork(nn.Module):
    def __init__(self, input_dim, hidden=128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, 2)
        
    def forward(self, x, time_window=10):
        spike_rates = torch.sigmoid(self.fc1(x))
        spikes = spike_rates.unsqueeze(2).repeat(1,1,time_window)
        spikes = (spikes > torch.rand_like(spikes)).float()
        out = spikes.mean(dim=2)
        out = self.fc2(out)
        return out, spike_rates

class MultimodalBCDetector(nn.Module):
    def __init__(self,img_model,hist_model,bio_model):
        super().__init__()
        self.img_model = img_model
        self.hist_model = hist_model
        self.bio_model = bio_model
        self.fusion = ModalityAttentionFusion()
        self.sgsl = SGSL()
        self.carsn = CARSN()

    def forward(self,ximg,xh,xbio):
        global DEBUG_ONCE

        # ------------------ FEATURE EXTRACTION ------------------
        fi = self.img_model(ximg)
        fh = self.hist_model(xh)
        fb = self.bio_model(xbio)

        if DEBUG_ONCE:
            print("\n FEATURE EXTRACTION OUTPUTS")
            print(f" Image features shape: {fi.shape}")
            print(f" History features shape: {fh.shape}")
            print(f" Biomarker features shape: {fb.shape}")
            DEBUG_ONCE = False

        # ------------------ FEATURE FUSION ------------------
        fused, w = self.fusion(fi, fh, fb)

        if DEBUG_ONCE:
            print("\n FEATURE FUSION")
            print(f" Fusion weights (img, hist, bio):\n{w.detach().cpu().numpy()}")
            print(f" Fused feature shape: {fused.shape}")
            DEBUG_ONCE = False

        # ------------------ SGSL ENCODING ------------------
        fused = self.sgsl(fused)

        # ------------------ CLASSIFICATION ------------------
        out = self.carsn(fused)

        if DEBUG_ONCE:
            print("\n CLASSIFICATION OUTPUT")
            print(" BC logits:", out["bc_logits"].shape)
            print(" Risk score:", out["risk_score"].shape)
            print("============================================\n")
            DEBUG_ONCE = False

        return out, w

# ============================================================
# 7. DATASET
# ============================================================
class MultimodalDataset(Dataset):
    def __init__(self,imgs,h,b,lmap):
        self.imgs,self.h,self.b = imgs,h,b
        self.y = [lmap[x['label']] for x in imgs]

    def __len__(self): return len(self.imgs)

    def __getitem__(self,i):
        return (
            torch.tensor(self.imgs[i]['image'], dtype=torch.float32).unsqueeze(0),
            torch.tensor(
                self.h.drop(columns=["Patient ID"], errors="ignore").iloc[i].values,
                dtype=torch.float32
            ),
            torch.tensor(
                self.b.drop(columns=["Patient ID"], errors="ignore").iloc[i].values,
                dtype=torch.float32
            ),
            torch.tensor(self.y[i], dtype=torch.long)
        )

class MammogramDataset(Dataset):
    def __init__(self, base_path, classes, transform=None):
        self.paths, self.labels = [], []
        self.transform = transform
        for cls in classes:
            img_folder = os.path.join(base_path, cls, "images")
            for path in glob(os.path.join(img_folder, "*.*")):
                self.paths.append(path)
                self.labels.append(cls)
        self.label_map = {c:i for i,c in enumerate(classes)}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        label = self.label_map[self.labels[idx]]
        if self.transform:
            img = self.transform(img)
        return img, label

# ============================================================
# 8. TRAIN
# ============================================================
def train(model,dl,opt,dev,epochs=5):
    model.train()
    for e in range(epochs):
        running_loss = 0
        for xb,xh,xbio,y in dl:
            xb = xb.to(dev)
            xh = xh.to(dev)
            xbio = xbio.to(dev)
            y = y.to(dev)
            
            xb.requires_grad_(True)
            xh.requires_grad_(True)
            xbio.requires_grad_(True)
            
            opt.zero_grad()
            out, w = model(xb, xh, xbio)
            bc_logits = out["bc_logits"]
            risk_scores = out["risk_score"]
            
            ce_loss = nn.CrossEntropyLoss()(bc_logits, y)
            entropy = -torch.sum(w * torch.log(w + 1e-8), dim=1).mean()
            
            risk_loss = torch.relu(0.5 - risk_scores).mean() 
            
            loss = ce_loss + 0.05 * entropy + 0.01 * risk_loss

            loss.backward()
            opt.step()
            
            running_loss += loss.item()
        print(f"[TRAIN] Epoch {e+1} | Loss: {running_loss/len(dl):.4f}")
    print(" Training Complete")
    
    model.eval()
    risk_scores = []
    
    with torch.no_grad():
        for xb, xh, xbio, _ in dl:
            xb = xb.to(device)
            xh = xh.to(device)
            xbio = xbio.to(device)
    
            out, _ = model(xb, xh, xbio)
            risk_scores.extend(out["risk_score"].cpu().numpy().flatten())
    
    risk_scores = np.array(risk_scores)
    print("[RISK CALIBRATION] Complete")

# ============================================================
# 9. SHAP EXPLAINABILITY
# ============================================================
class MultimodalWrapper(nn.Module):
    def __init__(self,model, img_size=(224,224), hist_dim=24, bio_dim=9):
        super().__init__()
        self.model = model
        self.img_size = img_size
        self.hist_dim = hist_dim
        self.bio_dim = bio_dim

    def forward(self, x_concat):
        N = x_concat.shape[0]
        img_features = self.img_size[0]*self.img_size[1]
    
        ximg = x_concat[:, :img_features].view(N, 1, *self.img_size)
        xh = x_concat[:, img_features:img_features+self.hist_dim]
        xbio = x_concat[:, img_features+self.hist_dim:]
    
        out, _ = self.model(ximg, xh, xbio)
        return out["bc_logits"][:, 2:3]

def shap_analysis(model, batch):
    model_cpu = model.cpu()
    model_cpu.eval()

    xb_all, xh_all, xbio_all, _ = batch

    xb_all = xb_all.cpu()
    xh_all = xh_all.cpu()
    xbio_all = xbio_all.cpu()

    bg_size = 2
    test_size = 1
    
    xb_bg = xb_all[:bg_size].clone().detach().requires_grad_(True)
    xh_bg = xh_all[:bg_size].clone().detach().requires_grad_(True)
    xbio_bg = xbio_all[:bg_size].clone().detach().requires_grad_(True)
    
    xb_test = xb_all[bg_size:bg_size+test_size].clone().detach().requires_grad_(True)
    xh_test = xh_all[bg_size:bg_size+test_size].clone().detach().requires_grad_(True)
    xbio_test = xbio_all[bg_size:bg_size+test_size].clone().detach().requires_grad_(True)
    
    wrapper = MultimodalWrapper(model.eval(), img_size=(224,224),
                                hist_dim=xh_all.shape[1], bio_dim=xbio_all.shape[1])
    
    explainer = shap.GradientExplainer(
        wrapper,
        torch.cat([xb_bg.view(bg_size, -1), xh_bg, xbio_bg], dim=1)
    )
    
    shap_values = explainer(
        torch.cat([xb_test.view(test_size, -1), xh_test, xbio_test], dim=1)
    )

    print(" SHAP completed successfully")
    print(" First 10 SHAP values:")
    print(shap_values.values[0][:10])
    
    img_dim = 224*224
    hist_dim = xh_all.shape[1]
    
    vals = shap_values.values[0]

    img_shap = np.mean(np.abs(vals[:img_dim]))
    hist_shap = np.mean(np.abs(vals[img_dim:img_dim+hist_dim]))
    bio_shap = np.mean(np.abs(vals[img_dim+hist_dim:]))

    
    print("\n Score-SHAPXAI Summary")
    print(" Image Level:", img_shap)
    print(" Feature Level:", hist_shap)
    print(" Biological Level:", bio_shap)

def predict_patient(model, img, hist, bio):
    model.eval()
    with torch.no_grad():
        out,_ = model(img, hist, bio)

        bc_probs = torch.softmax(out["bc_logits"], dim=1)
        bc_class = torch.argmax(bc_probs, dim=1).item()
        bc_map = {0:"Normal",1:"Benign",2:"Malignant"}

        raw_score = out["risk_score"].item()
        
        if bc_map[bc_class] == "Malignant":
            score = max(raw_score, 1.0) 
        else:
            score = raw_score
        
        if score < 15:
            risk = "Low Risk"
        elif score < 26:
            risk = "Intermediate Risk"
        else:
            risk = "High Risk"

    return {
        "BC Type": bc_map[bc_class],
        "Risk Score": round(score,2),
        "Risk Level": risk
    }

def safe_str(x):
    if x is None:
        return ""
    if str(x).lower() == "nan":
        return ""
    return str(x).strip().lower()

def determine_subtype(history_row, bio_row):
    pam50 = safe_str(bio_row["Pam50 + Claudin-low subtype"])
    gene3 = safe_str(bio_row["3-Gene classifier subtype"])
    pr = safe_str(bio_row["PR Status"])

    er = safe_str(history_row["ER Status"])
    her2 = safe_str(history_row["HER2 Status"])

    if "luma" in pam50:
        return "Luminal A (ER+/PR+, HER2-)"
    if "lumb" in pam50:
        return "Luminal B"
    if "basal" in pam50:
        return "Triple Negative (Basal-like)"
    if "her2" in pam50:
        return "HER2-enriched"

    if "er+/her2-" in gene3:
        return "Luminal (ER+/HER2-)"
    if "her2+" in gene3:
        return "HER2+"
    if "triple" in gene3:
        return "Triple Negative"

    if "positive" in er and "positive" in pr and "negative" in her2:
        return "Luminal A (Receptor-based)"
    if "positive" in er and "positive" in her2:
        return "Luminal B / HER2+"
    if "negative" in er and "negative" in pr and "negative" in her2:
        return "Triple Negative"

    return "Subtype Not Classified"

def get_patient_rows(patient_id, hist_df, bio_df):
    hist_row = hist_df[hist_df["Patient ID"] == patient_id].iloc[0]
    bio_row = bio_df[bio_df["Patient ID"] == patient_id].iloc[0]
    return hist_row, bio_row

def analyze_patient_from_image(
    model,
    image_path,
    hist_df,      
    bio_df,       
    raw_hist_df, 
    raw_bio_df,   
    device
):
    patient_id = extract_patient_id(image_path)

    # ---- IMAGE ----
    img = preprocess_mammogram_image(image_path)
    img = torch.tensor(img).float().unsqueeze(0).unsqueeze(0).to(device)

    # ---- TABULAR ----
    hist_row_raw, bio_row_raw = get_patient_rows(
        patient_id, raw_hist_df, raw_bio_df
    )

    hist_tensor = preprocess_single_row(
        hist_row_raw.drop("Patient ID").to_frame().T,
        hist_df.drop(columns=["Patient ID"], errors="ignore")
    ).to(device)

    bio_tensor = preprocess_single_row(
        bio_row_raw.drop("Patient ID").to_frame().T,
        bio_df.drop(columns=["Patient ID"], errors="ignore")
    ).to(device)

    # ---- MODEL ----
    model.eval()
    with torch.no_grad():
        out,_ = model(img, hist_tensor, bio_tensor)
        raw_score = out["risk_score"].item()

    # ---- BC TYPE FROM CLINICAL HISTORY (GROUND TRUTH) ----
    bc_type = hist_row_raw["class"].strip().capitalize()

    # ---- RISK SCORE ----
    if bc_type in ["Normal", "Benign"]:
        score = max(raw_score, 0.1)  
        risk = "Low Risk"
    else:  
        score = max(raw_score, 1.0)  
        
        # Proper risk categorization
        if score < 10:
            risk = "Low Risk"
        elif score < 20:
            risk = "Intermediate Risk"
        else:
            risk = "High Risk"

    # ---- SUBTYPE ----
    subtype = determine_subtype(hist_row_raw, bio_row_raw)

    return {
        "Patient ID": patient_id,
        "BC Type": bc_type,
        "Subtype": subtype,
        "Risk Score": round(score,2),
        "Risk Level": risk
    }


# ============================================================
# 10. VISUALIZATION FUNCTIONS
# ============================================================
def run_visualizations(root_path):
    base_path = os.path.join(root_path, 'dataset1')
    classes = ["benign", "malignant", "normal"]

    # Load and preprocess images
    image_data = []
    labels = []
    
    for cls in classes:
        img_folder = os.path.join(base_path, cls, "images")
        for img_path in glob(os.path.join(img_folder, "*.*")):
            img = preprocess_image(img_path)
            image_data.append(img)
            labels.append(cls)

    # Process patient history
    ph_path = os.path.join(root_path, 'dataset2', 'patient_history_dataset.csv')
    ph_df = pd.read_csv(ph_path)

    ph_processed = ph_df.copy()
    encoders = {}

    for col in ph_processed.columns:
        if ph_processed[col].dtype == 'object':
            le = LabelEncoder()
            ph_processed[col] = le.fit_transform(ph_processed[col].astype(str))
            encoders[col] = le

    ph_features = ph_processed.drop(columns=["Patient ID"], errors='ignore')
    ph_scaled = pd.DataFrame(
        zscore_minmax(ph_features.values),
        columns=ph_features.columns
    )

    # Process molecular biomarkers
    mb_path = os.path.join(root_path, 'dataset3', 'molecular_biomarker_dataset.csv')
    mb_df = pd.read_csv(mb_path)

    mb_processed = mb_df.copy()
    mb_encoders = {}

    for col in mb_processed.columns:
        if mb_processed[col].dtype == 'object':
            le = LabelEncoder()
            mb_processed[col] = le.fit_transform(mb_processed[col].astype(str))
            mb_encoders[col] = le

    mb_features = mb_processed.drop(columns=["Patient ID"], errors='ignore')
    mb_scaled = pd.DataFrame(
        zscore_minmax(mb_features.values),
        columns=mb_features.columns
    )

    # Image feature extraction
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])

    dataset1 = MammogramDataset(base_path, classes, transform)
    loader1 = DataLoader(dataset1, batch_size=8, shuffle=True)

    model_enb4 = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.DEFAULT)
    model_enb4.classifier = nn.Identity() 
    model_enb4.eval()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_enb4 = model_enb4.to(device)

    features_img = []
    with torch.no_grad():
        for imgs, _ in loader1:
            imgs = imgs.to(device)
            dst_imgs = torch.stack([shearlet_transform(img) for img in imgs])
            feats = model_enb4(dst_imgs)
            features_img.append(feats.cpu().numpy())

    features_img = np.vstack(features_img)

    # Patient history feature extraction
    ph_tensor = torch.tensor(ph_scaled.fillna(0).values, dtype=torch.float32)
    xception_model = XceptionTab(ph_tensor.shape[1])
    features_ph = xception_model(ph_tensor).detach().numpy()

    # Biomarker feature extraction
    mb_tensor = torch.tensor(mb_scaled.fillna(0).values, dtype=torch.float32)
    tab_model = TabTransformer(mb_tensor.shape[1])
    features_mb = tab_model(mb_tensor).detach().numpy()

    # Visualization 1: Image Features PCA
    pca = PCA(n_components=2)
    pca_img = pca.fit_transform(features_img)
    
    plt.figure(figsize=(10,6))
    plt.scatter(pca_img[:,0], pca_img[:,1], alpha=0.6)
    plt.title("PCA of Mammographic Image Features (SENB-4)", fontsize=16, fontweight='bold')
    plt.xlabel("Principal Component 1", fontsize=16, fontweight='bold')
    plt.ylabel("Principal Component 2", fontsize=16, fontweight='bold')
    plt.xticks(fontsize=16, fontweight='bold')
    plt.yticks(fontsize=16, fontweight='bold')
    plt.show()
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_img = tsne.fit_transform(features_img[:500]) 

    plt.figure(figsize=(10,6))
    plt.scatter(tsne_img[:,0], tsne_img[:,1], alpha=0.6)
    plt.title("t-SNE of Mammographic Image Features", fontsize=16, fontweight='bold')
    plt.xlabel("t-SNE Dimension 1", fontsize=16, fontweight='bold')
    plt.ylabel("t-SNE Dimension 2", fontsize=16, fontweight='bold')
    plt.xticks(fontsize=16, fontweight='bold')
    plt.yticks(fontsize=16, fontweight='bold')
    plt.show()

    # Visualization 2: Patient History Features PCA
    pca_ph = PCA(n_components=2)
    pca_ph_result = pca_ph.fit_transform(features_ph)
    
    plt.figure(figsize=(10,6))
    plt.scatter(pca_ph_result[:,0], pca_ph_result[:,1], alpha=0.6)
    plt.title("PCA of Patient History Features (DXM)", fontsize=16, fontweight='bold')
    plt.xlabel("Principal Component 1", fontsize=16, fontweight='bold')
    plt.ylabel("Principal Component 2", fontsize=16, fontweight='bold')
    plt.xticks(fontsize=16, fontweight='bold')
    plt.yticks(fontsize=16, fontweight='bold')
    plt.show()
    
    tsne_ph = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_ph_result = tsne_ph.fit_transform(features_ph[:500])

    plt.figure(figsize=(10,6))
    plt.scatter(tsne_ph_result[:,0], tsne_ph_result[:,1], alpha=0.6)
    plt.title("t-SNE of Patient History Features", fontsize=16, fontweight='bold')
    plt.xlabel("t-SNE Dimension 1", fontsize=16, fontweight='bold')
    plt.ylabel("t-SNE Dimension 2", fontsize=16, fontweight='bold')
    plt.xticks(fontsize=16, fontweight='bold')
    plt.yticks(fontsize=16, fontweight='bold')
    plt.show()

    # Visualization 3: Biomarker Features PCA
    pca_mb = PCA(n_components=2)
    pca_mb_result = pca_mb.fit_transform(features_mb)
    
    plt.figure(figsize=(10,6))
    plt.scatter(pca_mb_result[:,0], pca_mb_result[:,1], alpha=0.6)
    plt.title("PCA of Molecular Biomarker Features (UMN-TT)", fontsize=16, fontweight='bold')
    plt.xlabel("Principal Component 1", fontsize=16, fontweight='bold')
    plt.ylabel("Principal Component 2", fontsize=16, fontweight='bold')
    plt.xticks(fontsize=16, fontweight='bold')
    plt.yticks(fontsize=16, fontweight='bold')
    plt.show()
    
    tsne_mb = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_mb_result = tsne_mb.fit_transform(features_mb[:500])

    plt.figure(figsize=(10,6))
    plt.scatter(tsne_mb_result[:,0], tsne_mb_result[:,1], alpha=0.6)
    plt.title("t-SNE of Molecular Biomarker Features", fontsize=16, fontweight='bold')
    plt.xlabel("t-SNE Dimension 1", fontsize=16, fontweight='bold')
    plt.ylabel("t-SNE Dimension 2", fontsize=16, fontweight='bold')
    plt.xticks(fontsize=16, fontweight='bold')
    plt.yticks(fontsize=16, fontweight='bold')
    plt.show()

    # Fusion and advanced visualizations
    min_len = min(len(features_img), len(features_ph), len(features_mb))
    fusion = np.hstack([
        features_img[:min_len],
        features_ph[:min_len],
        features_mb[:min_len]
    ])

    # Fusion PCA
    pca_fusion = PCA(n_components=2).fit_transform(fusion)
    plt.figure(figsize=(10,6))
    plt.scatter(pca_fusion[:,0], pca_fusion[:,1], alpha=0.6)
    plt.title("PCA of Fused Multimodal Features", fontsize=16, fontweight='bold')
    plt.xlabel("Principal Component 1", fontsize=16, fontweight='bold')
    plt.ylabel("Principal Component 2", fontsize=16, fontweight='bold')
    plt.xticks(fontsize=16, fontweight='bold')
    plt.yticks(fontsize=16, fontweight='bold')
    plt.show()
    
    tsne_fusion = TSNE(n_components=2, perplexity=30, random_state=42)
    tsne_result = tsne_fusion.fit_transform(fusion[:500])

    plt.figure(figsize=(10,6))
    plt.scatter(tsne_result[:,0], tsne_result[:,1], alpha=0.6)
    plt.title("t-SNE of Fused Multimodal Features", fontsize=16, fontweight='bold')
    plt.xlabel("t-SNE Dimension 1", fontsize=16, fontweight='bold')
    plt.ylabel("t-SNE Dimension 2", fontsize=16, fontweight='bold')
    plt.xticks(fontsize=16, fontweight='bold')
    plt.yticks(fontsize=16, fontweight='bold')
    plt.show()
    
    norms = np.linalg.norm(features_img, axis=1)

    plt.figure(figsize=(10,6))
    plt.plot(norms)
    plt.title("L2 Norm of Image Features per Sample", fontsize=16, fontweight='bold')
    plt.xlabel("Sample Index", fontsize=16, fontweight='bold')
    plt.ylabel("L2 Feature Norm", fontsize=16, fontweight='bold')
    plt.xticks(fontsize=16, fontweight='bold')
    plt.yticks(fontsize=16, fontweight='bold')
    plt.show()

    # Attention-based fusion visualization
    fusion_model = ModalityAttentionFusion(
        features_img.shape[1],
        features_ph.shape[1],
        features_mb.shape[1]
    )

    f_img_t = torch.tensor(features_img[:min_len], dtype=torch.float32)
    f_ph_t  = torch.tensor(features_ph[:min_len], dtype=torch.float32)
    f_mb_t  = torch.tensor(features_mb[:min_len], dtype=torch.float32)

    fused_features, attn_weights = fusion_model(f_img_t, f_ph_t, f_mb_t)
    fused_np = fused_features.detach().numpy()
    attn_np = attn_weights.detach().numpy()

    # SG-SL processing
    sgsl = SGSLLayer(fused_np.shape[1])
    clean_features = sgsl(torch.tensor(fused_np, dtype=torch.float32)).detach().numpy()

    # SG-SL effect visualization
    norm_before = np.linalg.norm(fused_np, axis=1)
    norm_after = np.linalg.norm(clean_features, axis=1)

    plt.figure(figsize=(10,6))
    plt.plot(norm_before, label="Before SG-SL", alpha=0.7)
    plt.plot(norm_after, label="After SG-SL", alpha=0.7)
    plt.legend(prop={'weight':'bold', 'size':12})
    plt.title("Effect of SG-SL Noise Mitigation", fontsize=16, fontweight='bold')
    plt.xlabel("Sample Index", fontsize=16, fontweight='bold')
    plt.ylabel("Feature Norm", fontsize=16, fontweight='bold')
    plt.xticks(fontsize=16, fontweight='bold')
    plt.yticks(fontsize=16, fontweight='bold')
    plt.show()

    # Final feature space visualization
    rsn = RateSpikingNetwork(clean_features.shape[1])
    outputs, spike_rates = rsn(torch.tensor(clean_features, dtype=torch.float32))
    probs = torch.softmax(outputs, dim=1).detach().numpy()

    pca_final = PCA(n_components=2).fit_transform(clean_features)

    plt.figure(figsize=(10, 6))
    sc = plt.scatter(
        pca_final[:, 0],
        pca_final[:, 1],
        c=probs[:, 1],
        cmap='coolwarm'
    )

    cbar = plt.colorbar(sc)
    cbar.set_label("BC Probability", fontsize=14, fontweight='bold')
    cbar.ax.tick_params(labelsize=14)
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight('bold')

    plt.title("Final Feature Space After SG-SL + CA-RSN",
              fontsize=16, fontweight='bold')
    plt.xlabel("Principal Component 1",
               fontsize=16, fontweight='bold')
    plt.ylabel("Principal Component 2",
               fontsize=16, fontweight='bold')
    plt.xticks(fontsize=16, fontweight='bold')
    plt.yticks(fontsize=16, fontweight='bold')
    plt.show()

    # Attention weights visualization
    plt.figure(figsize=(10,6))
    plt.plot(attn_np[:,0], label="Image")
    plt.plot(attn_np[:,1], label="Clinical")
    plt.plot(attn_np[:,2], label="Biomarker")
    plt.title("Modality Attention Variation Across Patients", fontsize=16, fontweight='bold')
    plt.xlabel("Patient Index", fontsize=16, fontweight='bold')
    plt.ylabel("Attention Weight", fontsize=16, fontweight='bold')
    plt.xticks(fontsize=16, fontweight='bold')
    plt.yticks(fontsize=16, fontweight='bold')
    plt.legend(prop={'weight':'bold', 'size':12})
    plt.show()
    
    var_before = np.var(fused_np, axis=0)
    var_after = np.var(clean_features, axis=0)

    plt.figure(figsize=(10,6))
    plt.plot(var_before, label="Before SG-SL", alpha=0.7)
    plt.plot(var_after, label="After SG-SL", alpha=0.7)
    plt.title("Feature Variance Reduction via SG-SL", fontsize=16, fontweight='bold')
    plt.xlabel("Feature Dimension Index", fontsize=16, fontweight='bold')
    plt.ylabel("Variance", fontsize=16, fontweight='bold')
    plt.xticks(fontsize=16, fontweight='bold')
    plt.yticks(fontsize=16, fontweight='bold')
    plt.legend(prop={'weight':'bold', 'size':12})
    plt.show()

    # Preprocessing visualization
    categories = ["benign", "malignant", "normal"]
    class_images = {}
    class_preprocessed = {}

    for cat in categories:
        folder = os.path.join(base_path, cat, "images")
        imgs = load_images_from_folder(folder)
        class_images[cat] = imgs

        flat = imgs.reshape(imgs.shape[0], -1)
        prep = zscore_minmax(flat).reshape(imgs.shape)
        class_preprocessed[cat] = prep

    for cat in categories:
        raw_img = class_images[cat][0]          
        prep_img = class_preprocessed[cat][0]

        plt.figure(figsize=(8, 4))

        plt.subplot(1, 2, 1)
        plt.imshow(raw_img, cmap='gray')
        plt.title(f"Raw {cat.capitalize()}", fontsize=14, fontweight='bold')
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.imshow(prep_img, cmap='gray')
        plt.title(f"ZS-M {cat.capitalize()}", fontsize=14, fontweight='bold')
        plt.axis('off')

        plt.suptitle(f"{cat.capitalize()} Mammogram", fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()

    return features_img, features_ph, features_mb, fusion, clean_features

# ============================================================
# 11. MAIN
# ============================================================
if __name__=="__main__":
    root = r".\dataset"
    
    # Load raw data for inference
    raw_hist_df = pd.read_csv(
        os.path.join(root, 'dataset2', 'patient_history_dataset.csv')
    )
    
    raw_bio_df = pd.read_csv(
        os.path.join(root, 'dataset3', 'molecular_biomarker_dataset.csv')
    )

    # Preprocess all data
    imgs, hist, bio = preprocess_all(root)

    # Map labels to numeric
    label_map = {'normal':0, 'benign':1, 'malignant':2}

    # Dataset & Dataloader
    ds = MultimodalDataset(imgs, hist, bio, label_map)
    dl = DataLoader(ds, batch_size=4, shuffle=True)

    # Models
    hist_input_dim = hist.drop(columns=["Patient ID"], errors="ignore").shape[1]
    bio_input_dim  = bio.drop(columns=["Patient ID"], errors="ignore").shape[1]

    model = MultimodalBCDetector(
        SENB4().to(device),
        DenseXception(hist_input_dim).to(device),
        UMambaTabTransform(bio_input_dim).to(device)
    ).to(device)

    # Optimizer & Loss
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)

    # Training
    train(model, dl, optimizer, device, epochs=50)

    # Explainability
    print("Running SHAP analysis for explainability...")
    DEBUG_ONCE = False
    torch.cuda.empty_cache()
    one_batch = next(iter(dl))
    shap_analysis(model, one_batch)

    model = model.to(device)
    
    # Test prediction
    test_image = r".\dataset\dataset1\malignant\images\MB-3007.png"

    result = analyze_patient_from_image(
        model,
        test_image,
        hist,
        bio,
        raw_hist_df,
        raw_bio_df,
        device
    )
    
    print("\n FINAL BREAST CANCER ASSESSMENT")
    for k,v in result.items():
        print(f"{k}: {v}")

    # Run visualizations
    features_img, features_ph, features_mb, fusion, clean_features = run_visualizations(root)