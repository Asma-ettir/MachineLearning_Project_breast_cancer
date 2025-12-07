# 📸 Sources d'Images Médicales pour le Chatbot

Ce guide vous indique où trouver des images médicales (IRM, mammographie, histopathologie) pour tester le chatbot de détection du cancer du sein.

## ⚠️ Note Importante

Le dataset Wisconsin (sur lequel les modèles sont entraînés) utilise des **images d'histopathologie** (analyse de cellules au microscope). Cependant, le chatbot peut analyser différents types d'images médicales :
- ✅ **Histopathologie** (meilleur résultat - images de cellules)
- ✅ **Mammographie** (radiographie du sein)
- ⚠️ **IRM** (peut fonctionner mais nécessite un pré-traitement adapté)

## 🗂️ Bases de Données Publiques Gratuites

### 1. **The Cancer Imaging Archive (TCIA)**
**URL**: https://www.cancerimagingarchive.net/

- **Gratuit** et ouvert au public
- Contient des IRM, CT scans, mammographies
- Dataset recommandé: **"Breast MRI"** ou **"Breast Cancer Screening"**
- Format: DICOM (nécessite conversion en PNG/JPG)

**Comment télécharger**:
1. Créez un compte gratuit
2. Recherchez "Breast Cancer" ou "Breast MRI"
3. Téléchargez les datasets
4. Utilisez un outil DICOM viewer pour convertir en PNG/JPG

### 2. **Kaggle Datasets**
**URL**: https://www.kaggle.com/datasets

Recherchez ces datasets:
- **"Breast Histopathology Images"**
- **"Breast Cancer Histopathological Database (BreakHis)"**
- **"Breast Cancer MRI"**
- **"Wisconsin Breast Cancer Dataset"**

**Avantages**: 
- Format déjà prêt (PNG/JPG)
- Facile à télécharger
- Images annotées

### 3. **UCI Machine Learning Repository**
**URL**: https://archive.ics.uci.edu/ml/datasets.php

- Dataset: **"Breast Cancer Wisconsin (Diagnostic)"**
- Contient des images d'histopathologie
- Format: CSV avec features (mais vous pouvez trouver les images originales)

### 4. **BreakHis Dataset**
**URL**: https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/

- **Spécialement pour l'histopathologie**
- 7,909 images de haute qualité
- Format: PNG
- Classes: Benign (B) et Malignant (M)

### 5. **CBIS-DDSM (Digital Database for Screening Mammography)**
**URL**: https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset

- Images de **mammographie**
- Format PNG
- Annotées (Benign/Malignant)

## 🖼️ Types d'Images Recommandées

### ✅ **Meilleur: Images d'Histopathologie**
- Images de cellules au microscope
- Format: PNG, JPG, TIFF
- Résolution: 512x512 à 2048x2048 pixels
- Exemple: Cellules du sein colorées (H&E staining)

### ✅ **Bon: Images de Mammographie**
- Radiographies du sein
- Format: PNG, JPG
- Résolution: Variable
- Contraste élevé recommandé

### ⚠️ **IRM (IRM)**
- Peut fonctionner mais nécessite adaptation
- Format: DICOM (convertir en PNG/JPG)
- Slices individuels fonctionnent mieux que volumes 3D

## 📥 Comment Télécharger et Utiliser

### Option 1: Kaggle (Le Plus Simple)

```bash
# 1. Installez Kaggle API
pip install kaggle

# 2. Téléchargez un dataset
kaggle datasets download -d nom-du-dataset

# 3. Décompressez
unzip nom-du-dataset.zip
```

### Option 2: TCIA (Pour IRM)

1. Allez sur https://www.cancerimagingarchive.net/
2. Créez un compte
3. Recherchez "Breast MRI"
4. Téléchargez les fichiers DICOM
5. Utilisez un convertisseur DICOM → PNG:
   - **pydicom** (Python)
   - **ImageJ** (logiciel gratuit)
   - **RadiAnt DICOM Viewer** (gratuit)

### Option 3: BreakHis (Recommandé pour Histopathologie)

1. Visitez: https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/
2. Téléchargez le dataset complet
3. Les images sont déjà en PNG
4. Organisez-les par classe (B/M)

## 🔧 Conversion DICOM → PNG (pour IRM)

Si vous avez des fichiers DICOM, utilisez ce script Python:

```python
import pydicom
from PIL import Image
import numpy as np

def dicom_to_png(dicom_path, output_path):
    """Convertit un fichier DICOM en PNG"""
    ds = pydicom.dcmread(dicom_path)
    pixel_array = ds.pixel_array
    
    # Normaliser les valeurs
    pixel_array = pixel_array.astype(np.float32)
    pixel_array = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min())
    pixel_array = (pixel_array * 255).astype(np.uint8)
    
    # Sauvegarder
    img = Image.fromarray(pixel_array)
    img.save(output_path)
    print(f"Converti: {output_path}")

# Utilisation
dicom_to_png("image.dcm", "image.png")
```

## 📋 Checklist Avant d'Utiliser une Image

- [ ] Format supporté: PNG, JPG, JPEG, TIFF
- [ ] Image en niveaux de gris ou couleur (sera convertie automatiquement)
- [ ] Résolution raisonnable (pas trop petite: minimum 256x256)
- [ ] Image contient des structures visibles (cellules, tissus, etc.)
- [ ] Pas trop de bruit ou d'artefacts

## 🎯 Datasets Recommandés pour Débuter

### Pour Histopathologie (Meilleur Résultat):
1. **BreakHis** - https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/
2. **Kaggle: Breast Histopathology Images**

### Pour Mammographie:
1. **CBIS-DDSM sur Kaggle**
2. **Mini-MIAS** (Mammographic Image Analysis Society)

### Pour IRM:
1. **TCIA Breast MRI Dataset**
2. **Kaggle: Breast Cancer MRI**

## ⚠️ Avertissements Légaux et Éthiques

1. **Respect de la Vie Privée**: Les images médicales sont sensibles
2. **Usage Éducatif**: Ces images sont pour la recherche/éducation uniquement
3. **Pas de Diagnostic Réel**: Ce chatbot est un outil éducatif, pas un diagnostic médical
4. **Consentement**: Assurez-vous d'avoir le droit d'utiliser les images

## 🚀 Test Rapide

Pour tester rapidement sans télécharger de grandes bases de données:

1. **Créez des images de test** avec le script `quick_start.py`
2. **Utilisez des images d'exemple** de Kaggle (petits datasets)
3. **Générez des images synthétiques** pour tester la pipeline

## 📞 Besoin d'Aide?

Si vous avez des difficultés à trouver ou convertir des images:
- Vérifiez les formats supportés dans `chatbot_app.py`
- Consultez la documentation de `feature_extractor.py`
- Testez d'abord avec des images simples avant d'utiliser des IRM complexes

---

**Note**: Le chatbot fonctionne mieux avec des images d'histopathologie car c'est le type d'image utilisé pour entraîner les modèles. Les IRM peuvent nécessiter un pré-traitement supplémentaire.

