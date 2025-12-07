# 🚀 Guide d'Utilisation du Chatbot - Images IRM

Guide complet pour utiliser le chatbot avec vos images IRM du dossier `image_IRM`.

## 📋 Prérequis

Avant de lancer le chatbot, assurez-vous d'avoir:

1. ✅ **Python installé** (version 3.8 ou supérieure)
2. ✅ **Toutes les dépendances installées**
3. ✅ **Modèles entraînés** (XGBoost et/ou ANN)

## 🔧 Étape 1: Installation des Dépendances

Si ce n'est pas déjà fait, installez les dépendances:

```bash
pip install -r requirements.txt
```

## 🎯 Étape 2: Entraînement des Modèles

**Important**: Vous devez entraîner les modèles avant d'utiliser le chatbot!

```bash
python train_models.py
```

Cela va:
- Charger les données de `data.csv`
- Entraîner le modèle XGBoost
- Entraîner le modèle ANN (si TensorFlow est disponible)
- Sauvegarder les modèles dans le dossier `models/`

**Note**: Si TensorFlow n'est pas installé, seul XGBoost sera entraîné (ce qui est suffisant, XGBoost est très performant).

## 🏃 Étape 3: Lancer le Chatbot

Une fois les modèles entraînés, lancez le chatbot:

```bash
streamlit run chatbot_app.py
```

Le chatbot s'ouvrira automatiquement dans votre navigateur à l'adresse:
```
http://localhost:8501
```

## 📸 Étape 4: Utiliser le Chatbot avec vos Images IRM

### Option A: Sélectionner depuis le Dossier (Recommandé)

1. **Dans le chatbot**, vous verrez une section "📁 Or Select from Image Folder"
2. **Sélectionnez** une image dans le menu déroulant (ex: `1.png`, `2.png`, etc.)
3. L'image s'affichera automatiquement
4. **Cliquez** sur le bouton "🔍 Extract Features & Predict"
5. **Attendez** que les features soient extraites
6. **Consultez** les résultats de prédiction

### Option B: Upload Manuel

1. **Cliquez** sur "Choose an image file"
2. **Sélectionnez** une image depuis votre ordinateur
3. **Cliquez** sur "🔍 Extract Features & Predict"
4. **Consultez** les résultats

## 📊 Comprendre les Résultats

### Résultat: BENIGN (Non-Cancéreux) ✅
- **Couleur verte**: Tout va bien
- **Probabilité**: Pourcentage de confiance
- **Signification**: L'image ne montre pas de signes de cancer

### Résultat: MALIGNANT (Cancéreux) ⚠️
- **Couleur rouge**: Attention requise
- **Probabilité**: Pourcentage de confiance
- **Avertissement**: Consultez un professionnel médical

### Informations Affichées

- **Features Extraites**: Les 30 caractéristiques extraites de l'image
- **Confiance du Modèle**: Pourcentage de confiance dans la prédiction
- **Importance des Features**: (Pour XGBoost) Les features les plus importantes

## 🔍 Vérification Rapide

Pour vérifier que tout fonctionne:

```bash
# 1. Vérifier que les modèles existent
dir models

# Vous devriez voir:
# - xgboost_model.json
# - ann_model.h5 (si TensorFlow est installé)
# - scaler.pkl
# - feature_names.json

# 2. Tester le chatbot
streamlit run chatbot_app.py
```

## 🐛 Résolution de Problèmes

### Problème: "Models not found"

**Solution**: 
```bash
python train_models.py
```

### Problème: "TensorFlow not available"

**Solution**: 
```bash
python fix_tensorflow.py
```

Ou installez TensorFlow manuellement:
```bash
pip install tensorflow
```

### Problème: "No images found in image_IRM folder"

**Vérifiez**:
- Le dossier `image_IRM` existe
- Les images sont en format PNG, JPG, JPEG, TIF, ou TIFF
- Les images sont dans le bon dossier

### Problème: "Error extracting features"

**Causes possibles**:
- Image corrompue
- Format non supporté
- Image trop petite ou trop grande

**Solution**: 
- Vérifiez que l'image est valide
- Essayez avec une autre image
- Assurez-vous que l'image est une image médicale (IRM, mammographie, etc.)

## 📁 Structure des Fichiers

```
G_projetML/
├── image_IRM/              # Vos images IRM (15 images PNG)
│   ├── 1.png
│   ├── 2.png
│   └── ...
├── models/                  # Modèles entraînés (créé après train_models.py)
│   ├── xgboost_model.json
│   ├── ann_model.h5
│   ├── scaler.pkl
│   └── feature_names.json
├── chatbot_app.py          # Application chatbot
├── train_models.py         # Script d'entraînement
├── feature_extractor.py    # Extraction de features
└── data.csv                # Dataset d'entraînement
```

## 🎯 Workflow Complet

```
1. Installer dépendances
   ↓
2. Entraîner modèles (train_models.py)
   ↓
3. Lancer chatbot (streamlit run chatbot_app.py)
   ↓
4. Sélectionner image depuis image_IRM
   ↓
5. Extraire features et prédire
   ↓
6. Consulter résultats
```

## 💡 Conseils

1. **Utilisez XGBoost** par défaut (plus rapide et très performant)
2. **Testez plusieurs images** pour voir la variabilité
3. **Consultez les features extraites** pour comprendre ce que le modèle analyse
4. **Note**: Ce chatbot est pour l'éducation/recherche, pas pour le diagnostic médical réel

## 🆘 Besoin d'Aide?

1. Vérifiez que tous les fichiers sont présents
2. Assurez-vous que les modèles sont entraînés
3. Consultez les messages d'erreur pour plus de détails
4. Vérifiez que Python et les dépendances sont correctement installés

---

**Bon test! 🎉**


