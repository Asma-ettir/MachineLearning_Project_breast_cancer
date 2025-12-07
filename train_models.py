"""
Train and save XGBoost and ANN models for breast cancer detection
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Configuration TensorFlow pour éviter les problèmes
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Désactive les avertissements

# Import TensorFlow avec gestion d'erreur
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
    
    # Configuration pour éviter les problèmes de mémoire GPU
    try:
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass  # Configuration déjà effectuée
    
except ImportError as e:
    print(f"⚠️  TensorFlow n'est pas disponible: {str(e)}")
    print("   Installez avec: pip install tensorflow")
    print("   Ou utilisez le script: python fix_tensorflow.py")
    TENSORFLOW_AVAILABLE = False
    tf = None
except Exception as e:
    print(f"⚠️  Erreur lors du chargement de TensorFlow: {str(e)}")
    TENSORFLOW_AVAILABLE = False
    tf = None


def load_and_prepare_data(data_path="data.csv"):
    """Load and prepare the dataset."""
    print("Loading data...")
    df = pd.read_csv(data_path, sep=",", engine="python", header=0)
    
    # Clean data
    df = df.drop(columns=['id', 'Unnamed: 32'], errors='ignore')
    
    # Encode target: M = 1 (malignant), B = 0 (benign)
    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})
    
    # Separate features and target
    X = df.drop('diagnosis', axis=1)
    y = df['diagnosis']
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test, scaler, X.columns.tolist()


def train_xgboost(X_train, y_train, X_test, y_test):
    """Train XGBoost model."""
    print("\n" + "="*80)
    print("Training XGBoost Model")
    print("="*80)
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.02,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False
    )
    
    xgb_model.fit(X_train, y_train)
    
    # Evaluate
    train_acc = xgb_model.score(X_train, y_train)
    test_acc = xgb_model.score(X_test, y_test)
    
    print(f"Training Accuracy: {train_acc:.5f} ({train_acc*100:.2f}%)")
    print(f"Test Accuracy: {test_acc:.5f} ({test_acc*100:.2f}%)")
    
    return xgb_model


def train_ann(X_train, y_train, X_test, y_test):
    """Train Artificial Neural Network model."""
    if not TENSORFLOW_AVAILABLE:
        print("\n" + "="*80)
        print("Training ANN Model")
        print("="*80)
        print("❌ TensorFlow n'est pas disponible. ANN ne peut pas être entraîné.")
        print("   Installez TensorFlow avec: pip install tensorflow")
        print("   Ou utilisez le script: python fix_tensorflow.py")
        return None
    
    print("\n" + "="*80)
    print("Training ANN Model")
    print("="*80)
    
    try:
        # Create ANN model
        model = Sequential([
            Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Train model
        print("Training in progress...")
        history = model.fit(
            X_train, y_train,
            epochs=200,
            batch_size=32,
            validation_data=(X_test, y_test),
            verbose=1
        )
        
        # Evaluate
        train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        
        print(f"Training Accuracy: {train_acc:.5f} ({train_acc*100:.2f}%)")
        print(f"Test Accuracy: {test_acc:.5f} ({test_acc*100:.2f}%)")
        
        return model
    except Exception as e:
        print(f"❌ Erreur lors de l'entraînement de l'ANN: {str(e)}")
        print("   Vérifiez votre installation TensorFlow")
        return None


def save_models(xgb_model, ann_model, scaler, feature_names):
    """Save trained models and scaler."""
    print("\n" + "="*80)
    print("Saving Models")
    print("="*80)
    
    # Create models directory
    os.makedirs("models", exist_ok=True)
    
    # Save XGBoost model
    xgb_model.save_model("models/xgboost_model.json")
    print("✓ XGBoost model saved to models/xgboost_model.json")
    
    # Save ANN model (si disponible)
    if ann_model is not None:
        try:
            ann_model.save("models/ann_model.h5")
            print("✓ ANN model saved to models/ann_model.h5")
        except Exception as e:
            print(f"⚠️  Erreur lors de la sauvegarde de l'ANN: {str(e)}")
    else:
        print("⚠️  ANN model non disponible (non sauvegardé)")
    
    # Save scaler
    joblib.dump(scaler, "models/scaler.pkl")
    print("✓ Scaler saved to models/scaler.pkl")
    
    # Save feature names
    import json
    with open("models/feature_names.json", "w") as f:
        json.dump(feature_names, f)
    print("✓ Feature names saved to models/feature_names.json")
    
    print("\nAll models saved successfully!")


def main():
    """Main function to train and save models."""
    print("="*80)
    print("Breast Cancer Detection - Model Training")
    print("="*80)
    
    # Load and prepare data
    X_train, X_test, y_train, y_test, scaler, feature_names = load_and_prepare_data()
    
    # Train XGBoost
    xgb_model = train_xgboost(X_train, y_train, X_test, y_test)
    
    # Train ANN (si TensorFlow est disponible)
    ann_model = None
    if TENSORFLOW_AVAILABLE:
        ann_model = train_ann(X_train, y_train, X_test, y_test)
    else:
        print("\n⚠️  ANN non entraîné car TensorFlow n'est pas disponible.")
        print("   Vous pouvez toujours utiliser XGBoost qui est très performant.")
    
    # Save models
    save_models(xgb_model, ann_model, scaler, feature_names)
    
    print("\n" + "="*80)
    print("Training Complete!")
    print("="*80)


if __name__ == "__main__":
    main()

