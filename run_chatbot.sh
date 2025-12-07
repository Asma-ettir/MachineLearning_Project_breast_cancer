#!/bin/bash

echo "========================================"
echo " Breast Cancer Detection Chatbot"
echo "========================================"
echo ""

# Vérifier si les modèles existent
if [ ! -f "models/xgboost_model.json" ]; then
    echo "[ERREUR] Les modèles ne sont pas entraînés!"
    echo ""
    echo "Veuillez d'abord exécuter: python train_models.py"
    echo ""
    exit 1
fi

echo "[OK] Modèles trouvés"
echo ""
echo "Lancement du chatbot..."
echo ""
echo "Le chatbot s'ouvrira dans votre navigateur."
echo "Appuyez sur Ctrl+C pour arrêter."
echo ""

streamlit run chatbot_app.py


