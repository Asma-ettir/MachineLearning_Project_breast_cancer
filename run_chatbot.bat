@echo off
echo ========================================
echo  Breast Cancer Detection Chatbot
echo ========================================
echo.

REM Vérifier si les modèles existent
if not exist "models\xgboost_model.json" (
    echo [ERREUR] Les modeles ne sont pas entraines!
    echo.
    echo Veuillez d'abord executer: python train_models.py
    echo.
    pause
    exit /b 1
)

echo [OK] Modeles trouves
echo.
echo Lancement du chatbot...
echo.
echo Le chatbot s'ouvrira dans votre navigateur.
echo Appuyez sur Ctrl+C pour arreter.
echo.

streamlit run chatbot_app.py

pause


