# Diagnostic du diabète — Streamlit + ML

Petit projet démonstratif montrant un pipeline ML complet (nettoyage, feature engineering, entraînement et évaluation) exposé via une application Streamlit.

## Contenu
- `app.py` : application Streamlit principale (UI + preprocessing + modèles).
- `data/diabetes.csv` : jeu de données (Pima Indians Diabetes Dataset).
- `.agent.md` : directives de l'agent pair-programmer.

## Objectifs
- Explorer et visualiser le dataset.
- Nettoyage simple (zéros incohérents → NaN → imputation médiane).
- Feature engineering basique (indicateurs, log, interactions).
- Modèles : régression logistique et arbre de décision.
- Interface de prédiction pour de nouveaux patients.

## Prérequis
- Python 3.8+
- Git (optionnel)

## Installation (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Ou (Unix / macOS)
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Lancer l'application
```powershell
streamlit run app.py
```
Puis ouvrez http://localhost:8501

## Structure recommandée (prochaines améliorations)
- Extraire la logique en modules : `data.py`, `features.py`, `model.py`, `ui.py`.
- Sérialiser le(s) modèle(s) entraîné(s) avec `joblib` pour éviter de ré-entraîner à chaque prédiction.
- Ajouter tests unitaires (`pytest`) pour le preprocessing et la logique d'entraînement.
- Ajouter `Dockerfile` + `docker-compose` pour déploiement local/CI.
- Gérer l'imbalance (class_weight ou SMOTE) et ajouter plus de métriques (ROC AUC, PR-AUC).

## Notes & bonnes pratiques
- Ne pas réentraîner en production : entraîner, valider, sérialiser puis charger pour prédiction.
- Conserver les versions de dépendances (voir `requirements.txt`).

## Contribuer
- Ouvrez une issue ou une PR pour proposer des changements.

---
Ce README est un point de départ — dites-moi si vous voulez que je génère aussi un `Dockerfile`, des tests `pytest`, ou que je modularise `app.py`.
