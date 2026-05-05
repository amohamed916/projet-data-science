# Projet Data Science M2 - Maintenance Predictive Industrielle

Ce projet implemente un MVP de maintenance predictive industrielle a partir de donnees capteurs machine.

Il couvre les briques principales demandees dans les consignes:
- preparation et exploration des donnees,
- comparaison multi-modeles (Machine Learning + Deep Learning),
- selection d'un modele final,
- mise en production locale via un dashboard Streamlit.

## Objectif

Predire `failure_within_24h` (panne dans les 24h) a partir de mesures capteurs comme:
- `vibration_rms`
- `temperature_motor`
- `current_phase_avg`
- `pressure_level`
- `rpm`
- `hours_since_maintenance`
- `ambient_temp`
- `operating_mode`

## Contenu du projet

- `Maintenance_Predictive_Optimal.ipynb`  
  Notebook principal: EDA, preprocessing, entrainement, comparaison de modeles, analyse des performances et export du modele final.

- `app.py`  
  Dashboard Streamlit pour simuler un scenario machine et obtenir une prediction de risque de panne.

- `predictive_maintenance_v3.csv`  
  Dataset local utilise pour l'analyse et l'entrainement.

- `model.pkl`  
  Pipeline modele exporte depuis le notebook et charge par `app.py`.

## Methodologie (resume)

Le notebook applique une demarche complete:
1. Chargement et verification de la qualite des donnees.
2. Separation stricte train/test pour eviter le data leakage.
3. Preprocessing avec pipeline (`ColumnTransformer`, encodage, scaling).
4. Comparaison d'au moins 4 modeles, incluant un modele Deep Learning (MLP).
5. Evaluation avec metriques adaptees a la classification (accuracy, precision, recall, F1, ROC-AUC).
6. Gestion du desequilibre de classes (tests avec techniques de reequilibrage).
7. Interpretation des resultats et selection du modele final.
8. Export du modele (`model.pkl`) pour l'inference via Streamlit.

## Prerequis

- Python 3.10+ (recommande)
- pip

Packages Python utilises:
- `pandas`
- `numpy`
- `scikit-learn`
- `imbalanced-learn`
- `matplotlib`
- `seaborn`
- `joblib`
- `streamlit`

Installation rapide:

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn joblib streamlit
```

## Lancement du projet

### 1) Ouvrir le dossier

Placez-vous dans le dossier du projet:

```bash
cd "d:\Office365_data\amohamed\Onedrive\OneDrive - Groupement les Mousquetaires\Documents\data_science_M2"
```

### 2) Verifier les fichiers requis

Verifier la presence de:
- `predictive_maintenance_v3.csv`
- `Maintenance_Predictive_Optimal.ipynb`
- `app.py`
- `model.pkl`

Si `model.pkl` est absent, executez les cellules de fin du notebook pour regenerer l'export.

### 3) Lancer le dashboard Streamlit

```bash
streamlit run app.py
```

Puis ouvrir l'URL locale affichee dans le terminal (en general `http://localhost:8501`).

## Utilisation du dashboard

1. Regler les capteurs dans la barre laterale.
2. Definir le seuil de decision (par defaut `0.40`, oriente recall).
3. Cliquer sur **Predire**.
4. Lire:
   - la classe predite (`Panne` / `Pas de panne`),
   - la probabilite de panne,
   - l'interpretation metier (risque eleve/modere/faible).

## Architecture actuelle

Le projet est operationnel en mode local:
- **Data + entrainement** dans le notebook,
- **Inference + interface** dans Streamlit via chargement de `model.pkl`.

## Evolutions possibles (conformes au sujet)

- Ajouter une API REST (`/predict`, `/health`) avec FastAPI ou Flask.
- Ajouter SHAP pour une explicabilite locale des predictions.
- Integrer d'autres cibles (`failure_type`, `rul_hours`) pour une approche multi-taches.
- Mettre en place une arborescence modulaire (`src/`, `models/`, `api/`, `dashboard/`).

## Auteur

Projet realise dans le cadre du module Data Science M2 (EFREI) par Ahmed MOHAMED et Romain LEPRETRE
