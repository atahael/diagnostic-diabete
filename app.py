from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Suppress benign warning from external tracker when no ScriptRunContext is present
warnings.filterwarnings("ignore", message=".*missing ScriptRunContext.*")

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    precision_score, recall_score, f1_score
)

from sklearn.tree import DecisionTreeClassifier, plot_tree

# ----------------------------
# PAGE CONFIG (Design)
# ----------------------------
logo = str(Path(__file__).resolve().parent / "assets" / "logo.svg")

st.set_page_config(
    page_title="Diagnostic Diabète",
    page_icon=logo,
    layout="wide"
)
st.logo(logo, icon_image=logo)

st.title("Diagnostic du diabète (Streamlit + ML)")
st.caption("Nettoyage → Feature Engineering → Régression Logistique / Arbre de décision → Évaluation")

# ----------------------------
# SIDEBAR (Contrôles)
# ----------------------------
st.sidebar.header("⚙️ Paramètres_toggle")

show_data = st.sidebar.checkbox("Afficher l'aperçu des données", True)
show_cleaning = st.sidebar.checkbox("Afficher détails du nettoyage", False)
show_fe = st.sidebar.checkbox("Afficher Feature Engineering", False)
test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random state", 0, 9999, 42, 1)

st.sidebar.markdown("---")
do_cv = st.sidebar.checkbox("Faire la cross-validation (F1) - LogReg", True)
do_grid = st.sidebar.checkbox("Optimiser hyperparamètres (GridSearch) - LogReg", True)

st.sidebar.markdown("---")
st.sidebar.subheader("🌳 Arbre de décision")

tree_max_depth = st.sidebar.slider("max_depth", 1, 20, 5)
tree_min_samples_split = st.sidebar.slider("min_samples_split", 2, 20, 2)
tree_min_samples_leaf = st.sidebar.slider("min_samples_leaf", 1, 20, 1)
tree_criterion = st.sidebar.selectbox("criterion", ["gini", "entropy", "log_loss"])
show_tree_plot = st.sidebar.checkbox("Afficher l'arbre (plot)", False)

# ----------------------------
# LOAD DATA
# ----------------------------
@st.cache_data
def load_data(path="data/diabetes.csv"):
    return pd.read_csv(path)

df = load_data()

if show_data:
    st.subheader("1) 📥 Données")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.write("Aperçu :")
        st.dataframe(df.head(), use_container_width=True)
    with col2:
        st.write("Dimensions :")
        st.metric("Lignes", df.shape[0])
        st.metric("Colonnes", df.shape[1])

# ----------------------------
# 2) CLEANING
# ----------------------------
st.subheader("2) 🧹 Nettoyage")

# Valeurs manquantes (NaN)
missing = df.isnull().sum()

# Incohérences : zéros impossibles
cols_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
zeros_count = {c: int((df[c] == 0).sum()) for c in cols_zero}

# Détection outliers (IQR) – simple résumé
def iqr_outliers_summary(dataframe, cols):
    summary = {}
    for col in cols:
        Q1 = dataframe[col].quantile(0.25)
        Q3 = dataframe[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((dataframe[col] < lower) | (dataframe[col] > upper)).sum()
        summary[col] = int(outliers)
    return summary

features_base = [
    'Pregnancies','Glucose','BloodPressure','SkinThickness',
    'Insulin','BMI','DiabetesPedigreeFunction','Age'
]

outliers_summary = iqr_outliers_summary(df, features_base)

# UI propre : 3 cartes
c1, c2, c3 = st.columns(3)
with c1:
    st.write("**Valeurs manquantes (NaN)**")
    st.dataframe(missing.to_frame("count"), use_container_width=True)
with c2:
    st.write("**Zéros incohérents**")
    st.dataframe(pd.DataFrame(zeros_count, index=["count"]).T, use_container_width=True)
with c3:
    st.write("**Outliers (IQR) / colonne**")
    st.dataframe(pd.DataFrame(outliers_summary, index=["count"]).T, use_container_width=True)

# Application du nettoyage (simple)
df_clean = df.copy()

# 1) Remplacer zéros incohérents par NaN
df_clean[cols_zero] = df_clean[cols_zero].replace(0, np.nan)

# 2) Imputation médiane sur ces colonnes
imputer = SimpleImputer(strategy='median')
df_clean[cols_zero] = imputer.fit_transform(df_clean[cols_zero])

# 3) Age en int (optionnel)
df_clean['Age'] = df_clean['Age'].astype(int)

# 4) Traitement outliers (remplacer par médiane)
for col in features_base:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    med = df_clean[col].median()
    df_clean.loc[df_clean[col] < lower, col] = med
    df_clean.loc[df_clean[col] > upper, col] = med

if show_cleaning:
    st.write("✅ Données après nettoyage :")
    st.dataframe(df_clean.head(), use_container_width=True)

# ----------------------------
# 3) FEATURE ENGINEERING
# ----------------------------
st.subheader("3) 🧠 Feature Engineering")

df_fe = df_clean.copy()

df_fe['High_Glucose'] = (df_fe['Glucose'] >= 140).astype(int)
df_fe['Obesity'] = (df_fe['BMI'] >= 30).astype(int)
df_fe['Age_BMI'] = df_fe['Age'] * df_fe['BMI']
df_fe['Insulin_Glucose'] = df_fe['Insulin'] / (df_fe['Glucose'] + 1e-6)
df_fe['Log_Insulin'] = np.log1p(df_fe['Insulin'])

df_fe['BMI_Category'] = pd.cut(
    df_fe['BMI'],
    bins=[0, 18.5, 25, 30, 100],
    labels=['Under', 'Normal', 'Over', 'Obese']
)
df_fe = pd.get_dummies(df_fe, columns=['BMI_Category'], drop_first=True)

if show_fe:
    st.write("Colonnes après FE :")
    st.write(list(df_fe.columns))
    st.dataframe(df_fe.head(), use_container_width=True)

# ----------------------------
# 4) MODEL + EVALUATION (Tabs)
# ----------------------------
st.subheader("4) 🤖 Modélisation & Évaluation")

# IMPORTANT : X,Y doivent être créés APRÈS nettoyage/FE
X_basic = df_clean[features_base]
X_eng = df_fe.drop(columns=['Outcome'])  # toutes les colonnes sauf cible
y = df_fe['Outcome']

def train_eval_logreg(X, y, test_size, random_state):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }

    cm = confusion_matrix(y_test, y_pred)
    report = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).T

    return model, scaler, metrics, cm, report

def train_eval_tree(X, y, test_size, random_state, max_depth, min_samples_split, min_samples_leaf, criterion):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = DecisionTreeClassifier(
        random_state=random_state,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        criterion=criterion
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }

    cm = confusion_matrix(y_test, y_pred)
    report = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).T

    return model, metrics, cm, report

tab1, tab2, tab3, tab4 , tab5 = st.tabs(["Régression logistique", "Comparaison FE", "CV + GridSearch", "Arbre de décision","Prédiction"])

with tab1:
    st.markdown("### ✅ Régression Logistique (avec FE activé)")
    model_lr, scaler_lr, metrics_lr, cm_lr, report_lr = train_eval_logreg(X_eng, y, test_size, random_state)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics_lr['accuracy']:.2f}")
    m2.metric("Precision", f"{metrics_lr['precision']:.2f}")
    m3.metric("Recall", f"{metrics_lr['recall']:.2f}")
    m4.metric("F1-score", f"{metrics_lr['f1']:.2f}")

    left, right = st.columns([1, 1])
    with left:
        st.write("**Matrice de confusion**")
        fig, ax = plt.subplots()
        sns.heatmap(cm_lr, annot=True, fmt="d", ax=ax, cmap="Blues")
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        st.pyplot(fig)

    with right:
        st.write("**Classification report (tableau)**")
        st.dataframe(report_lr.round(3), use_container_width=True)

with tab2:
    st.markdown("### 🔁 Comparaison : Sans FE vs Avec FE (LogReg)")

    _, _, met_basic, _, _ = train_eval_logreg(X_basic, y, test_size, random_state)
    _, _, met_eng, _, _ = train_eval_logreg(X_eng, y, test_size, random_state)

    comp = pd.DataFrame([
        {"Version": "Sans FE", **met_basic},
        {"Version": "Avec FE", **met_eng},
    ])
    st.dataframe(comp.round(3), use_container_width=True)

with tab3:
    st.markdown("### 🧪 Validation croisée + Optimisation (LogReg)")

    if do_cv:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_eng)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        base_model = LogisticRegression(max_iter=1000)

        scores = cross_val_score(base_model, X_scaled, y, cv=cv, scoring="f1")
        st.write("**F1 (5-fold)** :", np.round(scores, 3))
        st.metric("Moyenne F1", f"{scores.mean():.2f}")

    if do_grid:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_eng)

        param_grid = {
            'C': [0.01, 0.1, 1, 10],
            'penalty': ['l2'],
            'solver': ['lbfgs'],
            'class_weight': [None, 'balanced']
        }

        grid = GridSearchCV(
            estimator=LogisticRegression(max_iter=1000),
            param_grid=param_grid,
            cv=5,
            scoring='f1',
            n_jobs=-1
        )
        grid.fit(X_scaled, y)

        st.write("**Meilleurs paramètres :**", grid.best_params_)
        st.metric("Meilleur F1 (CV)", f"{grid.best_score_:.2f}")

with tab4:
    st.markdown("### 🌳 Arbre de décision (sur les features FE)")

    tree_model, metrics_t, cm_t, report_t = train_eval_tree(
        X_eng, y,
        test_size=test_size,
        random_state=random_state,
        max_depth=tree_max_depth,
        min_samples_split=tree_min_samples_split,
        min_samples_leaf=tree_min_samples_leaf,
        criterion=tree_criterion
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics_t['accuracy']:.2f}")
    m2.metric("Precision", f"{metrics_t['precision']:.2f}")
    m3.metric("Recall", f"{metrics_t['recall']:.2f}")
    m4.metric("F1-score", f"{metrics_t['f1']:.2f}")

    left, right = st.columns([1, 1])
    with left:
        st.write("**Matrice de confusion**")
        fig, ax = plt.subplots()
        sns.heatmap(cm_t, annot=True, fmt="d", ax=ax, cmap="Greens")
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        st.pyplot(fig)

    with right:
        st.write("**Classification report (tableau)**")
        st.dataframe(report_t.round(3), use_container_width=True)

    st.markdown("### 📌 Importance des variables")
    importances = pd.Series(tree_model.feature_importances_, index=X_eng.columns).sort_values(ascending=False)
    st.dataframe(importances.head(15).to_frame("importance"), use_container_width=True)

    if show_tree_plot:
        st.markdown("### 🌲 Visualisation de l'arbre (limité pour rester lisible)")
        fig, ax = plt.subplots(figsize=(16, 6))
        plot_tree(
            tree_model,
            feature_names=X_eng.columns,
            class_names=["Non", "Oui"],
            filled=True,
            max_depth=min(tree_max_depth, 3),
            ax=ax
        )
        st.pyplot(fig)
with tab5:
    st.markdown("### 🩺 Prédiction (Nouveau patient)")

    st.info("Remplis les valeurs du patient, puis clique sur 'Prédire'")

    with st.form("patient_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            Pregnancies = st.number_input("Pregnancies", 0, 20, 1)
            Glucose = st.number_input("Glucose", 0.0, 300.0, 120.0)
            BloodPressure = st.number_input("BloodPressure", 0.0, 200.0, 70.0)
        with col2:
            SkinThickness = st.number_input("SkinThickness", 0.0, 100.0, 20.0)
            Insulin = st.number_input("Insulin", 0.0, 900.0, 80.0)
            BMI = st.number_input("BMI", 0.0, 80.0, 28.0)
        with col3:
            DiabetesPedigreeFunction = st.number_input("DiabetesPedigreeFunction", 0.0, 3.0, 0.5)
            Age = st.number_input("Age", 1, 120, 33)

        model_choice = st.selectbox("Choisir le modèle", ["Régression Logistique", "Arbre de décision"])
        predict_btn = st.form_submit_button("✅ Prédire")
    
    user_df = pd.DataFrame([{
        "Pregnancies": Pregnancies,
        "Glucose": Glucose,
        "BloodPressure": BloodPressure,
        "SkinThickness": SkinThickness,
        "Insulin": Insulin,
        "BMI": BMI,
        "DiabetesPedigreeFunction": DiabetesPedigreeFunction,
        "Age": int(Age)
    }])

    # --- Appliquer le même nettoyage que le dataset ---
    # 1) remplacer les zéros incohérents par NaN puis imputer médiane (même logique)
    user_clean = user_df.copy()
    user_clean[cols_zero] = user_clean[cols_zero].replace(0, np.nan)

    # Utiliser la médiane du dataset (df_clean) pour éviter de fitter sur 1 ligne
    medians = df_clean[cols_zero].median()
    user_clean[cols_zero] = user_clean[cols_zero].fillna(medians)

    # --- Appliquer le même Feature Engineering que X_eng ---
    user_fe = user_clean.copy()

    user_fe["High_Glucose"] = (user_fe["Glucose"] >= 140).astype(int)
    user_fe["Obesity"] = (user_fe["BMI"] >= 30).astype(int)
    user_fe["Age_BMI"] = user_fe["Age"] * user_fe["BMI"]
    user_fe["Insulin_Glucose"] = user_fe["Insulin"] / (user_fe["Glucose"] + 1e-6)
    user_fe["Log_Insulin"] = np.log1p(user_fe["Insulin"])

    # BMI Category dummies (comme df_fe)
    user_fe["BMI_Category"] = pd.cut(
        user_fe["BMI"],
        bins=[0, 18.5, 25, 30, 100],
        labels=["Under", "Normal", "Over", "Obese"]
    )
    user_fe = pd.get_dummies(user_fe, columns=["BMI_Category"], drop_first=True)

    # ⚠️ Alignement des colonnes (très important)
    # On force user_fe à avoir EXACTEMENT les colonnes de X_eng
    user_fe = user_fe.reindex(columns=X_eng.columns, fill_value=0)

    if predict_btn:
        # (Re)entraîner les 2 modèles sur tout X_eng,y pour prédire (simple et efficace)
        # 1) Logistic Regression
        scaler_pred = StandardScaler()
        X_all_scaled = scaler_pred.fit_transform(X_eng)
        lr_pred = LogisticRegression(max_iter=1000)
        lr_pred.fit(X_all_scaled, y)

        # 2) Decision Tree
        tree_pred = DecisionTreeClassifier(
            random_state=random_state,
            max_depth=tree_max_depth,
            min_samples_split=tree_min_samples_split,
            min_samples_leaf=tree_min_samples_leaf,
            criterion=tree_criterion
        )
        tree_pred.fit(X_eng, y)

        if model_choice == "Régression Logistique":
            x_input = scaler_pred.transform(user_fe)
            proba = lr_pred.predict_proba(x_input)[0, 1]
            pred = int(lr_pred.predict(x_input)[0])
        else:
            proba = tree_pred.predict_proba(user_fe)[0, 1]
            pred = int(tree_pred.predict(user_fe)[0])

        # --- Affichage résultat ---
        st.markdown("### ✅ Résultat")
        if pred == 1:
            st.error(f"Risque de diabète : **OUI**  (probabilité ≈ {proba:.2f})")
        else:
            st.success(f"Risque de diabète : **NON** (probabilité ≈ {proba:.2f})")

        st.caption("⚠️ Ce résultat est éducatif et ne remplace pas un diagnostic médical.")
