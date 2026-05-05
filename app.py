from pathlib import Path
import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Maintenance Predictive", page_icon="🛠️", layout="centered")

st.title("Dashboard - Maintenance Predictive Industrielle")
st.write(
    "Cette appli permet de simuler une machine et estimer le risque de panne dans les 24h "
    "(`failure_within_24h`)."
)
st.caption("Seuil de decision par defaut: 0.40 (orientation recall, conforme au notebook).")


@st.cache_resource
def load_model(model_path: Path):
    if not model_path.exists():
        return None, f"Modele introuvable: {model_path}"
    try:
        loaded_model = joblib.load(model_path)
        return loaded_model, None
    except Exception as e:
        return None, f"Impossible de charger le modele: {e}"


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"

with st.sidebar:
    st.header("Parametres machine")

    vibration_rms = st.slider("vibration_rms", min_value=0.0, max_value=10.0, value=3.2, step=0.1)
    temperature_motor = st.slider("temperature_motor", min_value=20.0, max_value=140.0, value=75.0, step=0.5)
    current_phase_avg = st.slider("current_phase_avg", min_value=0.0, max_value=60.0, value=25.0, step=0.5)
    pressure_level = st.slider("pressure_level", min_value=0.0, max_value=350.0, value=150.0, step=1.0)
    rpm = st.slider("rpm", min_value=0.0, max_value=7000.0, value=1800.0, step=10.0)
    hours_since_maintenance = st.slider(
        "hours_since_maintenance", min_value=0.0, max_value=1500.0, value=250.0, step=5.0
    )
    ambient_temp = st.slider("ambient_temp", min_value=-10.0, max_value=60.0, value=23.0, step=0.5)
    operating_mode = st.selectbox("operating_mode", options=["normal", "eco", "performance", "boost"])
    decision_threshold = st.slider("Seuil de decision", min_value=0.10, max_value=0.90, value=0.40, step=0.05)

predict_clicked = st.button("Predire")

if not MODEL_PATH.exists():
    st.error("Fichier modele introuvable.")
    st.code(f"Chemin attendu: {MODEL_PATH}")
    st.info("Place `model.pkl` dans le meme dossier que `app.py`.")
elif predict_clicked:
    with st.spinner("Chargement du modele..."):
        model, model_error = load_model(MODEL_PATH)

    if model is None:
        st.error("Le modele n'a pas pu etre charge.")
        if model_error:
            st.code(model_error)
        st.stop()

    input_df = pd.DataFrame(
        [
            {
                "vibration_rms": vibration_rms,
                "temperature_motor": temperature_motor,
                "current_phase_avg": current_phase_avg,
                "pressure_level": pressure_level,
                "rpm": rpm,
                "hours_since_maintenance": hours_since_maintenance,
                "ambient_temp": ambient_temp,
                "operating_mode": operating_mode,
            }
        ]
    )

    try:
        proba_failure = float(model.predict_proba(input_df)[0, 1])
        pred = int(proba_failure >= decision_threshold)
    except Exception as e:
        st.error("Erreur pendant la prediction. Verifie les features attendues par le modele.")
        st.code(str(e))
        st.stop()

    st.subheader("Resultat")
    st.write(f"**Classe predite :** {'Panne' if pred == 1 else 'Pas de panne'}")
    st.write(f"**Probabilite de panne :** {proba_failure:.2%}")
    st.write(f"**Seuil applique :** {decision_threshold:.2f}")

    # Bonus: barre de probabilite
    st.progress(min(max(proba_failure, 0.0), 1.0))

    st.subheader("Interpretation metier")
    if proba_failure >= max(0.70, decision_threshold):
        st.error("Risque eleve de panne. Intervention recommandee rapidement.")
    elif proba_failure >= decision_threshold:
        st.warning("Risque modere. Surveillance conseillee.")
    else:
        st.success("Pas de risque immediat detecte.")
else:
    st.info("Renseigne les capteurs dans la barre de gauche puis clique sur **Predire**.")
