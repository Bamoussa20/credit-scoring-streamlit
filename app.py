import streamlit as st
import pandas as pd
import joblib

# =========================================================
# CONFIGURATION DE LA PAGE
# =========================================================
# Définit les paramètres globaux de l'application :
# - titre affiché dans l’onglet du navigateur
# - icône
# - mise en page en mode large (plus professionnel)
st.set_page_config(
    page_title="Credit Scoring Pro",
    page_icon="🏦",
    layout="wide"
)

# =========================================================
# STYLE CSS PERSONNALISÉ
# =========================================================
# Injection de CSS pour améliorer l’apparence (UI/UX)
# Permet de transformer Streamlit en application moderne
st.markdown("""
<style>

/* Arrière-plan général */
.main {
    background: linear-gradient(135deg, #eef2f7, #f8fafc);
}

/* Header principal (bandeau haut) */
.header {
    background: linear-gradient(90deg, #1f2c56, #3b5998);
    padding: 30px;
    border-radius: 15px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
}

/* Cartes (blocs visuels) */
.card {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 10px 25px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

/* Amélioration lisibilité des labels */
label {
    font-weight: 600 !important;
}

/* Résultat positif */
.result-ok {
    border-left: 8px solid #2ecc71;
    background: #ecfdf5;
}

/* Résultat négatif */
.result-bad {
    border-left: 8px solid #e74c3c;
    background: #fef2f2;
}

/* Bouton principal */
.stButton>button {
    background: linear-gradient(90deg, #1f2c56, #3b5998);
    color: white;
    border-radius: 10px;
    height: 50px;
    font-size: 16px;
    font-weight: bold;
    border: none;
}

/* Effet au survol */
.stButton>button:hover {
    opacity: 0.9;
}

/* Bloc KPI */
.metric-box {
    text-align: center;
    padding: 15px;
    border-radius: 10px;
    background: #f1f5f9;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER DE L’APPLICATION
# =========================================================
# Affichage du titre principal + description
st.markdown("""
<div class="header">
    <h1>🏦 Credit Scoring Intelligence</h1>
    <p>Analyse avancée du risque de défaut client basée sur le Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# CHARGEMENT DU MODÈLE
# =========================================================
# Chargement du modèle pré-entraîné (régression logistique)
# Le fichier .pkl doit être dans le même dossier
model = joblib.load("credit_scoring_model.pkl")

# =========================================================
# SIDEBAR (BARRE LATÉRALE)
# =========================================================
# Zone informative pour guider l’utilisateur
st.sidebar.title("⚙️ Paramètres")
st.sidebar.info("Remplissez les informations client pour évaluer le risque.")

# =========================================================
# FORMULAIRE UTILISATEUR
# =========================================================
# Organisation en 3 colonnes pour une meilleure UX
col1, col2, col3 = st.columns([1,1,1])

# -------- COLONNE 1 : HISTORIQUE CLIENT --------
with col1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📊 Historique client")

    # Nombre d’incidents passés
    nb_incidents = st.number_input("Incidents de paiement", 0, 100, 0)

    # Nombre de rejets bancaires
    nb_rejets = st.number_input("Rejets de prélèvement", 0, 50, 0)

    # Historique de crédits
    nb_credits_passes = st.number_input("Crédits passés", 0, 20, 1)
    nb_credits_rembourses = st.number_input("Crédits remboursés", 0, 20, 1)

    st.markdown("</div>", unsafe_allow_html=True)

# -------- COLONNE 2 : COMPORTEMENT --------
with col2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("⏱️ Comportement")

    # Retard maximum observé
    jours_retard = st.number_input("Jours de retard max", 0, 365, 0)

    # Ratio d’endettement (niveau de charge financière)
    ratio_endettement = st.slider("Ratio d’endettement", 0.0, 5.0, 0.3)

    # Score interne calculé par la banque
    score_interne = st.slider("Score interne", 0, 1000, 650)

    # Existence d’un crédit en cours
    credit_en_cours = st.selectbox("Crédit en cours", ["Non", "Oui"])

    st.markdown("</div>", unsafe_allow_html=True)

# -------- COLONNE 3 : SITUATION FINANCIÈRE --------
with col3:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("💰 Situation financière")

    # Mensualité estimée
    mensualite = st.number_input("Mensualité (FCFA)", 0, 5_000_000, 100000)

    # Montant restant à rembourser
    montant_restant = st.number_input("Montant restant (FCFA)", 0, 50_000_000, 500000)

    st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# BOUTON DE PRÉDICTION
# =========================================================
st.markdown("###")

# Déclenche la prédiction au clic
if st.button("🚀 Lancer l'analyse", use_container_width=True):

    # =====================================================
    # PRÉPARATION DES DONNÉES
    # =====================================================
    # Conversion des inputs utilisateur en DataFrame
    input_data = pd.DataFrame([{
        "NB_INCIDENTS_PAIEMENT": nb_incidents,
        "JOURS_RETARD_MAX": jours_retard,
        "NB_REJETS_PRELEVEMENT": nb_rejets,
        "RATIO_ENDETTEMENT": ratio_endettement,
        "MENSUALITE_ESTIMEE_FCFA": mensualite,
        "MONTANT_RESTANT_DU_FCFA": montant_restant,
        "CREDIT_EN_COURS": 1 if credit_en_cours == "Oui" else 0,
        "SCORE_INTERNE_BANQUE": score_interne,
        "NB_CREDITS_PASSES": nb_credits_passes,
        "NB_CREDITS_REMBOURSES": nb_credits_rembourses
    }])

    # =====================================================
    # PRÉDICTION
    # =====================================================
    # Probabilité de défaut (classe 1)
    prob_default = model.predict_proba(input_data)[0][1]

    # Conversion en score sur 1000 (plus lisible métier)
    score = int((1 - prob_default) * 1000)

    # =====================================================
    # AFFICHAGE KPI
    # =====================================================
    # Indicateurs clés pour décision rapide
    k1, k2, k3 = st.columns(3)

    k1.metric("📉 Risque", f"{prob_default:.2%}")
    k2.metric("💯 Score", f"{score}/1000")
    k3.metric("📊 Statut", "Faible" if prob_default < 0.3 else "Élevé")

    # =====================================================
    # LOGIQUE MÉTIER (DÉCISION)
    # =====================================================
    # Règles simples basées sur la probabilité
    if prob_default < 0.3:
        decision = "✅ Crédit Accordé"
        style = "result-ok"
        explanation = "Client fiable avec faible probabilité de défaut."
    elif prob_default < 0.5:
        decision = "⚠️ Crédit Sous Surveillance"
        style = "result-ok"
        explanation = "Risque modéré. Vérification recommandée."
    else:
        decision = "❌ Crédit Refusé"
        style = "result-bad"
        explanation = "Risque élevé de défaut."

    # =====================================================
    # AFFICHAGE DU RÉSULTAT
    # =====================================================
    st.markdown(f"""
    <div class="card {style}">
        <h2>{decision}</h2>
        <p><b>Probabilité de défaut :</b> {prob_default:.2%}</p>
        <p><b>Score :</b> {score}/1000</p>
        <p>{explanation}</p>
    </div>
    """, unsafe_allow_html=True)

    # Barre de progression visuelle du score
    st.progress(score / 1000)