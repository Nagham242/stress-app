import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------
# CONFIG
# ----------------------------
st.set_page_config(page_title="Stress Check-in", page_icon="🫶", layout="centered")

FEATURES = [
    'Age', 'Gender', 'Current_status', 'Sleep_hours', 'Work_hours',
    'Hobby_hours', 'Commute_time', 'Number_of_tasks', 'Task_difficulty',
    'Work_under_pressure', 'Social_hours', 'Social_quality',
    'Home_environment', 'Stressful_event', 'Arguing/conflict with someone',
    'Academic/work failure or poor performance',
    'Transportation problem / car issue', 'Financial stress',
    'Health-related stress', 'Bad weather', 'Overthinking'
]

LABELS = ["Low", "Moderate", "High"]  # assumes model outputs 0/1/2

SUGGESTIONS = {
    "Low": [
        ("Maintain", "You seem steady. Keep your routine gentle and consistent."),
        ("Hydrate", "Drink a glass of water slowly and notice the sensation."),
        ("Stretch", "A 2-minute stretch can prevent tension from building up."),
        ("Gratitude", "Name 1 thing that went okay today."),
    ],
    "Moderate": [
        ("Breathe", "Try 3 slow breaths: inhale 4s, hold 2s, exhale 6s."),
        ("Disconnect", "Step away from screens for 5 minutes to reset."),
        ("Move gently", "A short walk can help clear your mind and reset."),
        ("Hydrate", "Water helps your body regulate stress responses."),
    ],
    "High": [
        ("Grounding", "5-4-3-2-1: 5 see, 4 feel, 3 hear, 2 smell, 1 taste."),
        ("Lower demand", "Pick ONE small next step only. Everything else can wait."),
        ("Reach out", "Message someone you trust: “Can you check in with me?”"),
        ("Breathing", "Box breathing: 4 in, 4 hold, 4 out, 4 hold (x4)."),
    ],
}

RESULT_COPY = {
    "Low": (
        "You’re showing a **low** stress signal right now.",
        "Keep doing what supports you. Small habits are powerful."
    ),
    "Moderate": (
        "It makes sense that you feel this way given the weight you’re carrying.",
        "This is a gentle signal to slow down. You’re doing the best you can."
    ),
    "High": (
        "Your responses suggest **high** stress right now.",
        "Be kind to yourself. If you can, reduce demands and seek support."
    )
}

# ----------------------------
# STYLES (pink cards)
# ----------------------------
st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(circle at 20% 0%, #fde7f2 0%, #f8d7ea 35%, #f5cce3 60%, #f3c5de 100%);
      }
      .brand { font-size: 42px; font-weight: 900; color: #4b1020; text-align:center; margin: 8px 0 6px; }
      .subtitle { text-align:center; color:#6b2a3a; opacity:.92; margin-bottom: 18px; }
      .card {
        background: rgba(255,255,255,0.78);
        border: 1px solid rgba(255,255,255,0.45);
        box-shadow: 0 10px 30px rgba(90, 10, 30, 0.12);
        border-radius: 22px;
        padding: 18px;
        margin: 14px 0;
        backdrop-filter: blur(7px);
      }
      .cardTitle { font-weight: 900; color:#4b1020; font-size: 19px; margin-bottom: 6px; }
      .muted { color:#6b2a3a; opacity:.9; font-size: 14px; }
      .bigButton > button {
        width: 100%;
        border-radius: 18px !important;
        padding: 14px 16px !important;
        font-size: 18px !important;
        font-weight: 900 !important;
        background: linear-gradient(90deg, #5b0d23 0%, #7e1b36 55%, #5b0d23 100%) !important;
        color: white !important;
        border: 0 !important;
        box-shadow: 0 10px 24px rgba(60, 0, 20, 0.25) !important;
      }
      .resultBadge { text-align:center; font-weight: 950; letter-spacing:.6px; font-size: 30px; color:#4b1020; }
      .resultNote { text-align:center; color:#6b2a3a; font-size: 13px; opacity:.9; line-height:1.4; }
      .pill {
        display:inline-block;
        padding: 7px 12px;
        border-radius: 999px;
        background: rgba(115, 25, 55, 0.08);
        border: 1px solid rgba(115, 25, 55, 0.18);
        margin: 4px 6px 0 0;
        color:#4b1020;
        font-weight: 700;
        font-size: 13px;
      }
      .stRadio > div { background: rgba(255,255,255,0.35); padding: 10px 12px; border-radius: 16px; }
      .stNumberInput input, .stSelectbox div, .stSlider > div { border-radius: 14px !important; }
    </style>
    """,
    unsafe_allow_html=True
)

def card_open(title, subtitle=None):
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown(f"<div class='cardTitle'>{title}</div>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<div class='muted'>{subtitle}</div>", unsafe_allow_html=True)

def card_close():
    st.markdown("</div>", unsafe_allow_html=True)

def load_artifacts():
    model = None
    scaler = None

    with st.sidebar:
        st.header("Model Artifacts")
        st.caption("Put mlp_model.pkl + scaler.pkl beside app.py or upload here.")
        up_model = st.file_uploader("Upload mlp_model.pkl", type=["pkl"])
        up_scaler = st.file_uploader("Upload scaler.pkl", type=["pkl"])

        if up_model is not None:
            model = joblib.load(up_model)
        if up_scaler is not None:
            scaler = joblib.load(up_scaler)

    if model is None and os.path.exists("mlp_model.pkl"):
        model = joblib.load("mlp_model.pkl")
    if scaler is None and os.path.exists("scaler.pkl"):
        scaler = joblib.load("scaler.pkl")

    return model, scaler

def init_state():
    if "page" not in st.session_state:
        st.session_state.page = "home"
    if "inputs" not in st.session_state:
        st.session_state.inputs = {}
    if "pred" not in st.session_state:
        st.session_state.pred = None
    if "proba" not in st.session_state:
        st.session_state.proba = None

def go(page):
    st.session_state.page = page
    st.rerun()

# ----------------------------
# CATEGORY ENCODING (update if your training differed)
# ----------------------------
AGE_MAP = {"<18": 0, "18-24": 1, "25-35": 2, "36+": 3}
GENDER_MAP = {"Male": 0, "Female": 1}
STATUS_MAP = {"Student": 0, "Employed": 1, "Both": 2, "Neither": 3}
DIFFICULTY_MAP = {"Easy": 0, "Moderate": 1, "Hard": 2}
PRESSURE_MAP = {"Not at all": 0, "Slightly overwhelmed": 1, "Yes, very overwhelmed": 2}
SOCIAL_QUALITY_MAP = {"Low (negative or draining)": 0, "Medium (neutral)": 1, "High (positive, supportive)": 2}
HOME_ENV_MAP = {"Dissatisfied": 0, "Satisfied": 1}
YESNO_MAP = {"No": 0, "Yes": 1}
OVERTHINK_MAP = {"Never": 0, "Rarely": 1, "Often": 2, "Almost always": 3}

EVENT_COLUMNS = [
    'Arguing/conflict with someone',
    'Academic/work failure or poor performance',
    'Transportation problem / car issue',
    'Financial stress',
    'Health-related stress',
    'Bad weather'
]

# ----------------------------
# APP
# ----------------------------
init_state()
model, scaler = load_artifacts()

# Back button top-left
if st.session_state.page != "home":
    top = st.columns([1, 6])
    if top[0].button("←"):
        go("home")

# HOME
if st.session_state.page == "home":
    card_open("STRESS LEVEL", "How are you feeling today?")
    st.markdown(
        "<div class='brand'>How are you feeling today?</div>",
        unsafe_allow_html=True
    )
    st.markdown(
        """
        <div class='subtitle'>
          Take a moment to pause. This short check-in is designed to help you understand your current stress levels
          and find gentle ways to cope.
          <br/><br/><b>No judgment, just support.</b> 💜
        </div>
        """,
        unsafe_allow_html=True
    )
    st.markdown("<div class='bigButton'>", unsafe_allow_html=True)
    if st.button("Start Check-in  →"):
        go("assessment")
    st.markdown("</div>", unsafe_allow_html=True)
    card_close()

# ASSESSMENT
elif st.session_state.page == "assessment":
    st.markdown("<div class='brand'>Weekly Check-in</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Your answers help us tailor your relaxation plan.</div>", unsafe_allow_html=True)

    if model is None or scaler is None:
        card_open("Missing artifacts")
        st.warning("Add **mlp_model.pkl** and **scaler.pkl** to the app folder (or upload in sidebar).")
        card_close()
        st.stop()

    # --- Profile
    card_open("Profile")
    age_choice = st.radio("Age Range", ["<18", "18-24", "25-35", "36+"], horizontal=True)
    gender_choice = st.radio("Gender", ["Male", "Female"], horizontal=True)
    status_choice = st.radio("Current Status", ["Student", "Employed", "Both", "Neither"])

    st.session_state.inputs["Age"] = AGE_MAP[age_choice]
    st.session_state.inputs["Gender"] = GENDER_MAP[gender_choice]
    st.session_state.inputs["Current_status"] = STATUS_MAP[status_choice]
    card_close()

    # --- Routine
    card_open("Routine")
    sleep = st.number_input("Sleep (hours last night)", min_value=0, max_value=24, value=7, step=1)
    work = st.number_input("Work/Study (hours today)", min_value=0, max_value=24, value=8, step=1)
    hobby = st.number_input("Hobbies (me-time hours)", min_value=0, max_value=24, value=1, step=1)

    commute_choice = st.radio("Commute today (mins)", [15, 45, 60, 150], horizontal=True)
    st.session_state.inputs["Sleep_hours"] = float(sleep)
    st.session_state.inputs["Work_hours"] = float(work)
    st.session_state.inputs["Hobby_hours"] = float(hobby)
    st.session_state.inputs["Commute_time"] = float(commute_choice)
    card_close()

    # --- Load & Pressure
    card_open("Load & Pressure")
    tasks = st.number_input("Tasks to complete", min_value=0, max_value=50, value=5, step=1)
    difficulty_choice = st.radio("Overall Task Difficulty", ["Easy", "Moderate", "Hard"], horizontal=True)
    pressure_choice = st.radio("Feeling under pressure?", ["Not at all", "Slightly overwhelmed", "Yes, very overwhelmed"], horizontal=True)

    st.session_state.inputs["Number_of_tasks"] = float(tasks)
    st.session_state.inputs["Task_difficulty"] = DIFFICULTY_MAP[difficulty_choice]
    st.session_state.inputs["Work_under_pressure"] = PRESSURE_MAP[pressure_choice]
    card_close()

    # --- Social & Home
    card_open("Social & Home")
    social_hours = st.number_input("Interaction (hours)", min_value=0, max_value=24, value=2, step=1)
    social_quality = st.radio(
        "Quality",
        ["Low (negative or draining)", "Medium (neutral)", "High (positive, supportive)"],
        horizontal=True
    )
    home_env = st.radio("Home Environment Satisfaction", ["Dissatisfied", "Satisfied"], horizontal=True)

    st.session_state.inputs["Social_hours"] = float(social_hours)
    st.session_state.inputs["Social_quality"] = SOCIAL_QUALITY_MAP[social_quality]
    st.session_state.inputs["Home_environment"] = HOME_ENV_MAP[home_env]
    card_close()

    # --- Mental State + Stressful event details
    card_open("Mental State")
    stressful_event = st.radio("Did you experience any challenging moments today?", ["Yes", "No"], horizontal=True)
    overthinking = st.radio("Overthinking frequency", ["Never", "Rarely", "Often", "Almost always"], horizontal=True)

    st.session_state.inputs["Stressful_event"] = YESNO_MAP[stressful_event]
    st.session_state.inputs["Overthinking"] = OVERTHINK_MAP[overthinking]

    # initialize event columns as 0
    for c in EVENT_COLUMNS:
        st.session_state.inputs[c] = 0.0

    if stressful_event == "Yes":
        st.markdown("<div class='muted'>Which type(s) of stressful event?</div>", unsafe_allow_html=True)
        cols = st.columns(2)
        selected = []
        for i, colname in enumerate(EVENT_COLUMNS):
            with cols[i % 2]:
                if st.checkbox(colname, value=False):
                    selected.append(colname)
        for s in selected:
            st.session_state.inputs[s] = 1.0
    card_close()

    # --- Predict button
    st.markdown("<div class='bigButton'>", unsafe_allow_html=True)
    if st.button("See My Results  →"):
        # Build row with EXACT feature order
        row = {f: float(st.session_state.inputs.get(f, 0.0)) for f in FEATURES}
        X = pd.DataFrame([row], columns=FEATURES)

        # Scale then predict
        X_scaled = scaler.transform(X.values)
        pred = int(model.predict(X_scaled)[0])
        st.session_state.pred = pred

        if hasattr(model, "predict_proba"):
            st.session_state.proba = model.predict_proba(X_scaled)[0]
        else:
            p = np.zeros(3, dtype=float)
            p[pred] = 1.0
            st.session_state.proba = p

        go("results")
    st.markdown("</div>", unsafe_allow_html=True)

# RESULTS
elif st.session_state.page == "results":
    if st.session_state.pred is None:
        go("assessment")

    pred_idx = st.session_state.pred
    proba = st.session_state.proba if st.session_state.proba is not None else np.array([0, 1, 0], dtype=float)

    # guard
    if pred_idx not in [0, 1, 2]:
        pred_idx = 1

    label = LABELS[pred_idx]

    # Result card
    card_open("RESULT")
    st.markdown(f"<div class='resultBadge'>{label}</div>", unsafe_allow_html=True)
    headline, sub = RESULT_COPY[label]
    st.markdown(f"<div class='resultNote'><b>{headline}</b><br/>{sub}</div>", unsafe_allow_html=True)
    card_close()

    # Confidence card
    card_open("Prediction Confidence")
    st.write(f"Low: {proba[0]*100:.1f}%")
    st.progress(float(proba[0]))
    st.write(f"Moderate: {proba[1]*100:.1f}%")
    st.progress(float(proba[1]))
    st.write(f"High: {proba[2]*100:.1f}%")
    st.progress(float(proba[2]))
    card_close()

    # Suggestions card
    card_open("Gentle Suggestions")
    sug = SUGGESTIONS[label]
    cols = st.columns(2)
    for i, (title, desc) in enumerate(sug[:4]):
        with cols[i % 2]:
            st.markdown(f"<div class='pill'>{title}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='muted' style='margin-top:6px; margin-bottom:14px;'>{desc}</div>",
                        unsafe_allow_html=True)
    card_close()

    st.markdown("<div class='bigButton'>", unsafe_allow_html=True)
    if st.button("Go Back to Homepage"):
        go("home")
    st.markdown("</div>", unsafe_allow_html=True)

    if st.button("Take assessment again"):
        go("assessment")