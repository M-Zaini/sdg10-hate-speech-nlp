import streamlit as st
import joblib
from preprocess import clean_text

st.set_page_config(page_title="Hate Speech Detector", page_icon="🛡️")

LABELS = {0: "Hate speech", 1: "Offensive language", 2: "Neither"}
ICONS = {0: "🚨", 1: "⚠️", 2: "✅"}


@st.cache_resource
def load_artifacts():
    model = joblib.load("models/hate_speech_model.pkl")
    vectoriser = joblib.load("models/tfidf_vectoriser.pkl")
    return model, vectoriser


model, vectoriser = load_artifacts()

st.title("🛡️ Hate Speech & Offensive Language Detector")
st.markdown("**Selected SDG:** SDG 10 - Reduced Inequalities (also supports SDG 16)")
st.write(
    "Online hate speech targets people because of their race, religion, gender or other identity, "
    "deepening social inequality. This tool classifies a short English text (e.g. a tweet) as "
    "**hate speech**, **offensive language** or **neither**, to help moderators flag harmful content."
)

with st.expander("How to use", expanded=True):
    st.markdown(
        "1. Type or paste an English text into the box below.\n"
        "2. Click **Analyse Text**.\n"
        "3. Read the predicted class and the model's confidence."
    )

text = st.text_area("Enter text to analyse:", height=150, placeholder="Type or paste text here...")

if st.button("Analyse Text"):
    if not text.strip():
        st.warning("Please enter some text before clicking Analyse.")
    else:
        cleaned = clean_text(text)
        if not cleaned:
            st.warning("The text has no usable words after preprocessing. Please try a longer text.")
        else:
            features = vectoriser.transform([cleaned])
            pred = int(model.predict(features)[0])
            proba = model.predict_proba(features)[0]
            msg = f"{ICONS[pred]} Predicted class: **{LABELS[pred]}**"
            (st.error if pred == 0 else st.warning if pred == 1 else st.success)(msg)
            st.caption(f"Confidence: {proba[list(model.classes_).index(pred)]:.1%}")
            st.bar_chart({LABELS[c]: float(p) for c, p in zip(model.classes_, proba)})
            with st.expander("Preprocessed text"):
                st.code(cleaned)

st.divider()
st.caption(
    "Limitations: trained on English tweets (Davidson et al., 2017); may misclassify sarcasm, slang, "
    "reclaimed words and context. Use as decision support, not as the sole basis for moderation."
)
