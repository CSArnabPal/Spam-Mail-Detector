import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# ---------------------------------------------------
# FRONTEND CONFIGURATION & UI DESIGN
# ---------------------------------------------------
st.set_page_config(page_title="AI Spam Detector", page_icon="✉️", layout="centered")

st.title("✉️ Smart Email & SMS Spam Detector")
st.write("This Machine Learning system analyzes text structure and vocabulary to classify messages as safe or suspicious.")
st.markdown("---")

# ---------------------------------------------------
# ML BACKEND: Loading, Training, and Evaluation
# ---------------------------------------------------
@st.cache_resource  # Keeps the model and scores cached in memory
def train_and_evaluate_model():
    # Load your local Kaggle dataset
    try:
        df = pd.read_csv("spam.csv", encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv("spam.csv", encoding="latin-1")
    
    df = df[['text', 'spam']]
    df.columns = ['message', 'label']
    df = df.dropna()
    
    X = df['message']
    y = df['label'].astype(int)
    
    # Train-test split (80% training, 20% validation testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature extraction
    vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)
    
    # Model Training
    model = MultinomialNB()
    model.fit(X_train_vectorized, y_train)
    
    # Calculate Test Accuracy
    predictions = model.predict(X_test_vectorized)
    acc = accuracy_score(y_test, predictions)
    
    return vectorizer, model, acc

# Run the backend execution engine
with st.spinner("Initializing AI Engine and testing accuracy scores..."):
    vectorizer, model, accuracy = train_and_evaluate_model()

# ---------------------------------------------------
# FRONTEND CONTROLS: User Interaction
# ---------------------------------------------------
st.subheader("Analyze a Message")
user_input = st.text_area("Paste or type the email/SMS content here:", placeholder="Type here...", height=150)

if st.button("Run Security Check", type="primary"):
    if user_input.strip() != "":
        transformed_input = vectorizer.transform([user_input])
        prediction = model.predict(transformed_input)
        
        if prediction[0] == 1:
            st.error("🚨 **System Alert: This message has been flagged as SPAM!**")
            st.warning("Reasoning: High frequency of commercial bait words or suspicious text patterns detected.")
        else:
            st.success("✅ **Verified: This looks like a safe, legitimate message (HAM).**")
            st.info("Reasoning: Normal vocabulary distribution matched standard communication benchmarks.")
    else:
        st.write("Please enter some text to test.")

# ---------------------------------------------------
# SYSTEM PERFORMANCE METRICS SECTION
# ---------------------------------------------------
st.markdown("---")
st.subheader("📊 System Performance Metrics")
st.write("These metrics are calculated mathematically by validating the model against a hidden 20% slice of your Kaggle dataset:")

# Display accuracy using Streamlit's built-in metric card component
st.metric(label="Model Accuracy Score", value=f"{accuracy * 100:.2f}%", delta="Optimal Performance")

st.caption("Developed using Python, Scikit-Learn, and Streamlit | Dataset source: Kaggle SMS Spam Collection")