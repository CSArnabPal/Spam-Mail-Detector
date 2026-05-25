# ✉️ Smart Email & SMS Spam Detector

A complete, end-to-end Machine Learning web application that automatically classifies text messages as **Ham (Legitimate)** or **Spam**. Built using Python, Scikit-Learn, and Streamlit, this project trains a model from scratch using a comprehensive Kaggle spam communication dataset.

## 🚀 Live Demonstration
Access the fully deployed, interactive web application here: 
👉 **[https://spam-mail-detector-ap.streamlit.app/]**

---

## 📊 System Architecture & Workflow

The application is structured into three clean modular layers:
1. **Data Layer:** Ingests raw communications from a Kaggle CSV dataset structured with text content and target classifications.
2. **Processing & Engine Layer:** Standardizes data vocabulary and transforms raw string values into numerical weighting features using **TF-IDF Vectorization**. Classification state spaces are calculated using the **Multinomial Naive Bayes** probabilistic algorithm.
3. **Presentation Layer:** A responsive web dashboard created with **Streamlit** that takes live text inputs, pipes them through the inference model, and renders instant security compliance alerts.

---

## 🛠️ Tech Stack & Key Libraries
* **Language:** Python
* **Machine Learning Framework:** Scikit-Learn (Inference, Vectorization, Validation Evaluation)
* **Data Processing:** Pandas
* **UI Hosting Pipeline:** Streamlit Cloud Framework

---

## 📈 Model Performance Metrics

The predictive engine evaluates itself by running an automated **Train-Test Split** validation routine, isolating 20% of the Kaggle data as an unseen testing matrix:

* **Overall Evaluation Accuracy:** `89.27%`
* **Core Algorithm:** Multinomial Naive Bayes ($MultinomialNB$)
* **Feature Weights:** Term Frequency-Inverse Document Frequency ($TF-IDF$)

---

## 💻 Local Installation & Setup

If you want to run this project workspace locally on your system, follow these steps:

### 1. Clone the Workspace
```bash
git clone [https://github.com/YOUR_USERNAME/Spam-Mail-Detector.git](https://github.com/YOUR_USERNAME/Spam-Mail-Detector.git)
cd Spam-Mail-Detector
