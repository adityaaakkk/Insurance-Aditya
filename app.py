import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

st.set_page_config(page_title="Insurance Claim Analysis", layout="wide")

def clean_money(val):
    if isinstance(val, str):
        val = val.replace(',', '').replace('"', '').strip()
    try:
        return float(val)
    except:
        return np.nan

@st.cache_data
def load_and_prepare_data():
    df = pd.read_csv('data.csv')
    df['SUM_ASSURED'] = df['SUM_ASSURED'].apply(clean_money)
    df['PI_ANNUAL_INCOME'] = df['PI_ANNUAL_INCOME'].apply(clean_money)
    df['PI_AGE'] = pd.to_numeric(df['PI_AGE'], errors='coerce')
    df = df.drop(['POLICY_NO', 'PI_NAME'], axis=1, errors='ignore').dropna()
    return df

st.title("Insurance Claim Settlement Analytics Dashboard")
df = load_and_prepare_data()

# Diagnostics
st.subheader("Diagnostic Analysis: Zone vs. Status")
cross = pd.crosstab(df['ZONE'], df['POLICY_STATUS'])
st.dataframe(cross)

# Modeling
st.subheader("Predictive Modeling")
le = LabelEncoder()
X = df.drop('POLICY_STATUS', axis=1)
y = le.fit_transform(df['POLICY_STATUS'])
for col in X.select_dtypes(include=['object']).columns:
    X[col] = le.fit_transform(X[col])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model_name = st.selectbox("Select Model", ["Gradient Boosting", "Random Forest", "Decision Tree", "kNN"])
models = {
    "kNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier()
}
clf = models[model_name]
clf.fit(X_train, y_train)
preds = clf.predict(X_test)
st.metric("Accuracy", f"{accuracy_score(y_test, preds):.2%}")

fig, ax = plt.subplots()
sns.heatmap(confusion_matrix(y_test, preds), annot=True, fmt='d', cmap='Blues', ax=ax)
st.pyplot(fig)
