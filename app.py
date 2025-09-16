import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier

# --- Load and Preprocess Data (Adapted from your notebook) ---

@st.cache_data
def load_data():
    """
    Loads the dataset and performs initial preprocessing.
    Uses st.cache_data to cache the result and avoid reloading the data
    on every user interaction.
    """
    try:
        df = pd.read_csv('fetal_health.csv')
        df.columns = df.columns.str.strip()
        df.columns = df.columns.str.replace(' ', '_')
        return df
    except FileNotFoundError:
        st.error("Dataset 'fetal_health.csv' not found. Please make sure it's in the same directory.")
        return None

df = load_data()

# --- Model Training ---
if df is not None:
    # Separating features (X) and target (y)
    X = df.drop('fetal_health', axis=1)
    y = df['fetal_health']

    # Splitting the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scaling the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Handling imbalanced data with SMOTE
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

    # Training the RandomForestClassifier model
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train_smote, y_train_smote)

# --- Streamlit App Interface ---

st.title('Fetal Health Classification App')
st.markdown("""
This application predicts the fetal health status based on Cardiotocography (CTG) measurements.
A trained RandomForestClassifier model is used to classify the fetal health as:
1. Normal
2. Suspect
3. Pathological
""")

# Input form for user data
st.sidebar.header('Input Features')
if df is not None:
    input_data = {}
    for column in X.columns:
        # Use a descriptive label for each input field
        label = column.replace('_', ' ').title()
        # Use a slider for numerical input with min/max values from the dataset
        min_val = df[column].min()
        max_val = df[column].max()
        input_data[column] = st.sidebar.slider(label, min_val, max_val, float(df[column].median()))

    # Convert user input to a DataFrame
    input_df = pd.DataFrame([input_data])
    st.subheader('User Input Features')
    st.write(input_df)

    # Scale the user input data
    input_scaled = scaler.transform(input_df)

    # Make a prediction
    if st.sidebar.button('Predict'):
        prediction = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)

        # Display the result
        st.subheader('Prediction')
        fetal_health_map = {1.0: 'Normal', 2.0: 'Suspect', 3.0: 'Pathological'}
        predicted_class = fetal_health_map.get(prediction[0], 'Unknown')
        st.success(f'The predicted fetal health status is: **{predicted_class}**')

        # Display prediction probabilities
        st.subheader('Prediction Probability')
        proba_df = pd.DataFrame(prediction_proba, columns=['Normal', 'Suspect', 'Pathological'])
        st.write(proba_df)
else:
    st.error("Cannot proceed. Please ensure 'fetal_health.csv' is available.")