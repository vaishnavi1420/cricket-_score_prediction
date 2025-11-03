import pandas as pd
import numpy as np
import streamlit as st
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os

# ===============================
# LOAD DATA
# ===============================
@st.cache_data
def load_data():
    matches = pd.read_csv("matches.csv")
    deliveries = pd.read_csv("deliveries.csv")
    return matches, deliveries

matches, deliveries = load_data()

# ===============================
# SCORE PREDICTION MODEL (REGRESSOR)
# ===============================
def train_score_model():
    df = deliveries.copy()
    df = df.merge(matches[['id', 'venue', 'city']], left_on='match_id', right_on='id', how='left')

    df['over'] = df['over'].astype(int)
    innings_df = (
        df.groupby(['match_id', 'inning', 'batting_team', 'bowling_team', 'venue', 'city', 'over'])
        .agg({'total_runs': 'sum', 'is_wicket': 'sum'})
        .reset_index()
    )

    innings_df['cum_runs'] = innings_df.groupby(['match_id', 'inning'])['total_runs'].cumsum()
    innings_df['cum_wkts'] = innings_df.groupby(['match_id', 'inning'])['is_wicket'].cumsum()

    final_scores = (
        innings_df.groupby(['match_id', 'inning'])['cum_runs'].max().reset_index(name='final_score')
    )

    merged = innings_df.merge(final_scores, on=['match_id', 'inning'])
    X = merged[['batting_team', 'bowling_team', 'city', 'over', 'cum_runs', 'cum_wkts']]
    y = merged['final_score']

    cat_features = ['batting_team', 'bowling_team', 'city']
    numeric_features = ['over', 'cum_runs', 'cum_wkts']

    preprocessor = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
    ], remainder='passthrough')

    model = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/score_regressor.joblib')
    st.success("✅ Score Prediction Model Trained & Saved Successfully!")

# ===============================
# WINNER PREDICTION MODEL
# ===============================
def train_winner_model():
    data = matches.copy()
    data = data.dropna(subset=['winner'])
    data['winner'] = data['winner'].astype(str)

    X = data[['team1', 'team2', 'toss_winner', 'toss_decision', 'city']]
    y = data['winner']

    cat_cols = ['team1', 'team2', 'toss_winner', 'toss_decision', 'city']

    preprocessor = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ])

    model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/winner_classifier.joblib')
    st.success("✅ Winner Prediction Model Trained & Saved Successfully!")

# ===============================
# STREAMLIT UI
# ===============================
st.set_page_config(page_title="🏏 Cricket Prediction App", layout="wide")

st.title("🏏 Cricket Score & Winner Prediction App")

tab1, tab2, tab3 = st.tabs(["🔧 Train Models", "📈 Score Prediction", "🏆 Winner Prediction"])

# ===============================
# TAB 1 - TRAINING
# ===============================
with tab1:
    st.header("Train Models")
    if st.button("Train Score Prediction Model"):
        train_score_model()
    if st.button("Train Winner Prediction Model"):
        train_winner_model()

# ===============================
# TAB 2 - SCORE PREDICTION
# ===============================
with tab2:
    st.header("Predict Final Score")

    regressor_path = "models/score_regressor.joblib"
    if os.path.exists(regressor_path):
        model = joblib.load(regressor_path)

        batting_team = st.selectbox("Batting Team", deliveries["batting_team"].unique())
        bowling_team = st.selectbox("Bowling Team", deliveries["bowling_team"].unique())
        city = st.selectbox("City", matches["city"].dropna().unique())
        over = st.slider("Current Over", 1, 20, 10)
        cum_runs = st.number_input("Runs Scored So Far", 0, 250, 80)
        cum_wkts = st.number_input("Wickets Fallen", 0, 10, 2)

        if st.button("Predict Final Score"):
            input_data = pd.DataFrame({
                'batting_team': [batting_team],
                'bowling_team': [bowling_team],
                'city': [city],
                'over': [over],
                'cum_runs': [cum_runs],
                'cum_wkts': [cum_wkts]
            })

            pred = model.predict(input_data)[0]
            st.success(f"🏏 Predicted Final Score: {pred:.0f} Runs")
    else:
        st.warning("⚠️ Please train the Score Prediction Model first!")

# ===============================
# TAB 3 - WINNER PREDICTION
# ===============================
with tab3:
    st.header("Predict Match Winner")

    winner_model_path = "models/winner_classifier.joblib"
    if os.path.exists(winner_model_path):
        model = joblib.load(winner_model_path)

        team1 = st.selectbox("Team 1", matches["team1"].unique())
        team2 = st.selectbox("Team 2", matches["team2"].unique())
        toss_winner = st.selectbox("Toss Winner", [team1, team2])
        toss_decision = st.selectbox("Toss Decision", ["bat", "field"])
        city = st.selectbox("Match City", matches["city"].dropna().unique())

        if st.button("Predict Winner"):
            input_df = pd.DataFrame({
                'team1': [team1],
                'team2': [team2],
                'toss_winner': [toss_winner],
                'toss_decision': [toss_decision],
                'city': [city]
            })

            pred = model.predict(input_df)[0]
            st.success(f"🏆 Predicted Winner: {pred}")
    else:
        st.warning("⚠️ Please train the Winner Prediction Model first!")
