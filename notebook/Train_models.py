import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# Load data
matches = pd.read_csv("matches.csv")
deliveries = pd.read_csv("deliveries.csv")

# ===============================
# 1️⃣ TRAIN SCORE PREDICTION MODEL
# ===============================

# Example: total runs per match till a point
score_data = deliveries.groupby(['match_id', 'inning']).agg({
    'total_runs': 'sum'
}).reset_index()

# Merge with match info for features
merged = pd.merge(score_data, matches, left_on='match_id', right_on='id')

# Encode categorical columns
le = LabelEncoder()
for col in ['team1', 'team2', 'city']:
    merged[col] = le.fit_transform(merged[col].astype(str))

# Features & target
X = merged[['team1', 'team2', 'city', 'inning']]
y = merged['total_runs']

# Split and train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
regressor = RandomForestRegressor(n_estimators=100, random_state=42)
regressor.fit(X_train, y_train)

# ===============================
# 2️⃣ TRAIN WINNER PREDICTION MODEL
# ===============================

df = matches.dropna(subset=['winner'])
for col in ['team1', 'team2', 'toss_winner', 'toss_decision', 'city', 'winner']:
    df[col] = le.fit_transform(df[col].astype(str))

X = df[['team1', 'team2', 'toss_winner', 'toss_decision', 'city']]
y = df['winner']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
classifier = RandomForestClassifier(n_estimators=100, random_state=42)
classifier.fit(X_train, y_train)

# ===============================
# 3️⃣ SAVE MODELS TO MODELS/ FOLDER
# ===============================

os.makedirs("Models", exist_ok=True)
joblib.dump(regressor, "Models/score_regressor.joblib")
joblib.dump(classifier, "Models/winner_classifier.joblib")

print("✅ Models trained and saved successfully!")
