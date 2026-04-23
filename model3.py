import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import joblib

# 1. Data Load
df = pd.read_csv('data.csv')

# 2. Filter 1st Innings Only
# Humein sirf 1st innings ka data chahiye final score predict karne ke liye
df = df[df['inning'] == 1]

# 3. Feature Engineering
df['current_score'] = df.groupby('match_id')['total_runs'].cumsum()
df['wickets_fallen'] = df.groupby('match_id')['is_wicket'].cumsum()
match_totals = df.groupby('match_id')['total_runs'].sum().reset_index()
match_totals.columns = ['match_id', 'final_score']
df = df.merge(match_totals, on='match_id')

# Features for Score Prediction
features = ['batting_team', 'bowling_team', 'current_score', 'over', 'wickets_fallen']
X = df[features]
y = df['final_score']

# Encoding
encoder = LabelEncoder()
all_teams = pd.concat([df['batting_team'], df['bowling_team']]).unique()
encoder.fit(all_teams)
X['batting_team'] = encoder.transform(X['batting_team'])
X['bowling_team'] = encoder.transform(X['bowling_team'])

# Scaling
scaler3 = MinMaxScaler()
X_scaled = scaler3.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 4. Regression Model Architecture
model3 = Sequential([
    Dense(256, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(1, activation='linear') # Linear for regression
])

model3.compile(optimizer='adam', loss='mse', metrics=['mae'])

# 5. Train & Save
model3.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2)
model3.save('psl_score_model3.h5')
joblib.dump(scaler3, 'scaler3.joblib')
print("Model 3 (Score Predictor) Saved!")