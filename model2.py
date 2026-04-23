import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
import joblib

# 1. Data Load
df = pd.read_csv('data.csv')

# FIX: Filter out 'No result' matches
df = df[df['winner'] != 'No result']
df = df.dropna(subset=['winner'])

# 2. Advanced Feature Engineering
df['current_score'] = df.groupby('match_id')['total_runs'].cumsum()
df['wickets_fallen'] = df.groupby('match_id')['is_wicket'].cumsum()

match_targets = df.groupby('match_id')['total_runs'].sum().reset_index()
match_targets.columns = ['match_id', 'target_score']
df = df.merge(match_targets, on='match_id')

df['runs_left'] = df['target_score'] - df['current_score']
df['balls_left'] = 120 - (df['over'] * 6)
df['wickets_remaining'] = 10 - df['wickets_fallen']
df['rrr'] = (df['runs_left'] * 6) / df['balls_left'].replace(0, 1)
df['crr'] = df['current_score'] / df['over'].replace(0, 0.1)

# 3. Encoding & Scaling
encoder = LabelEncoder()
# Dono teams aur winner ko combine karke fit karein taake koi label miss na ho
all_teams = pd.concat([df['batting_team'], df['bowling_team'], df['winner']]).unique()
encoder.fit(all_teams)

df['batting_team'] = encoder.transform(df['batting_team'])
df['bowling_team'] = encoder.transform(df['bowling_team'])
df['winner_encoded'] = encoder.transform(df['winner'])

# Result: Agar batting team hi winner hai to 1, warna 0
df['result'] = (df['batting_team'] == df['winner_encoded']).astype(int)

features = ['batting_team', 'bowling_team', 'runs_left', 'balls_left', 'wickets_remaining', 'rrr', 'crr']
X = df[features]
y = df['result']

scaler2 = MinMaxScaler()
X_scaled = scaler2.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 4. Deep Learning Model V2
model2 = Sequential([
    Dense(512, activation='relu', input_shape=(X_train.shape[1],)),
    BatchNormalization(),
    Dropout(0.2),
    Dense(216, activation='relu'),
    BatchNormalization(),
    Dense(1, activation='sigmoid')
])

model2.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 5. Training aur Saving
model2.fit(X_train, y_train, epochs=15, batch_size=64, validation_split=0.2)
model2.save('psl_winner_model2.h5')
joblib.dump(scaler2, 'scaler2.joblib')
joblib.dump(encoder, 'team_encoder.joblib')

print("Advanced Model (V2) Successfully Train ho gaya hai!")