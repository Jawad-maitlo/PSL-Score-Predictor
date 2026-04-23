import joblib  # Isay top par import kar lein
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# 1. Data Load karein
df = pd.read_csv('data.csv')

# 2. Feature Engineering [cite: 41, 66]
# Hum match ki state (current runs, wickets) nikalenge
df['current_score'] = df.groupby('match_id')['total_runs'].cumsum()
df['wickets_fallen'] = df.groupby('match_id')['is_wicket'].cumsum()

# 3. Label Encoding (Categorical data ko numbers mein badalna) [cite: 68, 70]
encoder = LabelEncoder()
df['batting_team'] = encoder.fit_transform(df['batting_team'])
df['bowling_team'] = encoder.fit_transform(df['bowling_team'])
df['venue'] = encoder.fit_transform(df['venue'])
df['winner'] = encoder.fit_transform(df['winner'])

# 4. Feature Selection [cite: 75, 77]
features = ['batting_team', 'bowling_team', 'venue', 'current_score', 'wickets_fallen', 'over']
X = df[features]
y = df['winner']

# 5. Normalization (Data ko 0 aur 1 ke darmiyan lana) [cite: 81, 83]
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# 6. Train-Test Split (70% training, 30% testing) [cite: 156]
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

print("Data Preprocessing Complete! Model training ke liye tayyar hai.")


# 7. Target Variable (Winner Prediction ke liye)
# Hum check karenge ke batting karne wali team jeeti ya nahi
# 1 ka matlab batting team win, 0 ka matlab loss
df['result'] = (df['batting_team'] == df['winner']).astype(int)
y = df['result']

# 8. Train-Test Split (Data ko training aur testing mein baantna)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# 9. Deep Learning Model Architecture (As per Presentation)
model = Sequential([
    # Hidden Layer 1: 512 Neurons with ReLU [cite: 113, 114]
    Dense(512, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.2),  # Overfitting se bachne ke liye

    # Hidden Layer 2: 216 Neurons with ReLU [cite: 117, 118]
    Dense(216, activation='relu'),
    Dropout(0.2),

    # Output Layer: 1 Neuron with Sigmoid for Winning Probability [cite: 120]
    Dense(1, activation='sigmoid')
])

# 10. Model Compile
# Hum Binary Crossentropy use karenge kyunke winner prediction (Yes/No) task hai
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# 11. Training Process (Epochs=10, Batch Size=64 as per PPT) [cite: 152, 154]
print("Deep Learning Model training shuru ho rahi hai...")
model.fit(X_train, y_train,
          epochs=10,
          batch_size=64,
          validation_split=0.3)

# 12. Model aur Files Save Karein (Taake App mein use ho saken)
model.save('psl_winner_model.h5')
joblib.dump(encoder, 'team_encoder.joblib')  # Team names ke liye
joblib.dump(scaler, 'scaler.joblib')  # Data scaling ke liye

print("Mubarak ho! Model train ho kar 'psl_winner_model.h5' ke naam se save ho gaya hai.")