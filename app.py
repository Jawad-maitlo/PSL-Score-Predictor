from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import joblib

app = Flask(__name__)

# # --- MODELS LOAD  ---
# # compile=False added to avoid deserialization errors with metrics like MSE/MAE
# model_v1 = tf.keras.models.load_model('psl_winner_model.h5', compile=False)
# scaler_v1 = joblib.load('scaler.joblib')
#
# model_v2 = tf.keras.models.load_model('psl_winner_model2.h5', compile=False)
# scaler_v2 = joblib.load('scaler2.joblib')
#
# model_v3 = tf.keras.models.load_model('psl_score_model3.h5', compile=False)
# scaler_v3 = joblib.load('scaler3.joblib')
#
# encoder = joblib.load('team_encoder.joblib')


# --- CUSTOM LAYER TO FIX VERSION MISMATCH ---
from tensorflow.keras.layers import InputLayer

class CustomInputLayer(InputLayer):
    def __init__(self, *args, **kwargs):
        # Render/Keras version mismatch fix: ignore unrecognized arguments
        kwargs.pop('optional', None)
        if 'batch_shape' in kwargs:
            kwargs['input_shape'] = kwargs.pop('batch_shape')[1:]
        super().__init__(*args, **kwargs)

# Custom objects dictionary for loading
custom_objects = {'InputLayer': CustomInputLayer}

# --- MODELS LOAD ---
try:
    # Model V1
    model_v1 = tf.keras.models.load_model('psl_winner_model.h5', custom_objects=custom_objects, compile=False)
    scaler_v1 = joblib.load('scaler.joblib')

    # Model V2
    model_v2 = tf.keras.models.load_model('psl_winner_model2.h5', custom_objects=custom_objects, compile=False)
    scaler_v2 = joblib.load('scaler2.joblib')

    # Model V3 (Score Predictor)
    model_v3 = tf.keras.models.load_model('psl_score_model3.h5', custom_objects=custom_objects, compile=False)
    scaler_v3 = joblib.load('scaler3.joblib')

    encoder = joblib.load('team_encoder.joblib')
    print("All models and scalers loaded successfully!")

except Exception as e:
    print(f"Error loading models: {e}")


@app.route('/')
def home():
    teams = sorted(list(encoder.classes_))
    return render_template('index.html', teams=teams)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form
        phase = data.get('phase')
        version = data.get('version')

        bat_t = data['batting_team']
        bow_t = data['bowling_team']
        score = float(data['current_score'])
        wickets = float(data['wickets'])
        overs = float(data['over'])

        # --- 1. LOGICAL VALIDATION (Wickets & Overs) ---
        if wickets > 10:
            return jsonify({'status': 'error', 'message': 'Wickets cannot exceed 10!'})
        if overs > 20:
            return jsonify({'status': 'error', 'message': 'Overs cannot exceed 20!'})

        # --- PHASE 1: 1st INNINGS (SCORE PREDICTION) ---
        if phase == '1st':
            input_data = np.array([[
                encoder.transform([bat_t])[0],
                encoder.transform([bow_t])[0],
                score,
                overs,
                wickets
            ]])
            # verbose=0 added to keep the terminal clean
            prediction = model_v3.predict(scaler_v3.transform(input_data), verbose=0)[0][0]

            return jsonify({
                'status': 'success',
                'type': 'score',
                'result': int(round(float(prediction))),
                'team': bat_t
            })

        # --- PHASE 2: 2nd INNINGS (WINNER PREDICTION) ---
        else:
            target = float(data['target_score'])

            # Additional validation for 2nd innings
            if score >= target:
                return jsonify(
                    {'status': 'success', 'type': 'winner', 'result': 100.0, 'team': bat_t, 'ver_name': 'Manual Logic'})

            if version == 'v2':
                # Advanced V2 Logic
                runs_left = target - score
                balls_left = 120 - (overs * 6)
                rrr = (runs_left * 6) / balls_left if balls_left > 0 else 0
                crr = score / overs if overs > 0 else 0

                input_data = np.array([[
                    encoder.transform([bat_t])[0],
                    encoder.transform([bow_t])[0],
                    runs_left,
                    balls_left,
                    10 - wickets,
                    rrr,
                    crr
                ]])
                prediction = model_v2.predict(scaler_v2.transform(input_data), verbose=0)[0][0]
            else:
                # Simple V1 Logic
                input_data = np.array([[
                    encoder.transform([bat_t])[0],
                    encoder.transform([bow_t])[0],
                    0,
                    score,
                    wickets,
                    overs
                ]])
                prediction = model_v1.predict(scaler_v1.transform(input_data), verbose=0)[0][0]

            return jsonify({
                'status': 'success',
                'type': 'winner',
                'result': round(float(prediction * 100), 2),
                'team': bat_t,
                'ver_name': "Advanced V2" if version == 'v2' else "Simple V1"
            })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})


if __name__ == '__main__':
    # Using debug=True for local development
    app.run(debug=True)