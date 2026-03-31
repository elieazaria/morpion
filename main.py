import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__, static_folder='.')
CORS(app)

# Utilisation de os.path pour éviter les erreurs de dossier sur le serveur
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_WINS_PATH = os.path.join(BASE_DIR, 'ressources', 'model_xwins.pkl')
MODEL_DRAW_PATH = os.path.join(BASE_DIR, 'ressources', 'model_draw.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'ressources', 'scaler.pkl')

# Chargement
model_wins = joblib.load(MODEL_WINS_PATH)
model_draw = joblib.load(MODEL_DRAW_PATH)
scaler = joblib.load(SCALER_PATH)

@app.route('/')
def index():
    # Sert le fichier game.html situé à la racine
    return send_from_directory('.', 'game.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    board = np.array(data['board']).reshape(1, -1)
    features_scaled = scaler.transform(board)
    
    prob_win = model_wins.predict_proba(features_scaled)[0][1]
    prob_draw = model_draw.predict_proba(features_scaled)[0][1]
    
    return jsonify({
        'prob_win': float(prob_win),
        'prob_draw': float(prob_draw)
    })

if __name__ == '__main__':
    # Ce bloc n'est utilisé que pour le test local, Gunicorn l'ignore en ligne
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)