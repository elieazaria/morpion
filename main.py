from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import os

app = Flask(__name__)
# CORS est indispensable pour que le navigateur (JS) puisse interroger le serveur Python
CORS(app)

# 1. Chargement des modèles et du scaler
# On définit les chemins vers le dossier ressources
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCALER_PATH = os.path.join(BASE_DIR, 'ressources', 'scaler.pkl')
MODEL_WINS_PATH = os.path.join(BASE_DIR, 'ressources', 'model_xwins.pkl')
MODEL_DRAW_PATH = os.path.join(BASE_DIR, 'ressources', 'model_draw.pkl')

def load_models():
    try:
        scaler = pickle.load(open(SCALER_PATH, 'rb'))
        model_wins = pickle.load(open(MODEL_WINS_PATH, 'rb'))
        model_draw = pickle.load(open(MODEL_DRAW_PATH, 'rb'))
        print("✅ Modèles et Scaler chargés avec succès !")
        return scaler, model_wins, model_draw
    except Exception as e:
        print(f"❌ Erreur lors du chargement : {e}")
        return None, None, None

scaler, model_wins, model_draw = load_models()

@app.route('/predict', methods=['POST'])
def predict():
    """
    Reçoit l'état du plateau (18 features) et renvoie les probabilités
    """
    if not scaler:
        return jsonify({'error': 'Modèles non chargés'}), 500

    try:
        # Récupération des données envoyées par game.html
        data = request.json.get('board')
        
        # Transformation en tableau numpy et redimensionnement (1, 18)
        features = np.array(data).reshape(1, -1)
        
        # 2. Normalisation avec le scaler entraîné
        features_scaled = scaler.transform(features)
        
        # 3. Inférence (Prédiction)
        # predict_proba renvoie [proba_0, proba_1], on prend l'indice [1] pour la proba positive
        prob_win = model_wins.predict_proba(features_scaled)[0][1]
        prob_draw = model_draw.predict_proba(features_scaled)[0][1]
        
        return jsonify({
            'prob_win': float(prob_win),
            'prob_draw': float(prob_draw),
            'status': 'success'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/', methods=['GET'])
def home():
    return "Serveur IA Morpion actif sur le port 5000"

if __name__ == '__main__':
    # Lancement du serveur sur le port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)