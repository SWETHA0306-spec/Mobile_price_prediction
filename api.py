"""
api.py - Minimal HTTP API for mobile price prediction

Run locally:
    python api.py

Endpoints:
    GET  /health   - returns service status
    GET  /schema   - returns required input fields
    POST /predict  - accepts JSON data and returns price predictions
"""

import json
import os
import pickle
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd

from preprocess import BINARY_COLS, engineer_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

MODEL_PATH = os.path.join(MODELS_DIR, 'best_model.pkl')
TRAIN_PATH = os.path.join(DATA_DIR, 'train.csv')

PRICE_LABELS = {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Very High'}
HTTP_HOST = '0.0.0.0'
HTTP_PORT = 8000


def load_model_bundle():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}. Run train.py first.")

    with open(MODEL_PATH, 'rb') as f:
        bundle = pickle.load(f)

    return bundle


def load_scaling_stats():
    if not os.path.exists(TRAIN_PATH):
        raise FileNotFoundError(f"Training data not found: {TRAIN_PATH}. Run preprocess.py first.")

    train_raw = pd.read_csv(TRAIN_PATH).drop(columns=['Price_Range'], errors='ignore')
    train_featured = engineer_features(train_raw)

    numeric_features = [col for col in train_featured.columns if col not in BINARY_COLS]
    scaling_stats = {
        col: (train_featured[col].mean(), train_featured[col].std())
        for col in numeric_features
    }

    return {
        'raw_features': list(train_raw.columns),
        'all_features': list(train_featured.columns),
        'scaling_stats': scaling_stats,
        'train_featured': train_featured,
    }


def normalize_value(value):
    if isinstance(value, bool):
        return int(value)
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        value = value.strip()
        if value == '':
            return 0
        try:
            return float(value)
        except ValueError:
            return 0
    return 0


class PredictionHandler(BaseHTTPRequestHandler):
    model_bundle = load_model_bundle()
    model = model_bundle['model']
    model_name = model_bundle.get('name', 'unknown')
    model_features = model_bundle['features']
    scaling_data = load_scaling_stats()
    raw_features = scaling_data['raw_features']
    scaling_stats = scaling_data['scaling_stats']
    train_featured_cols = scaling_data['all_features']

    def _set_headers(self, status=200):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def _send_json(self, payload, status=200):
        self._set_headers(status)
        self.wfile.write(json.dumps(payload, indent=2).encode('utf-8'))

    def do_OPTIONS(self):
        self._set_headers(200)

    def do_GET(self):
        path = self.path.split('?', 1)[0]

        if path == '/health':
            payload = {
                'status': 'ok',
                'model': self.model_name,
                'features': len(self.model_features),
            }
            return self._send_json(payload)

        if path == '/schema':
            payload = {
                'description': 'Raw feature schema for mobile price prediction.',
                'raw_features': self.raw_features,
                'binary_features': [f for f in self.raw_features if f in BINARY_COLS],
                'numeric_features': [f for f in self.raw_features if f not in BINARY_COLS],
                'required_method': 'POST /predict with JSON body',
            }
            return self._send_json(payload)

        self._send_json({'error': 'Not found'}, status=404)

    def do_POST(self):
        path = self.path.split('?', 1)[0]

        if path != '/predict':
            return self._send_json({'error': 'Not found'}, status=404)

        content_length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_length).decode('utf-8')

        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return self._send_json({'error': 'Invalid JSON body'}, status=400)

        if isinstance(payload, dict):
            raw_inputs = [payload]
        elif isinstance(payload, list):
            raw_inputs = payload
        else:
            return self._send_json({'error': 'Request body must be a JSON object or array'}, status=400)

        predictions = []
        examples = []

        for raw_input in raw_inputs:
            if not isinstance(raw_input, dict):
                return self._send_json({'error': 'Each input must be a JSON object'}, status=400)

            example = {key: normalize_value(raw_input.get(key)) for key in self.raw_features}
            examples.append(example)

        try:
            input_df = pd.DataFrame(examples)
            input_df = engineer_features(input_df)

            for col in self.train_featured_cols:
                if col not in input_df.columns:
                    input_df[col] = 0

            for col, (mean, std) in self.scaling_stats.items():
                if col in input_df.columns:
                    if std != 0:
                        input_df[col] = (input_df[col] - mean) / std

            input_df = input_df.reindex(columns=self.model_features, fill_value=0)

            preds = self.model.predict(input_df)

            if hasattr(self.model, 'predict_proba'):
                probs = self.model.predict_proba(input_df)
                confidences = np.max(probs, axis=1)
            else:
                probs = None
                confidences = np.ones(len(preds), dtype=float)

            for idx, pred in enumerate(preds):
                item = {
                    'prediction': int(pred),
                    'label': PRICE_LABELS.get(int(pred), str(pred)),
                    'confidence': float(round(confidences[idx], 4)),
                }
                if probs is not None:
                    item['probabilities'] = {
                        PRICE_LABELS[i]: float(round(probs[idx, i], 4))
                        for i in range(probs.shape[1])
                    }
                predictions.append(item)

            response = predictions[0] if len(predictions) == 1 else predictions
            return self._send_json({'model': self.model_name, 'predictions': response})

        except Exception as exc:
            return self._send_json({'error': str(exc)}, status=500)


def run_server(host=HTTP_HOST, port=HTTP_PORT):
    server_address = (host, port)
    httpd = HTTPServer(server_address, PredictionHandler)
    print(f"Serving HTTP API on http://{host}:{port}")
    print("Endpoints: /health, /schema, /predict")
    httpd.serve_forever()


if __name__ == '__main__':
    run_server()
