"""
Local Vertex AI Simulator - Hybrid Multi-Model + Explainability + 30-feature validation

Assumptions made (based on your last message):
- Models were trained on a simulated Kaggle-like dataset with 50,000 rows and
  features: ['Time', 'V1', 'V2', ..., 'V28', 'Amount'] (30 features total).
- All models are saved together in a single file `fraud_detection_model.pkl` by default.

What this script does:
- Robustly loads models (joblib/pickle/cloudpickle fallback)
- Attempts to extract named models (keys like 'lr','rf','xgb','lgbm','catboost')
  or serves individual estimators as 'default'
- Exposes endpoints:
    GET  /health
    POST /predict?model=<name>  (or POST /predict/<name>)
    Convenience endpoints: /predict_lr, /predict_rf, /predict_xgb, /predict_lgbm, /predict_catboost
- Validates that each instance has exactly 30 features
- Supports SHAP and LIME explanations if installed (computed lazily)
- Logs requests to logs/predictions_log.csv with timestamp, model, prediction, explanations
- Protects endpoints with an API key via 'x-api-key' header

Usage:
1. Put this file in the same folder as `fraud_detection_model.pkl` (or set MODELS_PATH env var).
2. Run: python local_vertex_simulator_hybrid.py
3. Call endpoints as shown in the examples at the bottom.

"""

from flask import Flask, request, jsonify
import os, traceback, time, json, csv
import numpy as np

# Robust loader

#def robust_load_model(path):
#    last_exc = None
#    try:
#        import joblib
#        return joblib.load(path)
#    except Exception as e:
#        last_exc = e
#    try:
#        import pickle
#        with open(path, 'rb') as f:
#            return pickle.load(f)
#    except Exception as e:
#        last_exc = e
#    try:
#        import pickle
#        with open(path, 'rb') as f:
#            return pickle.load(f, encoding='latin1')
#    except Exception as e:
#        last_exc = e
#    try:
#        import cloudpickle
#        with open(path, 'rb') as f:
#            return cloudpickle.load(f)
#    except Exception as e:
#        last_exc = e
#    raise RuntimeError(f"All load attempts failed. Last error: {last_exc}")



def robust_load_model(path):
    """
    Attempts to load a model using joblib, pickle, or cloudpickle.
    Returns the loaded object or raises a RuntimeError.
    """
    import joblib, pickle, cloudpickle

    loaders = [
        ("joblib", lambda p: joblib.load(p)),
        ("pickle", lambda p: pickle.load(open(p, "rb"))),
        ("pickle-latin1", lambda p: pickle.load(open(p, "rb"), encoding="latin1")),
        ("cloudpickle", lambda p: cloudpickle.load(open(p, "rb"))),
    ]

    last_exc = None
    for name, loader in loaders:
        try:
            print(f"Trying {name} loader...")
            model = loader(path)
            print(f"✔ Loaded successfully using {name}")
            return model
        except Exception as e:
            print(f"✖ {name} loader failed: {e}")
            last_exc = e

    raise RuntimeError(f"All load attempts failed. Last error: {last_exc}")


def extract_models(obj):
    models = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if hasattr(v, 'predict'):
                models[str(k)] = v
        if models:
            return models
    if hasattr(obj, 'predict'):
        models['default'] = obj
        return models
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            if hasattr(v, 'predict'):
                models[f'model_{i}'] = v
        if models:
            return models
    try:
        ne = getattr(obj, 'named_estimators_', None)
        if isinstance(ne, dict):
            for k, v in ne.items():
                models[str(k)] = v
            if models:
                return models
    except Exception:
        pass
    try:
        ests = getattr(obj, 'estimators_', None)
        if isinstance(ests, (list, tuple)):
            for i, tup in enumerate(ests):
                if isinstance(tup, (list, tuple)) and len(tup) == 2:
                    name, est = tup
                    if hasattr(est, 'predict'):
                        models[str(name)] = est
                else:
                    if hasattr(tup, 'predict'):
                        models[f'estimator_{i}'] = tup
            if models:
                return models
    except Exception:
        pass
    return {}


# feature names: Time + V1..V28 + Amount == 30 features
FEATURE_NAMES = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
FEATURE_COUNT = len(FEATURE_NAMES)

app = Flask("local_vertex_simulator_hybrid")

MODEL_PATH = os.environ.get('MODEL_PATH', 'fraud_detection_model.pkl')
API_KEY = os.environ.get('API_KEY', 'demo-secret-key')
LOG_DIR = os.environ.get('LOG_DIR', 'logs')
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, 'predictions_log.csv')

# ensure log has header
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['timestamp','model','api_key_valid','features','prediction','probabilities','shap','lime','error'])

# Try to load
print(f"Loading models from {MODEL_PATH}...")
try:
    raw = robust_load_model(MODEL_PATH)
    MODELS = extract_models(raw)
    if not MODELS:
        if hasattr(raw, 'predict'):
            MODELS = {'default': raw}
        else:
            raise RuntimeError('Loaded object does not contain estimators')
    print('Available models:', list(MODELS.keys()))
except Exception as e:
    print('Model load failed:', e)
    traceback.print_exc()
    MODELS = {}

# Prepare explainability tools lazily
USE_SHAP = False
USE_LIME = False
SHAP_EXPLAINERS = {}
LIME_EXPLAINERS = {}
try:
    import shap
    USE_SHAP = True
except Exception:
    USE_SHAP = False
try:
    from lime import lime_tabular
    USE_LIME = True
except Exception:
    USE_LIME = False


def log_row(model_name, api_key_valid, features, prediction, probabilities, shap_vals, lime_vals, error=''):
    ts = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
    with open(LOG_FILE, 'a', newline='') as f:
        w = csv.writer(f)
        w.writerow([ts, model_name, api_key_valid, json.dumps(features), json.dumps(prediction), json.dumps(probabilities), json.dumps(shap_vals), json.dumps(lime_vals), error])


def prepare_instance(features):
    # accept list of length 30 or dict of feature->value
    if features is None:
        raise ValueError("Missing 'features' in request body")
    if isinstance(features, dict):
        # ensure keys match FEATURE_NAMES
        vals = [features.get(k, None) for k in FEATURE_NAMES]
        return np.array(vals).reshape(1, -1)
    if isinstance(features, list) or isinstance(features, tuple):
        if len(features) != FEATURE_COUNT:
            raise ValueError(f'Expected {FEATURE_COUNT} features; got {len(features)}')
        return np.array(features).reshape(1, -1)
    raise ValueError('features must be a list or dict')


@app.route('/')
def index():
    return 'Local Vertex AI Simulator (hybrid) running. Use POST /predict?model=<name> or /predict/<name>'


@app.route('/health')
def health():
    return jsonify({'status':'ok','models_loaded': list(MODELS.keys()), 'feature_count': FEATURE_COUNT})


@app.route('/predict', methods=['POST'])
@app.route('/predict/<model_name>', methods=['POST'])
def predict(model_name=None):
    # API key check
    provided = request.headers.get('x-api-key','')
    api_key_valid = (provided == API_KEY)
    if not api_key_valid:
        log_row(model_name or 'none', False, None, None, None, None, None, 'invalid_api_key')
        return jsonify({'error':'Invalid API key'}), 401

    try:
        payload = request.get_json(force=True)
    except Exception as e:
        return jsonify({'error':'Invalid JSON', 'message': str(e)}), 400

    # choose model
    chosen = model_name or payload.get('model') or request.args.get('model')
    if not chosen:
        # if only one model exists, choose it
        if len(MODELS) == 1:
            chosen = list(MODELS.keys())[0]
        else:
            return jsonify({'error':'No model specified. Available: ' + ','.join(MODELS.keys())}), 400
    if chosen not in MODELS:
        return jsonify({'error': f"Model '{chosen}' not found. Available: {list(MODELS.keys())}"}), 404

    estimator = MODELS[chosen]

    try:
        features = payload.get('features')
        X = prepare_instance(features)
        # predict
        preds = estimator.predict(X)
        preds_out = [int(p) if (hasattr(p,'__int__') and (isinstance(p,(np.integer,int)))) else (p.item() if hasattr(p,'item') else p) for p in np.array(preds).tolist()]
        result = {'predictions': preds_out}
        # probabilities
        probs = None
        if hasattr(estimator, 'predict_proba'):
            try:
                p = estimator.predict_proba(X)
                probs = [list(map(float, row)) for row in p]
                result['probabilities'] = probs
            except Exception:
                pass
        # SHAP
        shap_vals = None
        if USE_SHAP:
            try:
                if chosen not in SHAP_EXPLAINERS:
                    SHAP_EXPLAINERS[chosen] = shap.Explainer(estimator, feature_names=FEATURE_NAMES)
                expl = SHAP_EXPLAINERS[chosen]
                sv = expl(X)
                # try to extract values
                if hasattr(sv, 'values'):
                    shap_vals = sv.values.tolist()
                else:
                    shap_vals = np.array(sv).tolist()
                result['shap'] = shap_vals
            except Exception as e:
                shap_vals = None
        # LIME (tabular)
        lime_vals = None
        if USE_LIME:
            try:
                if chosen not in LIME_EXPLAINERS:
                    # need training data to instantiate properly; use zeros as fallback
                    LIME_EXPLAINERS[chosen] = lime_tabular.LimeTabularExplainer(np.zeros((1,FEATURE_COUNT)), feature_names=FEATURE_NAMES, discretize_continuous=True)
                expl = LIME_EXPLAINERS[chosen]
                exp = expl.explain_instance(X.flatten(), estimator.predict_proba if hasattr(estimator,'predict_proba') else estimator.predict)
                lime_vals = exp.as_list()
                result['lime'] = lime_vals
            except Exception:
                lime_vals = None

        # log
        log_row(chosen, True, features, preds_out, probs, shap_vals, lime_vals, '')
        return jsonify(result)
    except Exception as e:
        tb = traceback.format_exc()
        log_row(chosen if chosen else 'none', True, None, None, None, None, None, str(e)+"\n"+tb)
        return jsonify({'error': str(e), 'traceback': tb}), 500


# Convenience model-specific routes if named appropriately
for nice in ['lr','rf','xgb','lgbm','catboost']:
    def make_route(n):
        def inner():
            return predict(model_name=n)
        inner.__name__ = f'predict_{n}'
        app.add_url_rule(f'/predict_{n}', view_func=inner, methods=['POST'])
    make_route(nice)


if __name__ == '__main__':
    host = os.environ.get('HOST','127.0.0.1')
    port = int(os.environ.get('PORT', '8080'))
    print(f"Starting Local Vertex AI Simulator (hybrid) on http://{host}:{port}")
    print(f"Expecting {FEATURE_COUNT} features: {FEATURE_NAMES}")
    app.run(host=host, port=port, debug=False)


# ------------------
# Example client (curl/payload)
# ------------------
# JSON body with list of 30 features:
# {
#   "features": [0.0, -1.234, 0.45, ..., 123.45]
# }
# or named features:
# {
#   "features": {"Time":0.0, "V1":-1.234, ..., "Amount":123.45}
# }
# Example curl:
# curl -X POST 'http://127.0.0.1:8080/predict?model=lr' -H 'Content-Type: application/json' -H 'x-api-key: demo-secret-key' -d '{"features": [0, 0.1, ... 29 more values]}'
