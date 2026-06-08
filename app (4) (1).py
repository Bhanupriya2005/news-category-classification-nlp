from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

# Load trained model and vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")

    if not text.strip():
        return jsonify({"error": "Empty text"}), 400

    vec = vectorizer.transform([text])
    pred_class = model.predict(vec)[0]
    probas = model.predict_proba(vec)[0]
    classes = model.classes_

    # Top features
    class_idx = list(classes).index(pred_class)
    coef = model.coef_[class_idx]
    feature_names = np.array(vectorizer.get_feature_names_out())
    _, col_indices = vec.nonzero()
    word_scores = [(feature_names[i], float(coef[i])) for i in col_indices]
    word_scores.sort(key=lambda x: x[1], reverse=True)
    top_features = [w for w, s in word_scores[:8] if s > 0]

    return jsonify({
        "category": pred_class,
        "confidence": round(float(probas.max()) * 100, 1),
        "scores": {cls: round(float(p) * 100, 1) for cls, p in zip(classes, probas)},
        "top_features": top_features
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)