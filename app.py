
from flask import Flask, render_template, request, redirect, url_for, flash
import pickle, json
import numpy as np
import os

app = Flask(__name__)
app.secret_key = "super-secret-key"  # Replace in production

# Load artifacts
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
with open(os.path.join(MODELS_DIR, "model.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(MODELS_DIR, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)
with open(os.path.join(MODELS_DIR, "feature_order.json"), "r") as f:
    FEATURE_ORDER = json.load(f)

@app.route("/", methods=["GET"])
def index():
    # Render form with all features + id (id shown but not used in prediction)
    return render_template("index.html", features=FEATURE_ORDER)

@app.route("/predict", methods=["POST"])
def predict():
    # Retrieve ID (for display only)
    patient_id = request.form.get("id", "").strip()
    # Build feature vector in correct order
    values = []
    missing = []
    for col in FEATURE_ORDER:
        raw = request.form.get(col, "").strip()
        if raw == "":
            missing.append(col)
            continue
        try:
            values.append(float(raw))
        except ValueError:
            flash(f"Invalid number for {col}. Please enter a valid numeric value.", "danger")
            return redirect(url_for("index"))
    if missing:
        flash("Please fill all the fields: " + ", ".join(missing), "warning")
        return redirect(url_for("index"))

    X = np.asarray(values, dtype=float).reshape(1, -1)
    Xs = scaler.transform(X)
    proba = float(model.predict_proba(Xs)[0, 1])  # probability of Malignant (1)
    pred = int(proba >= 0.5)
    label = "Cancerous (Malignant)" if pred == 1 else "Not Cancerous (Benign)"
    confidence = proba if pred == 1 else (1 - proba)

    return render_template(
        "result.html",
        patient_id=patient_id if patient_id else "—",
        label=label,
        probability=proba,
        confidence=confidence,
        inputs=dict((k, request.form.get(k, "")) for k in ["id"] + FEATURE_ORDER),
    )

if __name__ == "__main__":
    # For local dev
    app.run(host="0.0.0.0", port=5000, debug=True)
