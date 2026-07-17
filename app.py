from flask import Flask, render_template, request, jsonify
import os
import tempfile
from prediction import load_model, predict_disease

app = Flask(__name__)
model = None

def get_model():
    """Lazy load the model"""
    global model
    if model is None:
        model = load_model()
    return model

@app.route("/")
def index():
    """Render the main page"""
    samples = [f for f in os.listdir("static/samples") if f.endswith(('.jpg', '.jpeg', '.png'))]
    return render_template("index.html", samples=samples)

@app.route("/predict", methods=["POST"])
def predict():
    """Handle image upload and return prediction"""
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No image selected"}), 400
    
    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name
    
    try:
        m = get_model()
        result = predict_disease(tmp_path, m)
        return jsonify(result)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503
    finally:
        os.unlink(tmp_path)

@app.route("/predict-sample", methods=["POST"])
def predict_sample():
    """Handle sample image prediction"""
    data = request.get_json()
    sample_name = data.get("sample")
    
    if not sample_name:
        return jsonify({"error": "No sample specified"}), 400
    
    sample_path = os.path.join("static", "samples", sample_name)
    if not os.path.exists(sample_path):
        return jsonify({"error": "Sample not found"}), 404
    
    try:
        m = get_model()
        result = predict_disease(sample_path, m)
        return jsonify(result)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
