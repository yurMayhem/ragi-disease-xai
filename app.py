import base64, io, json, os
import cv2, numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image
from common import *

app = Flask(__name__)
DEMO = not os.path.exists(MODEL_PATH)
CLASSES = json.load(open(CLASSES_PATH)) if os.path.exists(CLASSES_PATH) else DEFAULT_CLASSES
model = keras.models.load_model(MODEL_PATH) if not DEMO else build_model(len(CLASSES))

# Reference text for the info panel. Have an agriculture officer verify before final submission.
INFO = {
 "Healthy": {"symptoms": "Uniform green, narrow leaf blades with no lesions or discolouration.",
             "cause": "No disease detected.",
             "treatment": "Keep up good practice: balanced fertiliser, proper spacing, and regular scouting."},
 "Blast": {"symptoms": "Spindle-shaped spots with grey centres and brown margins on leaves; can spread to the neck and fingers of the ear.",
           "cause": "Fungus Magnaporthe grisea (Pyricularia grisea), favoured by humid weather and heavy nitrogen use.",
           "treatment": "Use resistant varieties and treated seed, avoid excess nitrogen, and consult a local agriculture officer about a suitable fungicide."},
 "Brown Spot": {"symptoms": "Small oval brown spots, often with a yellow halo, that merge into larger patches.",
                "cause": "Fungal leaf-spot pathogen (Helminthosporium group), more common in nutrient-poor soil and humid conditions.",
                "treatment": "Use clean seed, improve soil fertility, remove infected residue, and ask an agriculture officer about fungicide."},
 "Leaf Blight": {"symptoms": "Elongated tan to brown streaks that dry out and kill large parts of the leaf.",
                 "cause": "Fungal infection that spreads in warm, wet conditions and through infected crop residue.",
                 "treatment": "Rotate crops, remove infected residue, avoid dense planting, and follow local fungicide advice."},
}

@app.route("/")
def index():
    return render_template("index.html", demo=DEMO, classes=CLASSES)

@app.route("/api/predict", methods=["POST"])
def predict():
    f = request.files.get("image")
    if not f: return jsonify(error="No image received."), 400
    try: img = Image.open(f.stream).convert("RGB")
    except Exception: return jsonify(error="That file isn't a readable image."), 400
    rgb = np.array(img.resize((IMG, IMG)))
    x = preprocess(rgb[None])
    probs = model.predict(x, verbose=0)[0]
    k = int(probs.argmax())
    cam = cv2.resize(gradcam(model, x, k), (IMG, IMG))
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    over = np.uint8(0.55 * rgb + 0.45 * heat)
    buf = io.BytesIO(); Image.fromarray(over).save(buf, "PNG")
    label = CLASSES[k]
    return jsonify(label=label, confidence=float(probs[k]), demo=DEMO, info=INFO.get(label, {}),
                   scores={c: float(p) for c, p in zip(CLASSES, probs)},
                   gradcam="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())

@app.route("/api/metrics")
def metrics():
    p = "models/metrics.json"
    return jsonify(json.load(open(p))) if os.path.exists(p) else jsonify(None)

@app.route("/models/<path:n>")
def model_files(n): return send_from_directory("models", n)

if __name__ == "__main__":
    app.run(debug=False, port=5000)
