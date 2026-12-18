# Ragi disease AI
Setup (inside your activated venv, in this folder):
  python -m pip install -r requirements.txt   (skip if already installed)
Run the website (demo mode until a model exists):
  python app.py        then open http://127.0.0.1:5000
Train once you have data:
  dataset/Blast, dataset/Brown Spot, dataset/Healthy, dataset/Leaf Blight  (ORIGINAL photos only, no augmented copies)
  python train.py      -> writes models/ragi_model.keras, metrics.json, confusion_matrix.png
Restart app.py afterwards; the demo banner disappears.
