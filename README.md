# VisionCheck AI

Flask + TensorFlow app for 4-class eye disease classification with user auth and prediction history.

## Quickstart
1. Create env
   conda create -n visioncheck python=3.10 -y
   conda activate visioncheck

2. Install deps
   pip install -r requirements.txt

3. Train (optional)
   python train_model.py
   # Produces eye_disease_model.keras (add to .gitignore; do not commit)

4. Run
   python app.py
   # Visit http://127.0.0.1:5000

## Notes
- Do not commit datasets, uploads, or model files.

