import os
print(f"Current working directory: {os.getcwd()}")
print(f"Model file exists: {os.path.exists('eye_disease_model.keras')}")
import sys
print(f"Python executable: {sys.executable}")
from flask import Flask, request, render_template, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import tensorflow as tf
from datetime import datetime
from sqlalchemy.exc import SQLAlchemyError

app = Flask(__name__)

# --- Flask Configuration ---
app.config['SECRET_KEY'] = 'YOUR_SUPER_SECRET_KEY_HERE'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///visioncheck_users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# --- Models ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(150), nullable=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    filename = db.Column(db.String(255), nullable=False)
    predicted_class = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    date_time = db.Column(db.DateTime, nullable=False)
    user = db.relationship('User', backref=db.backref('predictions', lazy=True))

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- Load Model ---
MODEL_PATH = 'eye_disease_model.keras'
model = load_model(MODEL_PATH)
model(tf.zeros((1, 224, 224, 3))) 

class_names = ['Cataract', 'Diabetic_Retinopathy', 'Glaucoma', 'Normal']

# --- Routes ---
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        if User.query.filter_by(username=username).first() or User.query.filter_by(email=email).first():
            flash('Username or email already exists.', 'warning')
            return redirect(url_for('signup'))
        new_user = User(username=username, email=email)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        flash('Registration successful! Please log in.', 'success')
        return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            login_user(user)
            return redirect(url_for('index'))
        else:
            flash('Invalid username or password.', 'danger')
            return redirect(url_for('login'))
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/', methods=['GET', 'POST'])
@login_required
def index():
    if request.method == 'POST':
        files = request.files.getlist('files')
        if not files or files[0].filename == '':
            flash('No files selected!', 'warning')
            return redirect(request.url)
        
        predictions_data = []
        upload_folder = 'uploads'
        os.makedirs(upload_folder, exist_ok=True)

        for file in files:
            if file:
                filepath = os.path.join(upload_folder, file.filename)
                file.save(filepath)

                img_array = image.img_to_array(image.load_img(filepath, target_size=(224, 224))) / 255.0
                img_array_batch = np.expand_dims(img_array, axis=0)

                preds = model.predict(img_array_batch)[0]
                print(f"Preds output: {preds}")
                print(f"Preds shape: {preds.shape}")
                print(f"Model summary:")
                model.summary()


                class_idx = np.argmax(preds)
                class_label = class_names[class_idx]
                confidence = preds[class_idx].item() # Use .item()

                predictions_data.append({
                    'filename': file.filename,
                    'result': {
                        'class': class_label,
                        'confidence': confidence,
                    }
                })

                try:
                    history_item = PredictionHistory(
                        user_id=current_user.id,
                        filename=file.filename,
                        predicted_class=class_label,
                        confidence=confidence,
                        date_time=datetime.utcnow()
                    )
                    db.session.add(history_item)
                    db.session.commit()
                except SQLAlchemyError as e:
                    db.session.rollback()
                    print(f"Database error saving history: {e}")

                os.remove(filepath)

        return render_template('results.html', predictions=predictions_data)
    
    return render_template('index.html')

@app.route('/history')
@login_required
def view_history():
    history = PredictionHistory.query.filter_by(user_id=current_user.id).order_by(PredictionHistory.date_time.desc()).all()
    return render_template('history.html', history=history)

if __name__ == '__main__':
    app.run(debug=True)
