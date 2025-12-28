from flask import Flask, request, render_template, redirect, url_for, Response
from keras._tf_keras.keras.models import load_model
import cv2
import numpy as np
import io
import zipfile
import os
import glob
import shutil
from werkzeug.utils import secure_filename
import Continue_train_model as CTM
import pandas as pd
import tensorflow as tf

app = Flask(__name__)

# Path to save the uploaded ZIP file and extracted dataset
UPLOAD_FOLDER = './uploaded_data'
EXTRACT_FOLDER = './extracted_data'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

model_path = 'model_final.keras'

# Load the model initially using CPU
with tf.device('/cpu:0'):
    model = load_model(model_path)

TARGET_SIZE = (224, 224)

def process_and_predict(image: np.ndarray):
    h, w, d = image.shape
    resized_image = cv2.resize(image, TARGET_SIZE)
    image_array = resized_image / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    # Ensure prediction uses only the CPU
    with tf.device('/cpu:0'):
        predictions = model.predict(image_array)

    predicted_label = []
    for i in range(len(predictions[0])):
        if i < 2:
            predicted_label.append(int(predictions[0][i] * w))
        else:
            predicted_label.append(int(predictions[0][i] * h))
    
    x_min, y_min = predicted_label[0], predicted_label[2]
    x_max, y_max = predicted_label[1], predicted_label[3]
    
    cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
    label = f"{predicted_label}"
    cv2.putText(image, label, (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    return image, x_min, x_max, y_min, y_max

def Delete_feature():
    files_upload_data = glob.glob('uploaded_data/*')
    for f in files_upload_data:
        os.remove(f)

    files_extract = 'extracted_data'
    for filename in os.listdir(files_extract):
        file_path = os.path.join(files_extract, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            return "Failed!!!"

@app.route("/", methods=['GET'])
def index():
    return render_template('index_last.html')

@app.route("/predict", methods=['GET','POST'])
def predict_image():
    
    if 'file' not in request.files:
        return redirect(url_for('index_last'))
    
    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index_last'))
    
    file_bytes = np.frombuffer(file.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    if image is None:
        return redirect(url_for('index_last'))

    image_with_bbox, x_min, x_max, y_min, y_max = process_and_predict(image)
    
    # Convert image to byte format
    _, buffer = cv2.imencode('.jpg', image_with_bbox)
    io_buf = io.BytesIO(buffer)
    io_buf.seek(0)
    
    return Response(io_buf, mimetype='image/jpeg', headers={
        'X-Min': x_min,
        'X-Max': x_max,
        'Y-Min': y_min,
        'Y-Max': y_max
    })

@app.route("/train", methods=['GET', 'POST'])
def train_model():
    global model  # Ensure we can modify the model variable
    
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(url_for('index'))
        
        file = request.files['file']
        if file.filename == '':
            return redirect(url_for('index'))
        
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        # Extract the ZIP file
        with zipfile.ZipFile(file_path, 'r') as zip_ref:
            zip_ref.extractall(EXTRACT_FOLDER)

        train_csv = 'extracted_data/New_dataset/Annotation/train_annotations.csv'
        test_csv = 'extracted_data/New_dataset/Annotation/test_annotations.csv'
        valid_csv = 'extracted_data/New_dataset/Annotation/valid_annotations.csv'
        CTModel = CTM.Continue_train(train_csv, test_csv, valid_csv)
        
        # Train using the GPU
        with tf.device('/gpu:0'):
            CTModel.Train(model_path)

        Delete_feature()

        # Reload the model on CPU after training
        with tf.device('/cpu:0'):
            model = load_model(model_path)
        
        return "Training completed successfully!"
    
    return render_template('index_last.html')

if __name__ == '__main__':
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    if not os.path.exists(EXTRACT_FOLDER):
        os.makedirs(EXTRACT_FOLDER)
    app.run(debug=True)
