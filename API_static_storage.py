from flask import Flask, request, send_file, render_template, redirect, url_for
import tensorflow as tf
from keras._tf_keras.keras.models import load_model
import cv2
import numpy as np
import io
import os

app = Flask(__name__)

model = load_model('model_final.keras')
TARGET_SIZE = (224, 224)

def process_and_predict(image: np.ndarray) -> np.ndarray:
    h, w, d = image.shape
    resized_image = cv2.resize(image, TARGET_SIZE)
    image_array = resized_image / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array)
    predicted_label = []
    for i in range(len(predictions[0])):
        if i < 2:
            predicted_label.append(int(predictions[0][i] * w))
        else:
            predicted_label.append(int(predictions[0][i] * h))
    
    x_min, y_min = predicted_label[0], predicted_label[3]
    x_max, y_max = predicted_label[1], predicted_label[2]
    
    # Vẽ bounding box lên hình ảnh
    cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
    label = f"Predicted: {predicted_label}"
    cv2.putText(image, label, (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    return image

@app.route("/", methods=['GET'])
def index():
    return render_template('index.html')

@app.route("/predict", methods=['POST'])
def predict_image():
    if 'file' not in request.files:
        return redirect(url_for('index'))
    
    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))
    
    # Đọc dữ liệu từ tệp tin và chuyển đổi thành mảng numpy
    file_bytes = np.frombuffer(file.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    if image is None:
        return redirect(url_for('index'))

    image_with_bbox = process_and_predict(image)
    
    # Chuyển đổi hình ảnh thành định dạng byte
    _, buffer = cv2.imencode('.jpg', image_with_bbox)
    io_buf = io.BytesIO(buffer)
    
    # Lưu trữ tạm thời hình ảnh
    temp_image_path = 'static/temp.jpg'
    with open(temp_image_path, 'wb') as f:
        f.write(io_buf.getvalue())

    return redirect(url_for('show_image', filename='temp.jpg'))

@app.route("/show/<filename>")
def show_image(filename):
    return render_template('index.html', image_url=url_for('static', filename=filename))

if __name__ == '__main__':
    app.run(debug=True)
