from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse
from keras._tf_keras.keras.models import load_model
import cv2
import numpy as np
import io
import zipfile
import os
import glob
import shutil
import Continue_train_model as CTM
import tensorflow as tf
import uvicorn
from keras._tf_keras.keras.backend import clear_session

app = FastAPI()

# Paths for uploading and extracting files
UPLOAD_FOLDER = './uploaded_data'
EXTRACT_FOLDER = './extracted_data'
model_path = 'New_model_3.keras'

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

def delete_feature():
    files_upload_data = glob.glob(f'{UPLOAD_FOLDER}/*')
    for f in files_upload_data:
        os.remove(f)

    files_extract = EXTRACT_FOLDER
    for filename in os.listdir(files_extract):
        file_path = os.path.join(files_extract, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            return "Failed!!!"

@app.get("/", response_class=HTMLResponse)
def index():
    with open('templates/index_last.html') as file:
        return file.read()

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    file_bytes = np.frombuffer(await file.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image format")

    image_with_bbox, x_min, x_max, y_min, y_max = process_and_predict(image)
    
    # Convert image to byte format
    _, buffer = cv2.imencode('.jpg', image_with_bbox)
    io_buf = io.BytesIO(buffer)
    io_buf.seek(0)
    
    headers = {
        'X-Min': str(x_min),
        'X-Max': str(x_max),
        'Y-Min': str(y_min),
        'Y-Max': str(y_max)
    }
    
    return StreamingResponse(io_buf, media_type='image/jpeg', headers=headers)

@app.post("/train")
async def train_model(file: UploadFile = File(...)):
    global model
    
    filename = file.filename
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    
    # Save the uploaded file
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Extract the ZIP file
    with zipfile.ZipFile(file_path, 'r') as zip_ref:
        zip_ref.extractall(EXTRACT_FOLDER)

    train_csv = os.path.join(EXTRACT_FOLDER, 'New_dataset/Annotation/train_annotations.csv')
    test_csv = os.path.join(EXTRACT_FOLDER, 'New_dataset/Annotation/test_annotations.csv')
    valid_csv = os.path.join(EXTRACT_FOLDER, 'New_dataset/Annotation/valid_annotations.csv')
    CTModel = CTM.Continue_train(train_csv, test_csv, valid_csv)
    
    # Train using the GPU
    with tf.device('/gpu:0'):
        CTModel.Train(model_path)
        clear_session()

    delete_feature()

    # Reload the model on CPU after training
    with tf.device('/cpu:0'):
        model = load_model('model_final2.keras')
    
    return "Training completed successfully!"

if __name__ == '__main__':
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    if not os.path.exists(EXTRACT_FOLDER):
        os.makedirs(EXTRACT_FOLDER)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
