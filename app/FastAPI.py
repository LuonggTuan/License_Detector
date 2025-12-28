from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse, Response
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

# Thư mục lưu trữ tệp tải lên và trích xuất dữ liệu
UPLOAD_FOLDER = './app/uploaded_data'
EXTRACT_FOLDER = './app/extracted_data'
model_path = 'New_model_3.keras'

# Khởi động model ban đầu trên CPU để tránh lỗi khi không có GPU
with tf.device('/cpu:0'):
    model = load_model(model_path)

# Kích thước chuẩn của ảnh đầu vào cho mô hình
TARGET_SIZE = (224, 224)

def process_and_predict(image: np.ndarray):
    """
    Xử lý ảnh đầu vào và thực hiện dự đoán bounding box.

    Args:
        image (np.ndarray): Ảnh đầu vào dạng numpy array.

    Returns:
        tuple: Ảnh có vẽ bounding box, cùng với các tọa độ x_min, x_max, y_min, y_max.
    """
    h, w, d = image.shape

    # Resize ảnh về kích thước chuẩn
    resized_image = cv2.resize(image, TARGET_SIZE)

    # Chuẩn hóa pixel về khoảng [0, 1]
    image_array = resized_image / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    # Đảm bảo quá trình dự đoán chỉ chạy trên CPU
    with tf.device('/cpu:0'):
        predictions = model.predict(image_array)

    # Chuyển tọa độ về hệ quy chiếu của ảnh gốc
    predicted_label = []
    for i in range(len(predictions[0])):
        if i < 2:
            predicted_label.append(int(predictions[0][i] * w))
        else:
            predicted_label.append(int(predictions[0][i] * h))
    
    x_min, y_min = predicted_label[0], predicted_label[2]
    x_max, y_max = predicted_label[1], predicted_label[3]
    
    # Vẽ bounding box trên ảnh gốc
    cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
    label = f"{predicted_label}"
    cv2.putText(image, label, (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    return image, x_min, x_max, y_min, y_max

def delete_feature():
    """
    Xóa các tệp đã tải lên và dữ liệu trích xuất để tiết kiệm dung lượng.
    """
    # Xóa tệp trong thư mục tải lên
    files_upload_data = glob.glob(f'{UPLOAD_FOLDER}/*')
    for f in files_upload_data:
        os.remove(f)

    # Xóa thư mục trích xuất dữ liệu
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

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """
    Trả về phản hồi No Content cho favicon.ico.
    """
    return Response(status_code=204)

@app.get("/", response_class=HTMLResponse)
def index():
    """
    Hiển thị trang HTML chính từ template.
    """
    with open('templates/index_last.html') as file:
        return file.read()

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    """
    API nhận ảnh tải lên, xử lý và dự đoán bounding box.

    Args:
        file (UploadFile): Ảnh tải lên dưới dạng tệp.

    Returns:
        StreamingResponse: Ảnh có vẽ bounding box, kèm theo tọa độ bbox trong header.
    """
    # Đọc nội dung tệp và chuyển đổi thành ảnh
    file_bytes = np.frombuffer(await file.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image format")

    # Xử lý ảnh và vẽ bounding box
    image_with_bbox, x_min, x_max, y_min, y_max = process_and_predict(image)
    
    # Chuyển đổi ảnh sang định dạng byte để gửi phản hồi
    _, buffer = cv2.imencode('.jpg', image_with_bbox)
    io_buf = io.BytesIO(buffer)
    io_buf.seek(0)
    
    # Đưa tọa độ bbox vào header của phản hồi
    headers = {
        'X-Min': str(x_min),
        'X-Max': str(x_max),
        'Y-Min': str(y_min),
        'Y-Max': str(y_max)
    }
    
    return StreamingResponse(io_buf, media_type='image/jpeg', headers=headers)

@app.post("/train")
async def train_model(file: UploadFile = File(...)):
    """
    API nhận file ZIP chứa dữ liệu huấn luyện, huấn luyện mô hình, rồi cập nhật mô hình mới.

    Args:
        file (UploadFile): Tệp ZIP chứa tập dữ liệu huấn luyện.

    Returns:
        str: Thông báo hoàn thành huấn luyện.
    """
    global model
    
    filename = file.filename
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    
    # Lưu tệp ZIP vào thư mục tải lên
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Giải nén tệp ZIP vào thư mục dữ liệu
    with zipfile.ZipFile(file_path, 'r') as zip_ref:
        zip_ref.extractall(EXTRACT_FOLDER)

    # Xác định đường dẫn đến file CSV chứa nhãn
    train_csv = os.path.join(EXTRACT_FOLDER, 'Dataset/Anotations/df_train.csv')
    valid_csv = os.path.join(EXTRACT_FOLDER, 'Dataset/Anotations/df_valid.csv')

    # Tạo đối tượng huấn luyện mô hình
    CTModel = CTM.Continue_train(train_csv, valid_csv)
    
    # Huấn luyện mô hình trên GPU nếu có
    with tf.device('/gpu:0'):
        CTModel.Train(model_path)
        clear_session()

    # Xóa dữ liệu sau khi huấn luyện xong
    delete_feature()

    # Tải lại mô hình sau khi đã huấn luyện
    with tf.device('/cpu:0'):
        model = load_model('New_model_3.keras')
    
    return "Training completed successfully!"

if __name__ == '__main__':
    """
    Khởi chạy FastAPI server trên cổng 8000.
    """
    # Tạo thư mục nếu chưa tồn tại
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    if not os.path.exists(EXTRACT_FOLDER):
        os.makedirs(EXTRACT_FOLDER)
    
    # Chạy ứng dụng trên host 0.0.0.0 với cổng 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)
