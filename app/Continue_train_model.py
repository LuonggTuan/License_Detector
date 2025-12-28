from tensorflow import keras
import tensorflow as tf
from keras._tf_keras.keras import layers, models
from keras._tf_keras.keras.callbacks import TensorBoard, ModelCheckpoint
from sklearn.model_selection import train_test_split
from keras._tf_keras.keras.applications import InceptionResNetV2
from keras._tf_keras.keras.layers import Dense, Dropout, Flatten, Input
from keras._tf_keras.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2
import os

# Cấu hình TensorFlow để sử dụng tối đa bộ nhớ GPU
config = tf.compat.v1.ConfigProto()
config.gpu_options.per_process_gpu_memory_fraction = 1  # Sử dụng toàn bộ bộ nhớ GPU
session = tf.compat.v1.InteractiveSession(config=config)

# Kiểm tra và thiết lập chế độ sử dụng GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Bật chế độ sử dụng bộ nhớ GPU động (tăng trưởng bộ nhớ theo nhu cầu)
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
    except RuntimeError as e:
        # Lỗi xảy ra nếu GPU đã được khởi tạo trước khi thiết lập chế độ sử dụng bộ nhớ
        print(e)

class Continue_train:
    """Lớp để tiếp tục huấn luyện mô hình nhận diện biển số xe."""

    def __init__(self, train_csv, valid_csv):
        """
        Khởi tạo lớp với đường dẫn file CSV chứa dữ liệu huấn luyện và validation.

        Args:
            train_csv (str): Đường dẫn đến file CSV chứa dữ liệu huấn luyện.
            valid_csv (str): Đường dẫn đến file CSV chứa dữ liệu validation.
        """
        self.df_train = pd.read_csv(train_csv)
        self.df_valid = pd.read_csv(valid_csv)

    def Processing_dataset(self):
        """
        Tiền xử lý tập dữ liệu: Load ảnh, chuẩn hóa pixel và bounding box.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: 
                - x_train: Ảnh huấn luyện đã được chuẩn hóa.
                - x_valid: Ảnh validation đã được chuẩn hóa.
                - y_train: Nhãn huấn luyện (tọa độ bbox đã được chuẩn hóa).
                - y_valid: Nhãn validation (tọa độ bbox đã được chuẩn hóa).
        """
        x_t, x_v, y_t, y_v = [], [], [], []

        # Định nghĩa đường dẫn chứa ảnh
        path_img_folder = 'app/extracted_data/Dataset/Images'

        # Chuyển đổi dữ liệu từ CSV thành mảng numpy
        labels_train = self.df_train.iloc[:, :].values
        labels_valid = self.df_valid.iloc[:, :].values

        # Xử lý dữ liệu huấn luyện
        for id in range(len(labels_train)):
            img_path, w, h, name, xmin, ymin, xmax, ymax = labels_train[id]

            # Load ảnh và resize về kích thước (224, 224)
            load_Img = load_img(img_path, target_size=(224, 224))
            load_Img_arr = img_to_array(load_Img)

            # Chuẩn hóa giá trị pixel về khoảng [0, 1]
            norm_load_Img_arr = load_Img_arr / 255.0

            # Chuẩn hóa tọa độ bounding box
            nxmin, nxmax = xmin / w, xmax / w
            nymin, nymax = ymin / h, ymax / h
            norm_label = (nxmin, nxmax, nymin, nymax)

            # Thêm dữ liệu vào danh sách
            x_t.append(norm_load_Img_arr)
            y_t.append(norm_label)
        
        # Xử lý dữ liệu validation (tương tự dữ liệu huấn luyện)
        for id in range(len(labels_valid)):
            img_path, w, h, name, xmin, ymin, xmax, ymax = labels_valid[id]

            load_Img = load_img(img_path, target_size=(224, 224))
            load_Img_arr = img_to_array(load_Img)
            norm_load_Img_arr = load_Img_arr / 255.0

            nxmin, nxmax = xmin / w, xmax / w
            nymin, nymax = ymin / h, ymax / h
            norm_label = (nxmin, nxmax, nymin, nymax)

            x_v.append(norm_load_Img_arr)
            y_v.append(norm_label)

        # Chuyển danh sách thành mảng numpy để sử dụng trong TensorFlow
        x_train = np.array(x_t, dtype=np.float32)
        x_valid = np.array(x_v, dtype=np.float32)
        y_train = np.array(y_t, dtype=np.float32)
        y_valid = np.array(y_v, dtype=np.float32)

        print('Dataset processing completed')
        return x_train, x_valid, y_train, y_valid
    
    def Train(self, model_path):
        """
        Huấn luyện mô hình với dữ liệu đã được xử lý.

        Args:
            model_path (str): Đường dẫn đến mô hình đã được huấn luyện trước.
        """
        # Load mô hình đã được huấn luyện trước
        model = models.load_model(model_path)

        # Tiền xử lý dữ liệu huấn luyện và validation
        x_train, x_valid, y_train, y_valid = self.Processing_dataset()

        print('Starting training')

        # Khởi tạo TensorBoard để theo dõi quá trình huấn luyện
        tfb = TensorBoard('object_detection')

        # Thiết lập callback ModelCheckpoint để lưu lại mô hình tốt nhất
        checkpoint = ModelCheckpoint(
            'best_model.keras', monitor='val_loss', save_best_only=True, mode='min', verbose=1
        )
        
        # Bắt đầu huấn luyện mô hình
        history = model.fit(
            x=x_train, y=y_train, batch_size=25, epochs=160,
            validation_data=(x_valid, y_valid), callbacks=[tfb, checkpoint]
        )
        
        # Load lại mô hình tốt nhất sau huấn luyện
        model = models.load_model('app/Model/best_model.keras')

        # Lưu mô hình mới sau khi huấn luyện hoàn tất
        model.save('app/Model/New_model_3.keras')

        print('New model process successfully!')


    # def Train(self, model_path):
    #     model = models.load_model(model_path)
    #     x_train, x_valid, y_train, y_valid = self.Processing_dataset()
    #     print('Starting training')

    #     tfb = TensorBoard(log_dir='object_detection')
        
    #     # Adding ModelCheckpoint callback
    #     checkpoint = ModelCheckpoint('best_model.keras', monitor='val_loss', 
    #                                  save_best_only=True, mode='min', verbose=1)

    #     history = model.fit(x=x_train, y=y_train, batch_size=20, epochs=180,
    #                         validation_data=(x_valid, y_valid),
    #                         callbacks=[tfb, checkpoint])
        
    #     # Load the best model after training
    #     model = models.load_model('best_model.keras')
    #     model.save('New_model.keras')  # Save the final model
    #     print('Training and model saving completed!')