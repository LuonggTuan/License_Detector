from tensorflow import keras
import tensorflow as tf
from keras._tf_keras.keras import layers, models
from keras._tf_keras.keras.callbacks import TensorBoard,ModelCheckpoint
from sklearn.model_selection import train_test_split
from keras._tf_keras.keras.applications import InceptionResNetV2
from keras._tf_keras.keras.layers import Dense, Dropout, Flatten, Input
from keras._tf_keras.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2
import os
from keras._tf_keras.keras.callbacks import ModelCheckpoint

config = tf.compat.v1.ConfigProto()
config.gpu_options.per_process_gpu_memory_fraction = 1
session = tf.compat.v1.InteractiveSession(config=config)

gpus = tf.config.list_physical_devices('GPU')
if gpus:
  try:
    # Currently, memory growth needs to be the same across GPUs
    for gpu in gpus:
      tf.config.experimental.set_memory_growth(gpu, True)
    logical_gpus = tf.config.list_logical_devices('GPU')
    print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
  except RuntimeError as e:
    # Memory growth must be set before GPUs have been initialized
    print(e)

class Continue_train:
    def __init__(self,train_csv,test_csv,valid_csv):
        self.df_train = pd.read_csv(train_csv)
        self.df_test = pd.read_csv(test_csv)
        self.df_valid = pd.read_csv(valid_csv)
    def Processing_dataset(self):
        self.df_train = pd.concat([self.df_train, self.df_test], ignore_index=True)
        self.df_train.reset_index(drop=True)
        self.df_train['class'] = 'plate_' + self.df_train.index.astype(str)

        self.df_train['filename'] = 'extracted_data/New_dataset/train/' + self.df_train['filename'].astype(str)

        self.df_valid['class'] = 'plate_' + self.df_valid.index.astype(str)
        self.df_valid['filename'] = 'extracted_data/New_dataset/valid/' + self.df_valid['filename'].astype(str)

        x_t = []
        x_v = []
        y_t = []
        y_v = []


        path_t = 'extracted_data/New_dataset/train/'
        path_v = 'extracted_data/New_dataset/valid/'

        labels_train = self.df_train.iloc[:,0:].values
        labels_valid = self.df_valid.iloc[:,0:].values

        for id in range(len(labels_train)):
            img_path, w, h, name, xmin, ymin, xmax, ymax = labels_train[id]
            load_Img = load_img(img_path, target_size=(224,224))
            load_Img_arr = img_to_array(load_Img)
            norm_load_Img_arr = load_Img_arr/ 255.0

            nxmin, nxmax = xmin/w, xmax/w
            nymin, nymax = ymin/h, ymax/h
            norm_label = (nxmin,nxmax,nymin,nymax)

            x_t.append(norm_load_Img_arr)
            y_t.append(norm_label)
            
        for id in range(len(labels_valid)):
            img_path, w, h, name, xmin, ymin, xmax, ymax = labels_valid[id]
            load_Img = load_img(img_path, target_size=(224,224))
            load_Img_arr = img_to_array(load_Img)
            norm_load_Img_arr = load_Img_arr/ 255.0

            nxmin, nxmax = xmin/w, xmax/w
            nymin, nymax = ymin/h, ymax/h
            norm_label = (nxmin,nxmax,nymin,nymax)

            x_v.append(norm_load_Img_arr)
            y_v.append(norm_label)

        x_train = np.array(x_t, dtype=np.float32)
        x_valid = np.array(x_v, dtype=np.float32)
        y_train = np.array(y_t, dtype=np.float32)
        y_valid = np.array(y_v, dtype=np.float32)
        print('Dataset processing completed')
        return x_train,x_valid,y_train,y_valid
    
    def Train(self,model_path):
        model = models.load_model(model_path)
        x_train,x_valid,y_train,y_valid = self.Processing_dataset()
        print('Starting training')
        tfb = TensorBoard('object_detection')

        checkpoint = ModelCheckpoint('best_model.keras', monitor='val_loss', save_best_only=True, mode='min', verbose=1)
        
        history = model.fit(x=x_train,y=y_train,batch_size=25,epochs=160,
                            validation_data=(x_valid,y_valid),callbacks=[tfb, checkpoint])
        
        model = models.load_model('best_model.keras')
        model.save('New_model_3.keras')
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