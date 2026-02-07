# ('南京林业‘）
import sys
import numpy as np
import pandas as pd
import keras
from keras.models import load_model
from keras import backend as K
import tensorflow as tf
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel, QLineEdit, QPushButton, QMessageBox
from PyQt5.QtCore import Qt

def evaluate_physics_loss(model, uX1, uX2):
    tolerance = 0
    uout1 = model.predict(uX1)
    uout2 = model.predict(uX2)
    udendiff = uout2 - uout1
    percentage_phy_incon = np.sum(udendiff > tolerance) / udendiff.shape[0]
    phy_loss = np.mean(tf.nn.relu(udendiff))
    return phy_loss, percentage_phy_incon

def root_mean_squared_error(y_true, y_pred):
    return K.sqrt(K.mean(K.square(y_pred - y_true), axis=-1))

def phy_loss_mean(params):
    udendiff, lam1 = params

    def phy_loss(y_true, y_pred):
        return K.mean(K.relu(udendiff))

    return phy_loss

def combined_loss(params):
    udendiff, lam1 = params
    def combined_loss_func(y_true, y_pred):
        return mean_squared_error(y_true, y_pred) + lam1 * K.mean(K.relu(udendiff))
    return combined_loss_func