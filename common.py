import json, os
import numpy as np
import tensorflow as tf
from tensorflow import keras

IMG = 224
DEFAULT_CLASSES = ["Blast", "Brown Spot", "Healthy", "Leaf Blight"]  # alphabetical = folder order
MODEL_PATH = "models/ragi_model.keras"
CLASSES_PATH = "models/class_names.json"

def build_model(n_classes):
    base = keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
    base.trainable = False
    x = keras.layers.GlobalAveragePooling2D()(base.output)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(base.input, out)   # single flat graph so Grad-CAM can reach 'out_relu'

def preprocess(arr):
    return keras.applications.mobilenet_v2.preprocess_input(arr.astype("float32"))

def gradcam(model, x, class_idx):
    gm = keras.Model(model.inputs, [model.get_layer("out_relu").output, model.output])
    with tf.GradientTape() as tape:
        conv, preds = gm(x)
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv)
    w = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * w[:, None, None, :], axis=-1))[0].numpy()
    return cam / (cam.max() + 1e-8)
