"""Usage: python train.py   (expects dataset/<ClassName>/*.jpg, ORIGINAL photos only - no augmented copies)"""
import json, pathlib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from common import *

SEED, BATCH = 42, 32
root = pathlib.Path("dataset")
classes = sorted(d.name for d in root.iterdir() if d.is_dir())
paths, labels = [], []
for i, c in enumerate(classes):
    for p in (root / c).iterdir():
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            paths.append(str(p)); labels.append(i)
paths, labels = np.array(paths), np.array(labels)
print({c: int((labels == i).sum()) for i, c in enumerate(classes)})

# Split by original image: 70 / 15 / 15, stratified, so no image appears in two sets
p_tr, p_tmp, y_tr, y_tmp = train_test_split(paths, labels, test_size=0.30, stratify=labels, random_state=SEED)
p_va, p_te, y_va, y_te = train_test_split(p_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

aug = keras.Sequential([keras.layers.RandomFlip("horizontal_and_vertical"), keras.layers.RandomRotation(0.15),
                        keras.layers.RandomZoom(0.15), keras.layers.RandomContrast(0.15), keras.layers.RandomBrightness(0.15)])
def load(p, y):
    img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
    return tf.image.resize(img, (IMG, IMG)), y
def ds(p, y, train):
    d = tf.data.Dataset.from_tensor_slices((p, y))
    if train: d = d.shuffle(len(p), seed=SEED)
    d = d.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH)
    if train: d = d.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return d.map(lambda x, y: (keras.applications.mobilenet_v2.preprocess_input(x), y)).prefetch(2)
tr, va, te = ds(p_tr, y_tr, True), ds(p_va, y_va, False), ds(p_te, y_te, False)

cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(len(classes)), y=y_tr)))
model = build_model(len(classes))
cb = [keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_accuracy"),
      keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.3)]
model.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(tr, validation_data=va, epochs=12, class_weight=cw, callbacks=cb)

for l in model.layers[-40:]:          # fine-tune top of the backbone (keep BatchNorm frozen)
    if not isinstance(l, keras.layers.BatchNormalization): l.trainable = True
model.compile(keras.optimizers.Adam(1e-5), "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(tr, validation_data=va, epochs=15, class_weight=cw, callbacks=cb)

pred = np.concatenate([model.predict(x, verbose=0).argmax(1) for x, _ in te])
rep = classification_report(y_te, pred, target_names=classes, output_dict=True)
print(classification_report(y_te, pred, target_names=classes))
cm = confusion_matrix(y_te, pred)
plt.figure(figsize=(6, 5)); sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=classes, yticklabels=classes)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout(); plt.savefig("models/confusion_matrix.png", dpi=150)
model.save(MODEL_PATH)
json.dump(classes, open(CLASSES_PATH, "w"))
json.dump({"accuracy": rep["accuracy"], "per_class": {c: rep[c] for c in classes},
           "n_train": len(p_tr), "n_val": len(p_va), "n_test": len(p_te)}, open("models/metrics.json", "w"), indent=2)
print("Saved model, metrics and confusion matrix in models/")
