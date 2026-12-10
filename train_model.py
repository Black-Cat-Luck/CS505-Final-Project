# Import modules
import numpy as np
import cv2


import tensorflow as tf
import kagglehub

import pathlib
import os
import PIL.Image as Image

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

# Download dataset
path = kagglehub.dataset_download("gpiosenka/butterfly-images40-species")

print("Path to dataset files:", path)

# Dataset was moved to the project folder before the next line was run
data_dir = "D:\\School\\CS505\\FinalProject\\butterfly_dataset\\train"
data_dir = pathlib.Path(data_dir)
print(type(data_dir))
print(data_dir)

# Set up data for training
image_count = len(list(data_dir.glob("*/*.jpeg")))
print(image_count) # Should be 2515 images, 70 for each symbol
image_labels = ["Adonis", "African Giant Swallowtail", "American Snout", "An 88", "Appollo", "Arcigera Flower Moth", "Atala", "Atlas Moth", \
                "Banded Orange Heliconian", "Banded Peacock", "Banded Tiger Moth", "Becker's White", "Bird Cherry Ermine Moth", "Black Hairstreak"]
                

# Training set
butterfly_images_dict = {
    "ADONIS": list(data_dir.glob("ADONIS/*")),
    "AFRICAN GIANT SWALLOWTAIL": list(data_dir.glob("AFRICAN GIANT SWALLOWTAIL/*")),
    "AMERICAN SNOUT": list(data_dir.glob("AMERICAN SNOOT/*")),
    "AN 88": list(data_dir.glob("AN 88/*")),
    "APPOLLO": list(data_dir.glob("APPOLLO/*")),
    "ARCIGERA FLOWER MOTH": list(data_dir.glob("ARCIGERA FLOWER MOTH/*")),
    "ATALA": list(data_dir.glob("ATALA/*")),
    "ATLAS MOTH": list(data_dir.glob("ATLAS MOTH/*")),
    "BANDED ORANGE HELICONIAN": list(data_dir.glob("BANDED ORANGE HELICONIAN/*")),
    "BANDED PEACOCK": list(data_dir.glob("BANDED PEACOCK/*")),
    "BANDED TIGER MOTH": list(data_dir.glob("BANDED TIGER MOTH/*")),
    "BECKERS WHITE": list(data_dir.glob("BECKERS WHITE/*")),
    "BIRD CHERRY ERMINE MOTH": list(data_dir.glob("BIRD CHERRY ERMINE MOTH/*")),
    "BLACK HAIRSTREAK": list(data_dir.glob("BLACK HAIRSTREAK/*")),
}
butterfly_labels_dict = {
    "ADONIS": 0,
    "AFRICAN GIANT SWALLOWTAIL": 1,
    "AMERICAN SNOUT": 2,
    "AN 88": 3,
    "APPOLLO": 4,
    "ARCIGERA FLOWER MOTH": 5,
    "ATALA": 6,
    "ATLAS MOTH": 7,
    "BANDED ORANGE HELICONIAN": 8,
    "BANDED PEACOCK": 9,
    "BANDED TIGER MOTH": 10,
    "BECKERS WHITE": 11,
    "BIRD CHERRY ERMINE MOTH": 12,
    "BLACK HAIRSTREAK": 13
}

# Validation set
data_dir = "D:\\School\\CS505\\FinalProject\\butterfly_dataset\\valid"
data_dir = pathlib.Path(data_dir)

butterfly_images_val_dict = {
    "ADONIS": list(data_dir.glob("ADONIS/*")),
    "AFRICAN GIANT SWALLOWTAIL": list(data_dir.glob("AFRICAN GIANT SWALLOWTAIL/*")),
    "AMERICAN SNOUT": list(data_dir.glob("AMERICAN SNOOT/*")),
    "AN 88": list(data_dir.glob("AN 88/*")),
    "APPOLLO": list(data_dir.glob("APPOLLO/*")),
    "ARCIGERA FLOWER MOTH": list(data_dir.glob("ARCIGERA FLOWER MOTH/*")),
    "ATALA": list(data_dir.glob("ATALA/*")),
    "ATLAS MOTH": list(data_dir.glob("ATLAS MOTH/*")),
    "BANDED ORANGE HELICONIAN": list(data_dir.glob("BANDED ORANGE HELICONIAN/*")),
    "BANDED PEACOCK": list(data_dir.glob("BANDED PEACOCK/*")),
    "BANDED TIGER MOTH": list(data_dir.glob("BANDED TIGER MOTH/*")),
    "BECKERS WHITE": list(data_dir.glob("BECKERS WHITE/*")),
    "BIRD CHERRY ERMINE MOTH": list(data_dir.glob("BIRD CHERRY ERMINE MOTH/*")),
    "BLACK HAIRSTREAK": list(data_dir.glob("BLACK HAIRSTREAK/*")),
}

# Test set
data_dir = "D:\\School\\CS505\\FinalProject\\butterfly_dataset\\test"
data_dir = pathlib.Path(data_dir)

butterfly_images_test_dict = {
    "ADONIS": list(data_dir.glob("ADONIS/*")),
    "AFRICAN GIANT SWALLOWTAIL": list(data_dir.glob("AFRICAN GIANT SWALLOWTAIL/*")),
    "AMERICAN SNOUT": list(data_dir.glob("AMERICAN SNOOT/*")),
    "AN 88": list(data_dir.glob("AN 88/*")),
    "APPOLLO": list(data_dir.glob("APPOLLO/*")),
    "ARCIGERA FLOWER MOTH": list(data_dir.glob("ARCIGERA FLOWER MOTH/*")),
    "ATALA": list(data_dir.glob("ATALA/*")),
    "ATLAS MOTH": list(data_dir.glob("ATLAS MOTH/*")),
    "BANDED ORANGE HELICONIAN": list(data_dir.glob("BANDED ORANGE HELICONIAN/*")),
    "BANDED PEACOCK": list(data_dir.glob("BANDED PEACOCK/*")),
    "BANDED TIGER MOTH": list(data_dir.glob("BANDED TIGER MOTH/*")),
    "BECKERS WHITE": list(data_dir.glob("BECKERS WHITE/*")),
    "BIRD CHERRY ERMINE MOTH": list(data_dir.glob("BIRD CHERRY ERMINE MOTH/*")),
    "BLACK HAIRSTREAK": list(data_dir.glob("BLACK HAIRSTREAK/*")),
}
img = cv2.imread(str(butterfly_images_dict["BECKERS WHITE"][0]))
img.shape

# Put data from dictionaries into numpy arrays
X_train, y_train = [], []
X_val, y_val = [], []
X_test, y_test = [], []

for butterfly, images in butterfly_images_dict.items():
    for image in images:
        img = cv2.imread(str(image))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        X_train.append(img_rgb)
        y_train.append(butterfly_labels_dict[butterfly])

for butterfly, images in butterfly_images_val_dict.items():
    for image in images:
        img = cv2.imread(str(image))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        X_val.append(img_rgb)
        y_val.append(butterfly_labels_dict[butterfly])

for butterfly, images in butterfly_images_test_dict.items():
    for image in images:
        img = cv2.imread(str(image))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        X_test.append(img_rgb)
        y_test.append(butterfly_labels_dict[butterfly])

X_train = np.array(X_train)
y_train = np.array(y_train)
X_val = np.array(X_val)
y_val = np.array(y_val)
X_test = np.array(X_test)
y_test = np.array(y_test)

# Shuffle data, already split
indexes = np.arange(X_train.shape[0], dtype = int)
np.random.shuffle(indexes)
X_train = X_train[indexes]
y_train = y_train[indexes]

indexes = np.arange(X_val.shape[0], dtype = int)
np.random.shuffle(indexes)
X_val = X_val[indexes]
y_val = y_val[indexes]

indexes = np.arange(X_test.shape[0], dtype = int)
np.random.shuffle(indexes)
X_test = X_test[indexes]
y_test = y_test[indexes]

# One-hot-encoding
k = np.unique(y_train).size
Y_oh_train = to_categorical(y_train, k)
Y_oh_val = to_categorical(y_val, k)
Y_oh_test = to_categorical(y_test, k)

print(y_train[:5])
print(Y_oh_train[:5])

# Define model
# I will be using transfer learning to complete this, so I will be retraining the model from MobileNetV2
def butterfly_model(ishape=(224, 224, 3), k=14, learning_rate=1e-3):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=ishape,
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False  # Freeze pretrained weights initially

    model_input = tf.keras.layers.Input(shape=ishape)
    # Rescale [0, 255] inputs to [-1, 1] expected by MobileNetV2
    x = tf.keras.applications.mobilenet_v2.preprocess_input(model_input)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(k, activation='softmax')(x)

    model = tf.keras.models.Model(inputs=model_input, outputs=out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

model = butterfly_model()
print(model.summary())

# Define callbacks
model_name = "butterfly_model_cnn.weights.h5"
early_stop = tf.keras.callbacks.EarlyStopping(monitor = "val_loss", patience = 20)

monitor = tf.keras.callbacks.ModelCheckpoint(
    model_name, 
    monitor = "val_loss", 
    verbose = 0, 
    save_best_only = True, 
    save_weights_only = True, 
    mode = "min"
)

def scheduler(epoch, learning_rate):
    if epoch % 2 == 0:
        learning_rate = learning_rate/2
    return learning_rate

lr_schedule = tf.keras.callbacks.LearningRateScheduler(scheduler, verbose = 0)

# Train model
for i, layer in enumerate(model.layers):
    print(i, layer.name)
model.fit(
    X_train,
    Y_oh_train,
    batch_size=32,
    epochs=10,
    verbose=1,
    callbacks=[early_stop, monitor, lr_schedule],
    validation_data=(X_val, Y_oh_val)
)

# Fine-tuning (
base_model = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)][0]
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
history_fine = model.fit(
    X_train, Y_oh_train,
    batch_size=32,
    epochs=15,
    validation_data=(X_val, Y_oh_val),
    callbacks=[early_stop, monitor]
)

# Test model with dataset
results = model.evaluate(X_test, Y_oh_test, batch_size = 32, return_dict = True)
print(f"Test Loss: {results['loss']:.4f}")
print(f"Test Accuracy: {results['accuracy']:.4f}")

model.save("butterfly.keras")

# Test model with images I took
test_dir = "D:\\School\\CS505\\FinalProject\\Test_Images"
test_dir = pathlib.Path(test_dir)

test_dict = {
    "ADONIS": test_dir / "adonis.jpg",
    "AMERICAN SNOUT": test_dir / "american snout.jpg",
    "BANDED TIGER MOTH": test_dir / "banded tiger moth.jpg",
    "BECKERS WHITE": test_dir / "beckers white.jpg"
}

X_new = []
y_new = []

for butterfly, image in test_dict.items():
    img = cv2.imread(str(image))
    resized_img = cv2.resize(img, (224, 224))
    X_new.append(resized_img)
    y_new.append(butterfly_labels_dict[butterfly])
print(X_new[0].shape)
X_new = np.array(X_new)
y_new = np.array(y_new)

predictions = model.predict(X_new)
print(len(X_new))
predicted_classes = np.argmax(predictions, axis = 1)
for prediction in range(len(predicted_classes)):
    print(f"Label: {image_labels[y_new[prediction]]}      Prediction: {image_labels[predicted_classes[prediction]]}")