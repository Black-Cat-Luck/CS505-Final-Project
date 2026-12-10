import tensorflow
from tensorflow import keras
import PIL.Image as Image
import numpy as np
import cv2
import pathlib

from train_model import image_labels

'''
Test specific image:
Add image to the project folder
Set image_dir to the path to the project folder
Enter file name in the filename variable
Run the cell
'''

filename = "atala.jpg" # Find the image

image_dir = "D:\\School\\CS505\\FinalProject"
image_dir = pathlib.Path(image_dir)

image_location = image_dir / filename

img = cv2.imread(str(image_location)) # Format the image
resized_img = [cv2.resize(img, (224, 224))]

resized_img = np.array(resized_img)

model = tf.keras.models.load_model("butterfly.keras")

prediction = model.predict(resized_img) # Predict image label
predicted_class = np.argmax(prediction, axis = 1)
print(predicted_class)
print(f"This is most likely the {image_labels[predicted_class[0]]}")
im = Image.open(image_location)