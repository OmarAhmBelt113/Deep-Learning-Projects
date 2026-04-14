import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os
import random
from tensorflow.keras.preprocessing import image

# 1. Configuration & Load Model
model_path = 'efficientnetb0_cats_vs_dogs.keras'
test_images_dir = "test_images/" 

model = tf.keras.models.load_model(model_path)

def predict_random_image(directory):
    # Get a list of all files in the directory
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    file_list = [f for f in os.listdir(directory) if f.lower().endswith(valid_extensions)]
    
    if not file_list:
        print(f"No valid images found in {directory}")
        return

    # Pick a random filename
    random_filename = random.choice(file_list)
    img_path = os.path.join(directory, random_filename)
    
    print(f"Testing on: {random_filename}")

    # Preprocessing
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
    
    # Get prediction
    prediction = model.predict(img_array)
    
    # Determine Label
    if prediction[0][0] > 0.5:
        label = f"DOG ({prediction[0][0]*100:.2f}%)"
    else:
        label = f"CAT ({(1-prediction[0][0])*100:.2f}%)"
        
    # Display the result
    plt.imshow(img)
    plt.title(f"File: {random_filename}\nPrediction: {label}")
    plt.axis('off')
    plt.show()

# Run the random prediction
for i in range(5):
    predict_random_image(test_images_dir)
