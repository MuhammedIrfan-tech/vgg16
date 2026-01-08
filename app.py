import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image



def load_model():
    model = tf.keras.models.load_model("cat_dog_vgg16.h5",compile=False)
    return model

model = load_model()


st.title("🐱🐶 Cat vs Dog Classification")
st.write("Upload an image and the CNN model will predict whether it is a **Cat** or a **Dog**.")


uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

def preprocess_image(image):
    image = image.resize((224, 224))  
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    

    if st.button("Predict"):
        processed_image = preprocess_image(image)
        prediction = model.predict(processed_image)

        class_label = "Dog 🐶" if prediction[0][0] > 0.5 else "Cat 🐱"
        confidence = prediction[0][0] if prediction[0][0] > 0.5 else 1 - prediction[0][0]

        st.success(f"Prediction: **{class_label}**")
        st.info(f"Confidence: **{confidence * 100:.2f}%**")
