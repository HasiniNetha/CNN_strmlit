import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

model = load_model(
    "models/final_weather_model.keras"
)

with open(
    "models/class_names.pkl",
    "rb"
) as f:

    class_names = pickle.load(f)

def predict_weather(img_path):

    img = image.load_img(
        img_path,
        target_size=(224,224)
    )

    img_array = image.img_to_array(img)

    img_array = img_array.astype(
        "float32"
    ) / 255.0

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    prediction = model.predict(
        img_array,
        verbose=0
    )

    idx = np.argmax(
        prediction
    )

    label = class_names[idx]

    confidence = float(
        prediction[0][idx]
    )

    return label, confidence