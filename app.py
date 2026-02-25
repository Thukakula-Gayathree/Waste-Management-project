import tensorflow as tf
import numpy as np
from flask import Flask, render_template, request, url_for
from tensorflow.keras.preprocessing import image
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

model = tf.keras.models.load_model("waste_model_v2.h5")

# ✅ MUST MATCH FOLDER ORDER
classes = ['hazardous', 'organic', 'recyclable']

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['file']
        filename = secure_filename(file.filename)
        path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(path)

        img = image.load_img(path, target_size=(224, 224))
        img_arr = image.img_to_array(img) / 255.0
        img_arr = np.expand_dims(img_arr, axis=0)

        preds = model.predict(img_arr)[0]
        prediction = classes[np.argmax(preds)]

        confidence = {
            classes[i]: round(float(preds[i]) * 100, 2)
            for i in range(len(classes))
        }

        return render_template(
            "result.html",
            prediction=prediction,
            confidence=confidence,
            image_url=url_for('static', filename=f"uploads/{filename}")
        )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
