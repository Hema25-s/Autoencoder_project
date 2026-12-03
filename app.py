import tensorflow as tf
import numpy as np

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
import numpy as np
import os
import uuid

app = Flask(__name__)

# ==========================================
# 1. Define Project Paths
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PARENT_DIR = os.path.dirname(BASE_DIR)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "autoencoder.keras"
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "static",
    "uploads"
)

RESULT_FOLDER = os.path.join(
    BASE_DIR,
    "static",
    "results"
)


OUTPUT_FOLDER = RESULT_FOLDER

# Create directories

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)


# ==========================================
# 2. Load Model Only Once
# ==========================================

print("Loading Autoencoder Model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

MODEL_HEIGHT = model.input_shape[1]
MODEL_WIDTH = model.input_shape[2]

print("Model loaded successfully!")

print("Model Height:", MODEL_HEIGHT)
print("Model Width:", MODEL_WIDTH)


# ==========================================
# 3. Flask Home Route
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    original_image_url = None
    generated_image_url = None

    if request.method == "POST":

        # Get uploaded image

        file = request.files.get("image")

        if file and file.filename:

            # Generate unique filename

            unique_id = uuid.uuid4().hex[:8]

            filename = secure_filename(file.filename)

            original_filename = (
                unique_id + "_" + filename
            )

            original_path = os.path.join(
                UPLOAD_FOLDER,
                original_filename
            )

            # Save uploaded image

            file.save(original_path)

            print("Uploaded image:", original_path)

            # ==================================
            # 4. Load Original Image
            # ==================================

            original_image = tf.keras.utils.load_img(
                original_path
            )

            original_width = original_image.width
            original_height = original_image.height

            print("Original Width:", original_width)
            print("Original Height:", original_height)

            # ==================================
            # 5. Resize Image
            # ==================================

            image = tf.keras.utils.load_img(
                original_path,
                target_size=(MODEL_HEIGHT, MODEL_WIDTH)
            )

            # Convert to NumPy

            image_array = tf.keras.utils.img_to_array(
                image
            )

            image_array = image_array / 255.0

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            print("Input Shape:", image_array.shape)

            # ==================================
            # 6. Generate Image Using Autoencoder
            # ==================================

            prediction = model.predict(
                image_array,
                verbose=0
            )

            print("Prediction Shape:", prediction.shape)

            # ==================================
            # 7. Resize Generated Image
            # ==================================

            prediction = tf.image.resize(
                prediction[0],
                (original_height, original_width)
            )

            # ==================================
            # 8. Generate Unique Output Filename
            # ==================================

            generated_filename = (
                "generated_" + unique_id + ".png"
            )

            # Save outside project folder

            generated_path = os.path.join(
                OUTPUT_FOLDER,
                generated_filename
            )

            

            print("Generated image saved:", generated_path)

            # ==================================
            # 9. Save Image Inside Static Folder
            # ==================================

            web_result_path = os.path.join(
                RESULT_FOLDER,
                generated_filename
            )

            tf.keras.utils.save_img(
                web_result_path,
                prediction
            )

            # ==================================
            # 10. Image URLs for HTML
            # ==================================

            original_image_url = (
                "/static/uploads/" + original_filename
            )

            generated_image_url = (
                "/static/results/" + generated_filename
            )

            print("Image reconstruction completed!")

    # ==========================================
    # 11. Display Images
    # ==========================================

    return render_template(
        "Index.html",
        original_image=original_image_url,
        generated_image=generated_image_url
    )


# ==========================================
# 12. Run Flask Application
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True,
        use_reloader=False
    )