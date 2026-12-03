import tensorflow as tf
import numpy as np
import mlflow
import mlflow.tensorflow
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(BASE_DIR, "dataset")

MODEL_PATH = os.path.join(
    BASE_DIR,
    "autoencoder.keras"
)


def train_model_with_new_image(image_path=None):

    # =================================
    # 1. Load Multiple Images
    # =================================

    dataset = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        labels=None,
        image_size=(128, 128),
        batch_size=16,
        color_mode="rgb",
        shuffle=True
    )

    # Normalize images
    dataset = dataset.map(
        lambda x: (x / 255.0, x / 255.0)
    )

    print("Dataset loaded successfully!")

    # =================================
    # 2. Build Autoencoder
    # =================================

    model = tf.keras.Sequential([

        tf.keras.layers.Input(
            shape=(128, 128, 3)
        ),

        # Encoder

        tf.keras.layers.Conv2D(
            32, 3,
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D(2),

        tf.keras.layers.Conv2D(
            16, 3,
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D(2),

        tf.keras.layers.Conv2D(
            8, 3,
            activation="relu",
            padding="same"
        ),

        # Decoder

        tf.keras.layers.UpSampling2D(2),

        tf.keras.layers.Conv2D(
            16, 3,
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.UpSampling2D(2),

        tf.keras.layers.Conv2D(
            32, 3,
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.Conv2D(
            3, 3,
            activation="sigmoid",
            padding="same"
        )

    ])

    # =================================
    # 3. Compile Model
    # =================================

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="mse"
    )

    # =================================
    # 4. MLflow Tracking
    # =================================

    mlflow.set_experiment(
        "Image_Autoencoder"
    )

    epochs = 30

    with mlflow.start_run(
        run_name="Multi_Image_Autoencoder"
    ):

        mlflow.log_param("model", "CNN_Autoencoder")
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("optimizer", "adam")
        mlflow.log_param("image_size", "128x128")

        # =================================
        # 5. Train Model
        # =================================

        history = model.fit(
            dataset,
            epochs=epochs,
            verbose=1
        )

        final_loss = history.history["loss"][-1]

        mlflow.log_metric(
            "final_loss",
            float(final_loss)
        )

        # Save model
        model.save(MODEL_PATH)

        mlflow.tensorflow.log_model(
            model,
            name="autoencoder"
        )

        print("Training completed!")
        print("Final Loss:", final_loss)

    print("Model saved:", MODEL_PATH)

    return model


if __name__ == "__main__":

    train_model_with_new_image()