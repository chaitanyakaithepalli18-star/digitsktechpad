"""Download MNIST, clean/process it, train a CNN, and save the model."""
from pathlib import Path
import tensorflow as tf
import pandas as pd
from tensorflow.keras import layers, models
from data_processing import prepare_data

SEED = 42
tf.keras.utils.set_random_seed(SEED)

def build_model():
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, kernel_size=3, activation="relu"),
        layers.MaxPooling2D(pool_size=2),
        layers.Conv2D(64, kernel_size=3, activation="relu"),
        layers.MaxPooling2D(pool_size=2),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(10, activation="softmax")
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    print("Loading MNIST dataset...")
    (raw_x_train, raw_y_train), (raw_x_test, raw_y_test) = tf.keras.datasets.mnist.load_data()

    print("Cleaning and processing images...")
    x_train, y_train, x_val, y_val, x_test, y_test = prepare_data(
        raw_x_train, raw_y_train, raw_x_test, raw_y_test
    )
    print("Shapes:", x_train.shape, x_val.shape, x_test.shape)

    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True
        )
    ]
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=12,
        batch_size=128,
        callbacks=callbacks,
        verbose=1
    )

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {accuracy * 100:.2f}%")

    output_dir = Path(__file__).resolve().parent / "models"
    output_dir.mkdir(exist_ok=True)
    model.save(output_dir / "digit_cnn.keras")

    pd.DataFrame(history.history).to_csv(output_dir / "training_history.csv", index=False)
    print("Saved model to models/digit_cnn.keras")
    print("Saved training history to models/training_history.csv")

if __name__ == "__main__":
    main()