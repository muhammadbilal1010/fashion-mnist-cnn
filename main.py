"""Fashion-MNIST Classification with a CNN (Keras)."""
import numpy as np
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def build_model():
    model = keras.Sequential([
        keras.layers.Input(shape=(28, 28, 1)),
        keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


if __name__ == "__main__":
    (X_train, y_train), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()
    X_train = X_train.astype("float32").reshape(-1, 28, 28, 1) / 255.0
    X_test = X_test.astype("float32").reshape(-1, 28, 28, 1) / 255.0
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    model = build_model()
    model.summary()
    model.fit(X_train, y_train, epochs=10, batch_size=128,
              validation_split=0.1)
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {acc:.4f} (loss {loss:.4f})")
    pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print(classification_report(y_test, pred, target_names=CLASS_NAMES, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, pred))
