import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import numpy as np
import matplotlib.pyplot as plt

class FashionMNISTClassifier:
    def __init__(self, input_shape=(28,28,1), num_classes=10, learning_rate=1e-3):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.lr = learning_rate
        self.model = None
        self.history = None
        self.x_train = None
        self.y_train = None
        self.x_test = None
        self.y_test = None

    def prepare_data(self):
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
        x_train = np.expand_dims(x_train, -1)
        x_test = np.expand_dims(x_test, -1)
        self.x_train, self.y_train, self.x_test, self.y_test = x_train, y_train, x_test, y_test
        return (self.x_train, self.y_train), (self.x_test, self.y_test)

    def build_model(self):
        inp = layers.Input(shape=self.input_shape)
        x = layers.Conv2D(32, 3, activation='relu', padding='same')(inp)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPool2D()(x)
        x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPool2D()(x)
        x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        out = layers.Dense(self.num_classes, activation='softmax')(x)
        self.model = models.Model(inputs=inp, outputs=out)
        return self.model

    def compile(self):
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=self.lr),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

    def train(self, epochs=5, batch_size=128, validation_split=0.1):
        self.history = self.model.fit(
            self.x_train,
            self.y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=2
        )
        return self.history

    def evaluate(self):
        return self.model.evaluate(self.x_test, self.y_test, verbose=2)

    def predict(self, images):
        images = np.array(images).astype('float32') / 255.0
        if images.ndim == 2:
            images = np.expand_dims(images, axis=(0, -1))
        if images.ndim == 3 and images.shape[-1] != 1:
            images = np.expand_dims(images, -1)
        preds = self.model.predict(images)
        return np.argmax(preds, axis=-1)

    def save(self, path):
        self.model.save(path)

    def plot_history(self):
        if self.history is None:
            return
        h = self.history.history
        plt.figure()
        plt.plot(h['loss'])
        plt.plot(h['val_loss'])
        plt.title('Loss')
        plt.xlabel('Epoch')
        plt.legend(['train', 'val'])
        plt.show()

        plt.figure()
        plt.plot(h['accuracy'])
        plt.plot(h['val_accuracy'])
        plt.title('Accuracy')
        plt.xlabel('Epoch')
        plt.legend(['train', 'val'])
        plt.show()

if __name__ == "__main__":
    clf = FashionMNISTClassifier()
    clf.prepare_data()
    clf.build_model()
    clf.compile()
    clf.train(epochs=5, batch_size=128)
    eval_res = clf.evaluate()
    print("Test loss, Test accuracy:", eval_res)
    clf.plot_history()