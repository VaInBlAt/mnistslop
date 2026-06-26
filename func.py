import numpy as np

def load_dataset():
    with np.load("mnist.npz") as f:
        x_train = f['x_train'].astype("float32") / 255
        x_train = np.reshape(x_train, (x_train.shape[0], 784))
        y_train = f['y_train']  # оставляем как числа [5, 0, 3, ...]
    return x_train, y_train