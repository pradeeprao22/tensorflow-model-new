import tensorflow as tf

model = None

def load_model():
    global model
    if model is None:
        model = tf.keras.models.load_model("model/mnist_model.keras")
    return model