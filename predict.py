import joblib


def load_model(model_path):
    model = joblib.load(model_path)
    return model


def predict(model, input_data):
    prediction = model.predict([input_data])
    return prediction[0]