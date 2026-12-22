

# Importing required libraries
from flask import Flask, render_template, request
import pickle
import pandas as pd

# Creating Flask application
application = Flask(__name__)
app = application


# Loading saved models
scaler = pickle.load(open("Scaler.pkl", "rb"))
model = pickle.load(open("Linear.pkl", "rb"))

# Actual feature names
feature_names = [
    'Temperature',
    'RH',
    'Ws',
    'Rain',
    'FFMC',
    'DMC',
    'ISI',
    'Classes',
    'Region'
]

# Home page
@app.route("/")
def home():
    return render_template("index.html", prediction=None, error=None)


# Prediction page
@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Getting input values from webpage
        input_values = [
            float(request.form[feature])
            for feature in feature_names
        ]

        # Converting input into DataFrame
        test_data = pd.DataFrame(
            [input_values],
            columns=feature_names
        )

        # Scaling input data
        test_data_scaled = scaler.transform(test_data)

        # Making prediction
        prediction = model.predict(test_data_scaled)

        # Displaying prediction
        return render_template(
            "index.html",
            prediction=round(float(prediction[0]), 4),
            error=None
        )

    except Exception as e:

        return render_template(
            "index.html",
            prediction=None,
            error=str(e)
        )


# Running Flask application
if __name__ == "__main__":
    app.run(debug=True)


