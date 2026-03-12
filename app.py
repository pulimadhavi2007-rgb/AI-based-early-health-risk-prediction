from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load all models
heart_model = joblib.load("models/heart_disease_model.pkl")
diabetes_model = joblib.load("models/diabetes_model.pkl")
obesity_model = joblib.load("models/obesity_model.pkl")
metabolic_model = joblib.load("models/metabolic_syndrome_model.pkl")
hypertension_model = joblib.load("models/hypertension_model.pkl")

def get_risk(pred):
    return "High Risk" if pred == 1 else "Low Risk"

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    age = float(request.form["age"])
    bmi = float(request.form["bmi"])
    bp = float(request.form["bp"])
    glucose = float(request.form["glucose"])
    cholesterol = float(request.form["cholesterol"])

    data = np.array([[age, bmi, bp, glucose, cholesterol]])

    results = {
        "Heart Disease": get_risk(heart_model.predict(data)[0]),
        "Diabetes": get_risk(diabetes_model.predict(data)[0]),
        "Obesity": get_risk(obesity_model.predict(data)[0]),
        "Metabolic Syndrome": get_risk(metabolic_model.predict(data)[0]),
        "Hypertension": get_risk(hypertension_model.predict(data)[0])
    }

    return render_template("result.html", results=results)

if __name__ == "__main__":
    app.run(debug=True)