from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    try:
        tenure = int(request.form["tenure"])
        monthly = float(request.form["monthly"])
        total = float(request.form["total"])
        senior = int(request.form["senior"])

        if tenure < 0 or monthly < 0 or total < 0:
            return render_template(
                "index.html",
                prediction_text="Invalid input! Values cannot be negative."
            )

        input_data = pd.DataFrame({
            "tenure": [tenure],
            "MonthlyCharges": [monthly],
            "TotalCharges": [total],
            "Contract": [request.form["contract"]],
            "InternetService": [request.form["internet"]],
            "TechSupport": [request.form["tech"]],
            "OnlineSecurity": [request.form["security"]],
            "PaymentMethod": [request.form["payment"]],
            "PaperlessBilling": [request.form["paperless"]],
            "SeniorCitizen": [senior]
        })

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        if prediction == 1:
            result = f"Customer Will Churn ({probability:.2%} Risk)"
        else:
            result = f"Customer Will Stay ({1 - probability:.2%} Confidence)"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)