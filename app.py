from flask import Flask, request, render_template_string, jsonify
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load("churn_model.joblib")

FORM_HTML = """
<!doctype html>
<title>Churn Predictor</title>
<h2>Customer Churn Predictor</h2>
<form action="/predict" method="post">
  Age: <input name="age" type="number" step="1" required><br>
  Plan: <select name="plan">
    <option value="Basic">Basic</option>
    <option value="Plus">Plus</option>
    <option value="Premium">Premium</option>
  </select><br>
  Monthly Charges: <input name="monthly_charges" type="number" step="0.01" required><br>
  Usage Minutes: <input name="usage_minutes" type="number" step="1" required><br>
  Data Usage (GB): <input name="data_usage_gb" type="number" step="0.01" required><br>
  <input type="submit" value="Predict">
</form>
"""

@app.route("/")
def home():
    return render_template_string(FORM_HTML)

@app.route("/predict", methods=["POST"])
def predict():
    data = {
        'age': [int(request.form['age'])],
        'plan': [request.form['plan']],
        'monthly_charges': [float(request.form['monthly_charges'])],
        'usage_minutes': [int(request.form['usage_minutes'])],
        'data_usage_gb': [float(request.form['data_usage_gb'])]
    }
    X_new = pd.DataFrame(data)
    prob = model.predict_proba(X_new)[:,1][0]
    pred = int(model.predict(X_new)[0])
    return render_template_string(
        "<h3>Prediction</h3>"
        "<p>Churn probability: {{prob:.2f}}</p>"
        "<p>Predicted churn: {{pred}}</p>"
        "<a href='/'>Back</a>",
        prob=prob, pred=pred
    )

if __name__ == "__main__":
    app.run(debug=True)
