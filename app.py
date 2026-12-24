import os

import joblib
import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "knn_model.pkl"))

PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>House Price Predictor</title>
  <style>
* { box-sizing: border-box; margin: 0; padding: 0; }

body {
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  background: linear-gradient(135deg, #1e3a8a, #0f766e);
  color: #1f2937;
  min-height: 100vh;
  display: grid;
  place-items: center;
  padding: 24px 16px;
}

.card {
  width: 100%;
  max-width: 640px;
  background: #fff;
  border-radius: 16px;
  padding: 32px;
  box-shadow: 0 20px 45px rgba(0, 0, 0, 0.25);
}

h1 { font-size: 1.8rem; text-align: center; }
.subtitle { text-align: center; color: #6b7280; margin: 8px 0 24px; }

form {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 16px;
}

.field { display: flex; flex-direction: column; gap: 6px; }
label { font-size: 0.9rem; font-weight: 600; }

input {
  padding: 10px 12px;
  border: 1px solid #d1d5db;
  border-radius: 8px;
  font-size: 1rem;
}

input:focus { outline: 2px solid #0f766e; border-color: transparent; }

button {
  grid-column: 1 / -1;
  padding: 12px;
  border: 0;
  border-radius: 8px;
  background: #0f766e;
  color: #fff;
  font-size: 1rem;
  font-weight: 600;
  cursor: pointer;
}

button:hover { background: #115e59; }

.result, .error {
  margin-top: 20px;
  padding: 16px;
  border-radius: 8px;
  text-align: center;
}

.result { background: #ecfdf5; color: #065f46; }
.result strong { display: block; font-size: 2rem; margin-top: 4px; }
.error { background: #fef2f2; color: #991b1b; }

@media (max-width: 520px) {
  form { grid-template-columns: 1fr; }
  .card { padding: 24px 18px; }
}
  </style>
</head>
<body>
  <main class="card">
    <h1>House Price Predictor</h1>
    <p class="subtitle">Enter the house details to get an estimated price.</p>

    <form method="post">
      {% for name, label, low, high, step in fields %}
      <div class="field">
        <label for="{{ name }}">{{ label }}</label>
        <input type="number" id="{{ name }}" name="{{ name }}"
               min="{{ low }}" max="{{ high }}" step="{{ step }}"
               placeholder="{{ low }} - {{ high }}"
               value="{{ form.get(name, '') }}" required>
      </div>
      {% endfor %}
      <button type="submit">Predict price</button>
    </form>

    {% if prediction %}
    <div class="result">
      <span>Estimated price</span>
      <strong>{{ prediction }}</strong>
    </div>
    {% endif %}

    {% if error %}
    <div class="error">{{ error }}</div>
    {% endif %}
  </main>
</body>
</html>
"""

# name, label, min, max, step  (ranges match the training data)
FIELDS = [
    ("Square_Footage", "Square footage", 500, 5000, 1),
    ("Num_Bedrooms", "Bedrooms", 1, 5, 1),
    ("Num_Bathrooms", "Bathrooms", 1, 3, 1),
    ("Year_Built", "Year built", 1950, 2022, 1),
    ("Lot_Size", "Lot size (acres)", 0.5, 5, 0.01),
    ("Garage_Size", "Garage size (cars)", 0, 2, 1),
    ("Neighborhood_Quality", "Neighborhood quality (1-10)", 1, 10, 1),
]


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            values = {}
            for name, label, low, high, step in FIELDS:
                value = float(request.form[name])
                if not low <= value <= high:
                    raise ValueError(f"{label} must be between {low} and {high}.")
                if step == 1 and not value.is_integer():
                    raise ValueError(f"{label} must be a whole number.")
                values[name] = value

            price = model.predict(pd.DataFrame([values]))[0]
            prediction = f"{price:,.0f}"
        except KeyError:
            error = "Please fill in every field."
        except ValueError as exc:
            error = str(exc)

    return render_template_string(
        PAGE,
        fields=FIELDS,
        form=request.form,
        prediction=prediction,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=False)