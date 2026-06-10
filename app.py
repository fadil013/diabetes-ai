from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

scaler = pickle.load(open('scaler.pkl', 'rb'))
lr = pickle.load(open('lr.pkl', 'rb'))


def get_risk_level(val, low, high):
    if val < low:
        return "low"
    elif val > high:
        return "high"
    return "normal"


@app.route('/')
def index():
    return render_template("index.html")


@app.route('/result', methods=['POST'])
def result():
    age = int(request.form.get("Age"))
    glucose = int(request.form.get("Glucose"))
    bp = int(request.form.get("BloodPressure"))
    insulin = int(request.form.get("Insulin"))
    bmi = float(request.form.get("BMI"))
    skin = int(request.form.get("SkinThickness"))
    dpf = float(request.form.get("DiabetesPedigreeFunction"))

    data = np.array([[glucose, bp, skin, insulin, bmi, dpf, age]])
    scaled = scaler.transform(data)
    pred = int(lr.predict(scaled)[0])
    prob = lr.predict_proba(scaled)[0]
    risk_pct = round(prob[1] * 100, 1)

    # Per-factor analysis
    factors = [
        {
            "name": "Glucose",
            "value": glucose,
            "unit": "mg/dL",
            "normal": "70 – 100",
            "status": get_risk_level(glucose, 70, 100),
            "weight": 35,
            "icon": "🩸"
        },
        {
            "name": "BMI",
            "value": bmi,
            "unit": "kg/m²",
            "normal": "18.5 – 24.9",
            "status": get_risk_level(bmi, 18.5, 24.9),
            "weight": 25,
            "icon": "⚖️"
        },
        {
            "name": "Blood Pressure",
            "value": bp,
            "unit": "mm Hg",
            "normal": "60 – 80",
            "status": get_risk_level(bp, 60, 80),
            "weight": 15,
            "icon": "💓"
        },
        {
            "name": "Insulin",
            "value": insulin,
            "unit": "μU/ml",
            "normal": "16 – 166",
            "status": get_risk_level(insulin, 16, 166),
            "weight": 15,
            "icon": "💉"
        },
        {
            "name": "Age",
            "value": age,
            "unit": "years",
            "normal": "< 45",
            "status": "high" if age >= 45 else "normal",
            "weight": 10,
            "icon": "🎂"
        },
    ]

    # BMI category
    if bmi < 18.5:
        bmi_cat = "Underweight"
    elif bmi < 25:
        bmi_cat = "Normal"
    elif bmi < 30:
        bmi_cat = "Overweight"
    else:
        bmi_cat = "Obese"

    # Recommendations
    recs = []
    if glucose > 100:
        recs.append(("🩸", "High Glucose", "Reduce sugar and refined carb intake. Consider a glucose tolerance test."))
    if bmi > 24.9:
        recs.append(("⚖️", "Elevated BMI", "Regular exercise and a calorie-controlled diet can significantly lower diabetes risk."))
    if bp > 80:
        recs.append(("💓", "High Blood Pressure", "Reduce sodium intake, exercise regularly, and monitor your BP weekly."))
    if dpf > 0.5:
        recs.append(("🧬", "Genetic Risk Factor", "Family history increases risk — annual screening is recommended."))
    if age >= 45:
        recs.append(("🎂", "Age Risk Factor", "Annual diabetes screening is recommended for adults over 45."))
    if not recs:
        recs.append(("✅", "Keep It Up", "Your values are within healthy ranges. Maintain your current lifestyle."))

    return render_template('result.html',
        prediction="indicates" if pred == 1 else "does_not_indicate",
        risk_pct=risk_pct,
        age=age, glucose=glucose, bp=bp, insulin=insulin,
        bmi=bmi, skin=skin, dpf=dpf,
        bmi_cat=bmi_cat,
        factors=factors,
        recs=recs
    )


if __name__ == '__main__':
    app.run(debug=True)
