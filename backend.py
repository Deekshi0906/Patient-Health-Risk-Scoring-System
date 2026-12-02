def calculate_risk(patient):
    score = 0
    reasons = []

    # AGE
    if patient["age"] > 60:
        score += 20
        reasons.append("High Age risk (+20)")
    elif patient["age"] > 40:
        score += 10
        reasons.append("Moderate Age risk (+10)")

    # BLOOD PRESSURE
    if patient["bp"] > 140:
        score += 20
        reasons.append("High Blood Pressure (+20)")

    # BLOOD SUGAR
    if patient["blood_sugar"] > 180:
        score += 20
        reasons.append("High Blood Sugar (+20)")

    # BMI
    if patient["bmi"] > 30:
        score += 10
        reasons.append("High BMI (+10)")

    # SMOKING
    if patient["smoking"] == 1:
        score += 15
        reasons.append("Smoking habit (+15)")

    # DIABETES
    if patient["diabetes"] == 1:
        score += 15
        reasons.append("Diabetes condition (+15)")

    return score, reasons
def risk_level(score):
    if score < 30:
        return "Low Risk"
    elif score < 60:
        return "Medium Risk"
    else:
        return "High Risk"

def get_recommendation(score):
    if score < 30:
        return "Maintain healthy lifestyle 👍"
    elif score < 60:
        return "Start exercise + diet control ⚠️"
    else:
        return "Immediate doctor consultation required 🚨"
import csv
import os

def save_patient_data(patient, score, level):
    file_exists = os.path.isfile("data.csv")

    # 🔥 IMPORTANT: force UTF-8 encoding
    with open("data.csv", "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "age","bp","blood_sugar","bmi",
                "smoking","diabetes","score","risk_level"
            ])

        # 🚫 REMOVE EMOJIS SAFELY
        clean_level = level.replace("🟢","").replace("🟡","").replace("🔴","").strip()

        writer.writerow([
            patient["age"],
            patient["bp"],
            patient["blood_sugar"],
            patient["bmi"],
            patient["smoking"],
            patient["diabetes"],
            score,
            clean_level
        ])