import joblib
import pandas as pd
import math

# Load trained model
model = joblib.load("models/house_price_model.pkl")

print("HOUSE PRICE PREDICTION SYSTEM")
print("-" * 40)

try:
    income = float(
        input("Enter annual median household income ($): ")
    )

    if not math.isfinite(income) or income <= 0:
        raise ValueError("Enter a valid positive income.")

    features = pd.DataFrame({
        "MedInc": [income / 10000]
    })

    prediction = model.predict(features)[0]

    print(f"\nEstimated house value: ${prediction * 100000:,.2f}")

except ValueError as error:
    print("Invalid input:", error)