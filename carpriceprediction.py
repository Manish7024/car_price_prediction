# car_price_prediction.py

# --- Import required libraries ---
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- Load dataset ---
df = pd.read_csv(r"C:\Users\manis\Downloads\CarPrice.csv")


print("✅ Data loaded successfully!")
print(df.head())

# --- Data Preprocessing ---
# Drop columns that are not useful for prediction
df = df.drop(["car_ID", "CarName"], axis=1)

# Encode categorical columns
label_enc = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = label_enc.fit_transform(df[col])

# --- Split data ---
X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- Train model ---
model = LinearRegression()
model.fit(X_train, y_train)

# --- Make predictions ---
y_pred = model.predict(X_test)

# --- Evaluate model ---
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📊 Model Performance:")
print(f"Mean Absolute Error: {mae:.2f}")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.2f}")

# --- Predict price for a new car ---
sample_car = pd.DataFrame({
    'symboling': [1],
    'fueltype': [1],         # 1 for gas (depends on encoding)
    'aspiration': [0],
    'doornumber': [1],
    'carbody': [2],
    'drivewheel': [1],
    'enginelocation': [0],
    'wheelbase': [100],
    'carlength': [180],
    'carwidth': [65],
    'carheight': [54],
    'curbweight': [2500],
    'enginetype': [2],
    'cylindernumber': [4],
    'enginesize': [130],
    'fuelsystem': [2],
    'boreratio': [3.4],
    'stroke': [2.7],
    'compressionratio': [9],
    'horsepower': [110],
    'peakrpm': [5000],
    'citympg': [21],
    'highwaympg': [27]
})

pred_price = model.predict(sample_car)[0]
print(f"\n💰 Predicted Car Price = ${pred_price:,.2f}")
