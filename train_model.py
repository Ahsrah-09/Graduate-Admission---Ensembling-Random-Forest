"""Train the Random Forest on graduate_admission.csv and save it as model.joblib."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

df = pd.read_csv("graduate_admission.csv").drop(columns=["Unnamed: 0", "Serial No."])
df.columns = df.columns.str.strip()          # 'LOR ' and 'Chance of Admit ' have trailing spaces

X = df.drop(columns="Chance of Admit")
y = df["Chance of Admit"]
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

model = RandomForestRegressor(random_state=0).fit(x_train, y_train)
rmse = mean_squared_error(y_test, model.predict(x_test)) ** 0.5
print(f"Test RMSE: {rmse:.4f}")

joblib.dump(model, "model.joblib")
print("Saved model.joblib")
