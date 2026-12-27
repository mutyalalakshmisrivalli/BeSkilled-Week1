import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv("house_prices.csv")

print("First 10 Rows:")
print(df.head(10))

X = df[["Area"]]
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = r2_score(y_test, predictions)

print("Model Accuracy:", accuracy)

area = float(input("Enter house area: "))
price = model.predict(pd.DataFrame({"Area": [area]}))

print("Predicted House Price:", round(price[0], 2))
