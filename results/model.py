from sklearn.linear_model import LinearRegression
# from Data.inspect_data import X_train, y_train
from Data.inspect_data import X_train, y_train, validation, features

model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained on", len(X_train), "readings")