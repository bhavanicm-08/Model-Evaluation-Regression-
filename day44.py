import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

Hours_Studied = np.array([[1], [2], [3], [4], [5]])
Marks = np.array([40, 50, 60, 70, 80])

model = LinearRegression()
model.fit(Hours_Studied, Marks)

y_pred = model.predict(Hours_Studied)

mae = mean_absolute_error(Marks, y_pred)
mse = mean_squared_error(Marks, y_pred)
rmse = np.sqrt(mse)

print("Predicted values:", y_pred)
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
