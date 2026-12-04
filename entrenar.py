import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Datos históricos: área (m²) y precio (millones de pesos)
datos = {
    "area": [40, 50, 60, 70, 80],
    "precio": [100, 125, 150, 175, 200]
}
df = pd.DataFrame(datos)

# 2. Variables de entrada (2D) y objetivo
X = df[["area"]]
y = df["precio"]

# 3. Crear y entrenar el modelo
modelo = LinearRegression()
modelo.fit(X, y)

# 4. Verificar métricas y predicción de prueba (90 m²)
y_pred = modelo.predict(X)
pred_90 = modelo.predict(pd.DataFrame({"area": [90]}))[0]

print("Pendiente:", round(modelo.coef_[0], 4))
print("Intercepto:", round(modelo.intercept_, 4))
print("R2:", round(r2_score(y, y_pred), 4))
print("MAE:", round(mean_absolute_error(y, y_pred), 4))
print("Predicción para 90 m² (millones):", round(float(pred_90), 2))

# 5. Guardar el modelo entrenado en .pkl
joblib.dump(modelo, "modelo_vivienda.pkl")
print("Modelo guardado como modelo_vivienda.pkl")