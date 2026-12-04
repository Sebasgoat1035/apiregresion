import joblib
import pandas as pd
from fastapi import FastAPI # type: ignore
from pydantic import BaseModel, Field

app = FastAPI(
    title="API Predicción de Precio de Vivienda",
    description="Predice el precio estimado de una vivienda (en millones de COP) según su área en m².",
    version="1.0.0",
)

modelo = joblib.load("modelo_vivienda.pkl")


class ViviendaEntrada(BaseModel):
    area: float = Field(..., gt=0, description="Área de la vivienda en metros cuadrados")


@app.get("/")
def inicio():
    return {
        "estado": "ok",
        "mensaje": "API de predicción de vivienda activa",
        "documentacion": "/docs",
    }


@app.post("/predecir")
def predecir_precio(datos: ViviendaEntrada):
    entrada = pd.DataFrame({"area": [datos.area]})
    prediccion = float(modelo.predict(entrada)[0])
    return {
        "area_m2": datos.area,
        "precio_estimado_millones": round(prediccion, 2),
    }