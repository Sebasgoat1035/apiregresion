import joblib
import pandas as pd
from fastapi import FastAPI # type: ignore
from fastapi.responses import HTMLResponse # type: ignore
from pydantic import BaseModel, Field

app = FastAPI(
    title="API Predicción de Precio de Vivienda",
    description="Predice el precio estimado de una vivienda (en millones de COP) según su área en m².",
    version="1.0.0",
)

modelo = joblib.load("modelo_vivienda.pkl")


class ViviendaEntrada(BaseModel):
    area: float = Field(..., gt=0, description="Área de la vivienda en metros cuadrados")


@app.get("/", response_class=HTMLResponse)
def inicio():
    return """
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Predictor de Vivienda | ML</title>
        <style>
            * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
            body {
                margin: 0; min-height: 100vh; display: grid; place-items: center;
                background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); color: #f8fafc;
                padding: 20px;
            }
            .card {
                background: #1e293b; border: 1px solid #334155; border-radius: 16px;
                padding: 32px; width: 100%; max-width: 420px;
                box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.4);
            }
            h1 { margin: 0 0 8px; font-size: 1.5rem; color: #38bdf8; }
            p { margin: 0 0 24px; color: #94a3b8; font-size: 0.95rem; line-height: 1.5; }
            label { display: block; margin-bottom: 8px; font-weight: 600; font-size: 0.9rem; }
            input {
                width: 100%; padding: 12px 14px; border-radius: 10px; border: 1px solid #475569;
                background: #0f172a; color: #fff; font-size: 1rem; margin-bottom: 16px;
            }
            input:focus { outline: none; border-color: #38bdf8; }
            button {
                width: 100%; padding: 12px; border: none; border-radius: 10px;
                background: #38bdf8; color: #0f172a; font-weight: 700; font-size: 1rem;
                cursor: pointer; transition: background 0.2s;
            }
            button:hover { background: #7dd3fc; }
            .resultado {
                margin-top: 20px; padding: 16px; border-radius: 10px;
                background: #0f172a; border: 1px solid #334155; display: none; text-align: center;
            }
            .resultado span { display: block; color: #94a3b8; font-size: 0.85rem; }
            .resultado strong { display: block; font-size: 1.8rem; color: #4ade80; margin-top: 4px; }
            .links { margin-top: 20px; text-align: center; font-size: 0.85rem; }
            .links a { color: #38bdf8; text-decoration: none; }
            .links a:hover { text-decoration: underline; }
        </style>
    </head>
    <body>
        <div class="card">
            <h1>🏠 Predicción de Vivienda</h1>
            <p>Ingresa el área en metros cuadrados para estimar el valor de la propiedad con nuestro modelo de Regresión Lineal.</p>
            
            <label for="area">Área de la vivienda (m²)</label>
            <input type="number" id="area" placeholder="Ej: 90" min="1" step="any" required>
            
            <button onclick="predecir()">Calcular Precio Estimado</button>
            
            <div class="resultado" id="caja-res">
                <span>Valor estimado de la vivienda</span>
                <strong id="valor-res">$0 Millones</strong>
            </div>

            <div class="links">
                <a href="/docs" target="_blank">Ver documentación Swagger (/docs) →</a>
            </div>
        </div>

        <script>
            async function predecir() {
                const area = parseFloat(document.getElementById('area').value);
                if (!area || area <= 0) {
                    alert("Por favor ingresa un área válida mayor a 0.");
                    return;
                }
                const resp = await fetch('/predecir', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ area: area })
                });
                const data = await resp.json();
                document.getElementById('valor-res').innerText = `$${data.precio_estimado_millones} Millones`;
                document.getElementById('caja-res').style.display = 'block';
            }
        </script>
    </body>
    </html>
    """


@app.post("/predecir")
def predecir_precio(datos: ViviendaEntrada):
    entrada = pd.DataFrame({"area": [datos.area]})
    prediccion = float(modelo.predict(entrada)[0])
    return {
        "area_m2": datos.area,
        "precio_estimado_millones": round(prediccion, 2),
    }