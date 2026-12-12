"""
Genera la serie SINTÉTICA de precios usada en el proyecto.

Proceso generador (conocido): AR(1)-GARCH(1,1) con innovaciones t de Student.
Se conocen los parámetros verdaderos, así que se puede comprobar si el
modelo los recupera. Semilla fija: el resultado es reproducible.

Uso (desde la raíz del repositorio):
    python src/generar_datos.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from modelos import simular_ar1_garch

PARAMETROS = {"n": 2500, "c": 0.03, "phi": 0.10, "omega": 0.02,
              "alpha": 0.08, "beta": 0.90, "nu": 6, "semilla": 123}

if __name__ == "__main__":
    raiz = os.path.join(os.path.dirname(__file__), "..")
    r, sigma = simular_ar1_garch(**PARAMETROS)          # rendimientos en %
    fechas = pd.bdate_range("2015-01-01", periods=PARAMETROS["n"])
    precio = 100 * np.exp(np.cumsum(r) / 100)           # precio inicial aprox. 100
    pd.DataFrame({"Date": fechas, "Close": precio.round(4)}).to_csv(
        os.path.join(raiz, "data", "precios_sinteticos.csv"), index=False)
    pd.DataFrame({"Date": fechas, "sigma_verdadera": sigma.round(6)}).to_csv(
        os.path.join(raiz, "data", "volatilidad_verdadera.csv"), index=False)
    with open(os.path.join(raiz, "data", "parametros_verdaderos.json"), "w") as f:
        json.dump(PARAMETROS, f, indent=2)
    print("Listo: data/precios_sinteticos.csv,",
          "data/volatilidad_verdadera.csv y data/parametros_verdaderos.json")
