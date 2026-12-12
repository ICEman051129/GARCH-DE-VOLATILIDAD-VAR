"""
Validación Monte Carlo del estimador GARCH(1,1)-t implementado en modelos.py.

Se simulan R series con parámetros conocidos, se estima el modelo en cada una
y se mide el sesgo y el error cuadrático medio de las estimaciones.

Uso (desde la raíz del repositorio):
    python src/validacion_montecarlo.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from modelos import ajustar_arma, ajustar_garch, simular_ar1_garch

R, N = 200, 2500
VERDAD = {"omega": 0.02, "alpha": 0.08, "beta": 0.90, "nu": 6.0}

if __name__ == "__main__":
    est = []
    for i in range(R):
        r, _ = simular_ar1_garch(N, c=0.03, phi=0.10, semilla=1000 + i, **VERDAD)
        e = ajustar_arma(r, 1, 0)["residuos"]
        est.append(ajustar_garch(e, "t")["par"])
    est = np.array(est)
    verdad = np.array(list(VERDAD.values()))
    tabla = pd.DataFrame({
        "parametro": list(VERDAD),
        "verdadero": verdad,
        "media_estimada": est.mean(axis=0),
        "sesgo": est.mean(axis=0) - verdad,
        "desv_est": est.std(axis=0, ddof=1),
        "RMSE": np.sqrt(np.mean((est - verdad) ** 2, axis=0)),
    })
    print(f"Monte Carlo: {R} series de {N} observaciones\n")
    print(tabla.round(4).to_string(index=False))
    tabla.round(4).to_csv(os.path.join(os.path.dirname(__file__), "..", "resultados",
                                       "validacion_montecarlo.csv"), index=False)
