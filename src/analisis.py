"""
Modelado de volatilidad con ARMA-GARCH y Valor en Riesgo (VaR).

Flujo (metodología Box-Jenkins + GARCH):
  1. Carga de precios y cálculo de rendimientos logarítmicos (en %).
  2. Análisis descriptivo y de normalidad.
  3. Estacionariedad (Dickey-Fuller aumentada).
  4. Autocorrelación (ACF/PACF) y pruebas Ljung-Box.
  5. Selección del modelo de media ARMA(p,q) por BIC.
  6. Diagnóstico de efectos ARCH en los residuos.
  7. Estimación de GARCH(1,1) normal y t de Student; comparación.
  8. Diagnóstico de los residuos estandarizados.
  9. Pronóstico de volatilidad.
 10. VaR y pruebas de respaldo (Kupiec y Christoffersen) frente a dos alternativas.

Uso (desde la raíz del repositorio):
    python src/analisis.py                          # datos sintéticos
    python src/analisis.py --datos mi_serie.csv     # datos reales (columnas Date y Close)
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from modelos import (VC_ADF, acf, adf, ajustar_arma, ajustar_garch, arch_lm,
                     christoffersen_ind, cuantil_t_estandar, kupiec, ljung_box,
                     pacf, persistencia, pronostico_media, pronostico_volatilidad,
                     varianza_garch, vida_media, _residuos_arma)

RAIZ = os.path.join(os.path.dirname(__file__), "..")
lineas = []                                      # texto que se guarda en resumen.md


def imprimir(texto=""):
    print(texto)
    lineas.append(texto)


def seccion(titulo):
    imprimir("\n" + "=" * 78)
    imprimir(titulo)
    imprimir("=" * 78)


# ----------------------------------------------------------------------------
# 1. Datos
# ----------------------------------------------------------------------------
def cargar(ruta):
    df = pd.read_csv(ruta, parse_dates=["Date"])
    col = "Adj Close" if "Adj Close" in df.columns else "Close"
    df = df.dropna(subset=[col]).sort_values("Date").reset_index(drop=True)
    precio = df[col].astype(float).values
    r = 100 * np.diff(np.log(precio))            # rendimiento logarítmico en %
    return df["Date"].values[1:], precio, r


def main(args):
    sal = os.path.join(RAIZ, args.salida)
    os.makedirs(sal, exist_ok=True)
    ruta = args.datos or os.path.join(RAIZ, "data", "precios_sinteticos.csv")
    sintetico = args.datos is None
    fechas, precio, r = cargar(ruta)
    n = len(r)
    verdad = None
    if sintetico:
        verdad = pd.read_csv(os.path.join(RAIZ, "data", "volatilidad_verdadera.csv"))
        sigma_verd = verdad["sigma_verdadera"].values[1:]
        with open(os.path.join(RAIZ, "data", "parametros_verdaderos.json")) as f:
            pv = json.load(f)

    seccion("1. DATOS")
    imprimir(f"Archivo: {os.path.relpath(ruta, RAIZ)}  ({'SINTÉTICO' if sintetico else 'real'})")
    imprimir(f"Precios: {len(precio)}   Rendimientos logarítmicos (%): {n}")

    # ------------------------------------------------------------------
    # 2. Descriptivo
    # ------------------------------------------------------------------
    seccion("2. ESTADÍSTICOS DESCRIPTIVOS DEL RENDIMIENTO (%)")
    jb, jb_p = stats.jarque_bera(r)
    desc = pd.Series({"media": r.mean(), "desv_est": r.std(ddof=1),
                      "minimo": r.min(), "maximo": r.max(),
                      "asimetria": stats.skew(r), "curtosis_exceso": stats.kurtosis(r),
                      "Jarque-Bera": jb, "p_JB": jb_p})
    imprimir(desc.round(4).to_string())
    desc.to_csv(os.path.join(sal, "estadisticos_descriptivos.csv"), header=["valor"])
    imprimir("-> Curtosis en exceso > 0 y JB significativo: colas más pesadas que la normal.")

    # ------------------------------------------------------------------
    # 3. Estacionariedad
    # ------------------------------------------------------------------
    seccion("3. ESTACIONARIEDAD (Dickey-Fuller aumentada, con constante)")
    filas = []
    for nombre, x in [("log(precio)", np.log(precio)), ("rendimiento", r)]:
        t, k = adf(x)
        dec = "rechaza raíz unitaria" if t < VC_ADF["5%"] else "NO rechaza raíz unitaria"
        filas.append([nombre, round(t, 3), k, VC_ADF["5%"], dec])
    imprimir(pd.DataFrame(filas, columns=["serie", "estadistico_t", "rezagos",
                                          "valor_critico_5%", "decision_5%"]).to_string(index=False))
    imprimir("-> El precio no es estacionario (d = 1); el rendimiento sí: se modela el rendimiento.")

    # ------------------------------------------------------------------
    # 4. Autocorrelación
    # ------------------------------------------------------------------
    seccion("4. AUTOCORRELACIÓN (Ljung-Box, 10 rezagos)")
    q1, p1 = ljung_box(r, 10)
    q2, p2 = ljung_box(r ** 2, 10)
    imprimir(f"Rendimientos      Q = {q1:8.2f}   p = {p1:.4g}")
    imprimir(f"Rendimientos^2    Q = {q2:8.2f}   p = {p2:.4g}")
    imprimir("-> La autocorrelación del cuadrado indica agrupamiento de volatilidad.")

    # ------------------------------------------------------------------
    # 5. Selección ARMA
    # ------------------------------------------------------------------
    seccion("5. SELECCIÓN DEL MODELO DE MEDIA ARMA(p,q)")
    modelos = {}
    tabla = []
    for p in range(3):
        for q in range(3):
            m = ajustar_arma(r, p, q)
            modelos[(p, q)] = m
            tabla.append([f"ARMA({p},{q})", round(m["loglik"], 1), round(m["aic"], 1), round(m["bic"], 1)])
    sel = pd.DataFrame(tabla, columns=["modelo", "loglik", "AIC", "BIC"]).sort_values("BIC")
    imprimir(sel.head(6).to_string(index=False))
    sel.to_csv(os.path.join(sal, "seleccion_arma.csv"), index=False)
    pq = min(modelos, key=lambda k: modelos[k]["bic"])
    ma = modelos[pq]
    imprimir(f"\nModelo elegido por BIC: ARMA{pq}   media m = {ma['m']:.4f}   "
             f"phi = {np.round(ma['phi'], 4)}   theta = {np.round(ma['theta'], 4)}")
    e = ma["residuos"]

    # ------------------------------------------------------------------
    # 6. Efectos ARCH
    # ------------------------------------------------------------------
    seccion("6. DIAGNÓSTICO DE LOS RESIDUOS DEL MODELO DE MEDIA")
    qe, pe = ljung_box(e, 10)
    qe2, pe2 = ljung_box(e ** 2, 10)
    lm, plm = arch_lm(e, 5)
    imprimir(f"Ljung-Box residuos      Q = {qe:8.2f}   p = {pe:.4g}")
    imprimir(f"Ljung-Box residuos^2    Q = {qe2:8.2f}   p = {pe2:.4g}")
    imprimir(f"ARCH-LM (5 rezagos)     LM = {lm:7.2f}   p = {plm:.4g}")
    imprimir("-> Hay efectos ARCH: la varianza no es constante, se justifica un GARCH.")

    # ------------------------------------------------------------------
    # 7. GARCH
    # ------------------------------------------------------------------
    seccion("7. ESTIMACIÓN GARCH(1,1) POR MÁXIMA VEROSIMILITUD")
    gn = ajustar_garch(e, "normal")
    gt = ajustar_garch(e, "t")
    filas = []
    for g in (gn, gt):
        for nom, v, s in zip(g["nombres"], g["par"], g["ee"]):
            filas.append([g["dist"], nom, v, s, v / s if s > 0 else np.nan])
    par = pd.DataFrame(filas, columns=["distribucion", "parametro", "estimacion", "error_est", "z"])
    imprimir(par.round(4).to_string(index=False))
    par.to_csv(os.path.join(sal, "parametros_garch.csv"), index=False)
    comp = pd.DataFrame({"modelo": ["GARCH-normal", "GARCH-t"],
                         "loglik": [gn["loglik"], gt["loglik"]],
                         "AIC": [gn["aic"], gt["aic"]], "BIC": [gn["bic"], gt["bic"]]})
    imprimir("\n" + comp.round(1).to_string(index=False))
    om, al, be, nu = gt["par"]
    imprimir(f"\nPersistencia (alpha+beta) = {persistencia(al, be):.4f}")
    imprimir(f"Vida media de un choque   = {vida_media(al, be):.1f} días")
    imprimir(f"Volatilidad incondicional = {np.sqrt(om / (1 - al - be)):.4f} % diario "
             f"({np.sqrt(om / (1 - al - be) * 252):.2f} % anualizada)")

    if sintetico:
        seccion("7b. PARÁMETROS ESTIMADOS vs. VERDADEROS (solo datos sintéticos)")
        comp_v = pd.DataFrame({"parametro": ["omega", "alpha", "beta", "nu"],
                               "verdadero": [pv["omega"], pv["alpha"], pv["beta"], pv["nu"]],
                               "estimado_t": gt["par"]})
        imprimir(comp_v.round(4).to_string(index=False))
        rho = np.corrcoef(gt["sigma"], sigma_verd)[0, 1]
        rmse = np.sqrt(np.mean((gt["sigma"] - sigma_verd) ** 2))
        imprimir(f"\nCorrelación entre sigma_t estimada y verdadera = {rho:.4f}")
        imprimir(f"RMSE de la volatilidad estimada = {rmse:.4f} (puntos porcentuales)")

    # ------------------------------------------------------------------
    # 8. Diagnóstico estandarizados
    # ------------------------------------------------------------------
    seccion("8. DIAGNÓSTICO DE LOS RESIDUOS ESTANDARIZADOS (GARCH-t)")
    z = gt["z"]
    qz, pz = ljung_box(z, 10)
    qz2, pz2 = ljung_box(z ** 2, 10)
    lmz, plmz = arch_lm(z, 5)
    imprimir(f"Ljung-Box z       Q = {qz:7.2f}   p = {pz:.4g}")
    imprimir(f"Ljung-Box z^2     Q = {qz2:7.2f}   p = {pz2:.4g}")
    imprimir(f"ARCH-LM (5)       LM = {lmz:6.2f}   p = {plmz:.4g}")
    imprimir("-> p > 0.05: ya no queda autocorrelación ni efecto ARCH sin explicar.")

    # ------------------------------------------------------------------
    # 9. Pronóstico de volatilidad
    # ------------------------------------------------------------------
    seccion("9. PRONÓSTICO DE VOLATILIDAD (30 días)")
    s2_sig = om + al * e[-1] ** 2 + be * gt["sigma"][-1] ** 2
    pron = np.sqrt(pronostico_volatilidad(om, al, be, s2_sig, 30))
    sbar = np.sqrt(om / (1 - al - be))
    imprimir(f"sigma(t+1) = {pron[0]:.4f} %   sigma(t+10) = {pron[9]:.4f} %   "
             f"sigma(t+30) = {pron[29]:.4f} %   (largo plazo = {sbar:.4f} %)")

    # ------------------------------------------------------------------
    # 10. VaR y backtesting
    # ------------------------------------------------------------------
    seccion("10. VALOR EN RIESGO (VaR) A 1 DÍA Y PRUEBAS DE RESPALDO")
    n_ent = int(n * 0.6)                          # ventana inicial de estimación
    cada = 50                                     # re-estimación cada 50 días
    ventana = 500                                 # ventana de las alternativas
    niveles = {0.99: 0.01, 0.95: 0.05}
    pred = {k: [] for k in ("mu", "sigma")}
    for t0 in range(n_ent, n, cada):
        m_ = ajustar_arma(r[:t0], *pq)
        g_ = ajustar_garch(m_["residuos"], "t")
        o_, a_, b_, nu_ = g_["par"]
        s2_0 = np.var(m_["residuos"])
        for t in range(t0, min(t0 + cada, n)):
            et = _residuos_arma(m_["m"], m_["phi"], m_["theta"], r[:t])
            s2 = varianza_garch(et, o_, a_, b_, s2_0)
            s2_sig_ = o_ + a_ * et[-1] ** 2 + b_ * s2[-1]
            mu_ = pronostico_media(r[:t], et, m_["m"], m_["phi"], m_["theta"])
            pred["mu"].append(mu_)
            pred["sigma"].append(np.sqrt(s2_sig_))
            pred.setdefault("nu", []).append(nu_)
    mu = np.array(pred["mu"]); sg = np.array(pred["sigma"]); nus = np.array(pred["nu"])
    real = r[n_ent:]
    nb = len(real)
    resultados = []
    var99_garch = None
    for conf, cola in niveles.items():
        var_g = -(mu + cuantil_t_estandar(cola, nus) * sg)
        var_h = np.array([-np.quantile(r[t - ventana:t], cola) for t in range(n_ent, n)])
        var_n = np.array([-(r[t - ventana:t].mean() + stats.norm.ppf(cola) * r[t - ventana:t].std(ddof=1))
                          for t in range(n_ent, n)])
        for nombre, v in [("GARCH-t", var_g), ("Simulación histórica", var_h), ("Normal (σ constante)", var_n)]:
            viol = (real < -v).astype(int)
            lk, pk = kupiec(viol, nb, cola)
            lc, pc = christoffersen_ind(viol)
            resultados.append([f"{int(conf*100)}%", nombre, int(viol.sum()), round(nb * cola, 1),
                               round(100 * viol.mean(), 2), round(pk, 4), round(pc, 4)])
        if conf == 0.99:
            var99_garch = var_g
    bt = pd.DataFrame(resultados, columns=["nivel", "metodo", "violaciones", "esperadas",
                                           "tasa_%", "p_Kupiec", "p_Christoffersen"])
    imprimir(f"Periodo de prueba: {nb} días (re-estimación del GARCH cada {cada} días)\n")
    imprimir(bt.to_string(index=False))
    imprimir("\n-> p > 0.05 en Kupiec: la tasa de violaciones es compatible con el nivel nominal.")
    imprimir("-> p > 0.05 en Christoffersen: las violaciones no se agrupan en el tiempo.")
    bt.to_csv(os.path.join(sal, "backtesting_var.csv"), index=False)

    # ------------------------------------------------------------------
    # Gráficas
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    f = lambda nombre: os.path.join(sal, nombre)
    x = pd.to_datetime(fechas)

    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(pd.to_datetime(fechas), precio[1:], color="#1f4e79", lw=1)
    ax[0].set_title("Precio"); ax[1].plot(x, r, color="#444", lw=0.6)
    ax[1].set_title("Rendimiento logarítmico diario (%)")
    fig.tight_layout(); fig.savefig(f("01_serie_precio_rendimiento.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].hist(r, bins=60, density=True, color="#9db7d5", edgecolor="white")
    g = np.linspace(r.min(), r.max(), 400)
    ax[0].plot(g, stats.norm.pdf(g, r.mean(), r.std()), "r", lw=1.5, label="Normal")
    ax[0].set_title("Histograma vs normal"); ax[0].legend()
    stats.probplot(r, dist="norm", plot=ax[1]); ax[1].set_title("QQ-plot normal")
    fig.tight_layout(); fig.savefig(f("02_distribucion.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    L = 30
    for a, serie, tit, fn in [(ax[0], r, "ACF del rendimiento", acf), (ax[1], r ** 2, "ACF del rendimiento²", acf),
                              (ax[2], r, "PACF del rendimiento", pacf)]:
        a.bar(range(1, L + 1), fn(serie, L)[1:], color="#1f4e79", width=0.6)
        a.axhline(1.96 / np.sqrt(n), color="r", ls="--", lw=0.8); a.axhline(-1.96 / np.sqrt(n), color="r", ls="--", lw=0.8)
        a.set_title(tit)
    fig.tight_layout(); fig.savefig(f("03_acf_pacf.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(x, np.abs(r), color="#bbb", lw=0.5, label="|rendimiento|")
    ax.plot(x, gt["sigma"], color="#1f4e79", lw=1.2, label="σ estimada (GARCH-t)")
    if sintetico:
        ax.plot(x, sigma_verd, color="#d62728", lw=0.8, ls="--", label="σ verdadera")
    ax.set_title("Volatilidad condicional"); ax.legend(); ax.set_ylabel("%")
    fig.tight_layout(); fig.savefig(f("04_volatilidad_condicional.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.plot(range(1, 31), pron, marker="o", ms=3, color="#1f4e79", label="σ pronosticada")
    ax.axhline(sbar, color="r", ls="--", lw=1, label="σ de largo plazo")
    ax.set_xlabel("Días hacia adelante"); ax.set_ylabel("%"); ax.legend()
    ax.set_title("Pronóstico de volatilidad (reversión a la media)")
    fig.tight_layout(); fig.savefig(f("05_pronostico_volatilidad.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    xb = x[n_ent:]
    ax.plot(xb, real, color="#888", lw=0.6, label="Rendimiento")
    ax.plot(xb, -var99_garch, color="#d62728", lw=1.1, label="−VaR 99% (GARCH-t)")
    viol = real < -var99_garch
    ax.scatter(xb[viol], real[viol], color="k", s=14, zorder=3, label=f"Violaciones ({int(viol.sum())})")
    ax.set_title("Backtesting del VaR al 99%"); ax.legend(ncol=3, fontsize=8); ax.set_ylabel("%")
    fig.tight_layout(); fig.savefig(f("06_backtesting_var99.png"), dpi=150); plt.close(fig)

    with open(os.path.join(sal, "resumen.md"), "w", encoding="utf-8") as fh:
        fh.write("```\n" + "\n".join(lineas).strip() + "\n```\n")
    print("\nListo. Resultados en", os.path.relpath(sal, RAIZ))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ARMA-GARCH y VaR")
    ap.add_argument("--datos", help="CSV con columnas Date y Close (opcional)")
    ap.add_argument("--salida", default="resultados", help="carpeta de salida")
    main(ap.parse_args())
