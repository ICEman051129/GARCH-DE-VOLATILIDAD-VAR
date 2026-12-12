# Modelado de volatilidad con ARMA-GARCH y Valor en Riesgo (VaR)

Proyecto de series de tiempo financieras en **Python**: se modela el rendimiento diario de un activo con un **ARMA-GARCH(1,1) con innovaciones t de Student**, se pronostica su volatilidad y se calcula el **VaR a 1 día**, evaluándolo con las pruebas de **Kupiec** y **Christoffersen** frente a dos métodos alternativos.

Todos los métodos (ADF, ACF/PACF, Ljung-Box, ARCH-LM, ARMA, GARCH por máxima verosimilitud, VaR y backtesting) están **programados desde cero con numpy y scipy**, sin `statsmodels` ni `arch`, para que cada fórmula sea auditable.

**Autor:** Mikel Augusto Marín Rodríguez · Facultad de Actuaría y Ciencia de Datos, UMSNH

> 📄 El fundamento teórico y metodológico (el *porqué*, el *para qué* y el *cómo*) está en [`docs/documento_teorico.md`](docs/documento_teorico.md).
> Los datos son **sintéticos** (un proceso con parámetros conocidos). La justificación está en la sección 3.

---

## 1. Resumen ejecutivo

| Pregunta | Respuesta del proyecto |
|---|---|
| ¿El rendimiento es estacionario? | Sí (ADF: −34.3). El precio no (ADF: −0.14), así que se modela el rendimiento |
| ¿La varianza es constante? | No: hay efectos ARCH (ARCH-LM = 215.8, p < 0.001) |
| ¿Qué modelo describe mejor la volatilidad? | GARCH(1,1)-t: AIC 6,289.6 contra 6,425.6 del GARCH normal |
| ¿Quedó estructura sin explicar? | No: Ljung-Box de z y z² y ARCH-LM con p > 0.5 |
| ¿Recupera los parámetros verdaderos? | Sí: α = 0.082 (verdadero 0.08), β = 0.899 (0.90), ν = 6.08 (6) |
| ¿Cómo se comporta el VaR 99 %? | GARCH-t: 13 violaciones de 10 esperadas (Kupiec p = 0.36); normal con σ constante es rechazado (p = 0.005) |

## 2. Estructura del repositorio

```
GARCH-DE-VOLATILIDAD-VAR/
├── README.md
├── requirements.txt
├── docs/
│   └── documento_teorico.md       ← porqué, para qué y cómo
├── notebooks/
│   └── analisis_garch_colab.ipynb ← producto principal: análisis completo con su código y resultados
├── src/
│   ├── modelos.py                 ← funciones: simulación, pruebas, ARMA, GARCH, VaR
│   ├── generar_datos.py           ← genera la serie sintética (semilla fija)
│   ├── analisis.py                ← el mismo análisis como script
│   └── validacion_montecarlo.py   ← validación del estimador (200 simulaciones)
├── data/
│   ├── precios_sinteticos.csv     ← Date, Close (2,500 días hábiles)
│   ├── volatilidad_verdadera.csv  ← σ verdadera, solo para validar
│   └── parametros_verdaderos.json
└── resultados/                    ← gráficas (.png), tablas (.csv) y resumen.md
```

## 3. Sobre los datos sintéticos

La serie se simula con un proceso AR(1)-GARCH(1,1) con innovaciones t de Student, parámetros fijos (`data/parametros_verdaderos.json`) y semilla fija, así que cualquiera obtiene exactamente los mismos datos.

Se usaron datos sintéticos por dos razones. Primero, el trabajo es un ejercicio de práctica y el docente indicó que podían usarse datos sintéticos. Segundo, conocer el proceso que generó la serie permite comprobar si el modelo recupera los parámetros y la volatilidad verdadera, algo que con datos reales no se puede verificar.

## 4. Requisitos

- Python 3.9 o superior
- Librerías (ver `requirements.txt`): `numpy`, `pandas`, `scipy`, `matplotlib`

## 5. Cómo ejecutarlo

**En Google Colab.** El cuaderno es autocontenido (trae todo el código, no hay que clonar nada). Ábrelo y ejecuta todas las celdas:
`https://colab.research.google.com/github/ICEman051129/GARCH-DE-VOLATILIDAD-VAR/blob/main/notebooks/analisis_garch_colab.ipynb`

**En tu computadora.**

```bash
git clone https://github.com/ICEman051129/GARCH-DE-VOLATILIDAD-VAR.git
cd GARCH-DE-VOLATILIDAD-VAR
pip install -r requirements.txt
python src/generar_datos.py          # regenera los datos (salen idénticos a los de data/)
python src/analisis.py               # análisis completo; guarda gráficas y tablas en resultados/
python src/validacion_montecarlo.py  # validación del estimador (unos 10 segundos)
```

## 6. Metodología

1. Rendimientos logarítmicos en % y estadísticos descriptivos (asimetría, curtosis, Jarque-Bera).
2. Estacionariedad con Dickey-Fuller aumentada.
3. ACF, PACF y Ljung-Box sobre los rendimientos y sus cuadrados.
4. Selección de ARMA(p,q), con p, q ∈ {0, 1, 2}, por BIC.
5. Prueba ARCH-LM sobre los residuos.
6. Estimación de GARCH(1,1) normal y t por máxima verosimilitud.
7. Diagnóstico de los residuos estandarizados.
8. Pronóstico de volatilidad a 30 días.
9. VaR al 95 % y 99 % con backtesting (1,000 días de prueba, re-estimación cada 50 días).

## 7. Resultados principales

**GARCH(1,1)-t estimado** (ver `resultados/parametros_garch.csv`):

| Parámetro | Verdadero | Estimado | Error estándar |
|---|---:|---:|---:|
| ω | 0.0200 | 0.0192 | 0.0053 |
| α | 0.0800 | 0.0819 | 0.0127 |
| β | 0.9000 | 0.8987 | 0.0144 |
| ν | 6.0000 | 6.0821 | 0.7249 |

Persistencia α + β = 0.9806; vida media de un choque de 35.4 días; volatilidad incondicional de 0.996 % diario (15.8 % anualizada). La correlación entre la volatilidad estimada y la verdadera es 0.9995.

**Backtesting del VaR a 1 día** (1,000 días):

| Nivel | Método | Violaciones (esperadas) | p Kupiec | p Christoffersen |
|---|---|---:|---:|---:|
| 99 % | GARCH-t | 13 (10) | 0.362 | 0.558 |
| 99 % | Simulación histórica | 16 (10) | 0.079 | 0.471 |
| 99 % | Normal, σ constante | 20 (10) | 0.005 | 0.414 |
| 95 % | GARCH-t | 58 (50) | 0.257 | 0.829 |
| 95 % | Simulación histórica | 52 (50) | 0.773 | 0.183 |
| 95 % | Normal, σ constante | 50 (50) | 1.000 | 0.138 |

Al 99 % el GARCH-t es el único método claramente compatible con el nivel nominal; al 95 % los tres pasan las pruebas. Con 1,000 días la potencia de las pruebas es baja, así que los resultados son indicativos.

**Validación Monte Carlo** (200 series): sesgo de α = 0.0003 y de β = −0.0032; ver `resultados/validacion_montecarlo.csv`.

### Gráficas

| | |
|---|---|
| ![Serie](resultados/01_serie_precio_rendimiento.png) | ![Distribución](resultados/02_distribucion.png) |
| ![ACF](resultados/03_acf_pacf.png) | ![Volatilidad](resultados/04_volatilidad_condicional.png) |
| ![Pronóstico](resultados/05_pronostico_volatilidad.png) | ![VaR](resultados/06_backtesting_var99.png) |

## 8. Limitaciones

- Los datos son sintéticos: se genera el proceso con el mismo modelo que luego se estima, por lo que el buen ajuste es esperable. Con datos reales la especificación nunca es exacta.
- El GARCH(1,1) es simétrico (no captura el efecto apalancamiento) y se usa una t no sesgada.
- El ARMA se estima por mínimos cuadrados condicionales y el GARCH en un segundo paso.
- Se calcula VaR, no Expected Shortfall.

Más detalle en la sección 6 del [documento teórico](docs/documento_teorico.md).

## 9. Autoría

Proyecto de autoría propia. Los datos son ficticios; no corresponden a ningún activo real.
