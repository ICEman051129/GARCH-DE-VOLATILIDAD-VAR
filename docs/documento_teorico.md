# Documento teórico y metodológico

## Modelado de volatilidad con ARMA-GARCH y Valor en Riesgo (VaR)

**Autor:** Mikel Augusto Marín Rodríguez · Facultad de Actuaría y Ciencia de Datos, UMSNH

---

## Índice

1. [El porqué: problemática y contexto](#1-el-porqué-problemática-y-contexto)
2. [El para qué: objetivos e impacto](#2-el-para-qué-objetivos-e-impacto)
3. [El cómo (I): marco teórico](#3-el-cómo-i-marco-teórico)
4. [El cómo (II): metodología](#4-el-cómo-ii-metodología)
5. [Resultados](#5-resultados)
6. [Limitaciones y trabajo futuro](#6-limitaciones-y-trabajo-futuro)
7. [Referencias](#7-referencias)

---

## 1. El porqué: problemática y contexto

Medir y anticipar el riesgo de mercado es una tarea central en bancos, fondos de inversión, aseguradoras y áreas de tesorería. El riesgo de un activo se resume en la **volatilidad** de sus rendimientos, y de ella dependen decisiones como el capital regulatorio, los límites de posición y la valuación de derivados.

El modelo más simple supone que los rendimientos son normales con varianza constante. Los datos financieros lo contradicen con tres hechos estilizados (Cont, 2001):

| Hecho estilizado | Qué implica |
|---|---|
| **Colas pesadas:** los eventos extremos son más frecuentes que en una normal | Una VaR normal subestima las pérdidas grandes |
| **Agrupamiento de volatilidad:** a periodos tranquilos siguen periodos tranquilos, y a turbulentos, turbulentos | La varianza cambia en el tiempo y es predecible |
| **Poca autocorrelación en los rendimientos**, pero fuerte en sus cuadrados | La media es casi impredecible; la varianza no |

**Pregunta guía.** ¿Cómo modelar la media y la varianza condicional de un rendimiento financiero de forma que (i) los residuos queden sin estructura sin explicar, (ii) se pueda pronosticar la volatilidad y (iii) se obtenga un VaR que supere pruebas formales de respaldo mejor que las alternativas simples?

## 2. El para qué: objetivos e impacto

**Objetivo general.** Implementar y evaluar un modelo ARMA-GARCH(1,1) con innovaciones t de Student para estimar la volatilidad condicional de un rendimiento diario y calcular su VaR a 1 día.

**Objetivos específicos**

1. Verificar la estacionariedad del rendimiento y la presencia de efectos ARCH.
2. Seleccionar el modelo de media ARMA(p,q) con un criterio de información.
3. Estimar por máxima verosimilitud un GARCH(1,1) normal y uno t, y compararlos.
4. Comprobar que los residuos estandarizados no conservan estructura.
5. Pronosticar la volatilidad a 30 días.
6. Calcular el VaR al 95 % y 99 % y evaluarlo con las pruebas de Kupiec y Christoffersen frente a la simulación histórica y al modelo normal de volatilidad constante.
7. Validar el estimador con un experimento Monte Carlo.

**Impacto.** El proyecto muestra el flujo completo de modelado de series financieras (diagnóstico, estimación, validación y uso en gestión de riesgos), con todos los métodos programados desde cero en Python, lo que permite auditar cada fórmula.

## 3. El cómo (I): marco teórico

### 3.1 Rendimientos logarítmicos

Con precio $P_t$, el rendimiento logarítmico es

$$r_t = 100\,\ln\frac{P_t}{P_{t-1}}$$

(en %). Equivale a capitalización continua, es aditivo en el tiempo y tiene mejores propiedades estadísticas que el rendimiento simple. Modelar $r_t$ equivale a modelar $\ln P_t$ con un ARIMA$(p,1,q)$: el parámetro $d=1$ se justifica con la prueba de raíz unitaria.

### 3.2 Estacionariedad: prueba de Dickey-Fuller aumentada

Se estima

$$\Delta y_t = a + \gamma\,y_{t-1} + \sum_{i=1}^{k}\delta_i\,\Delta y_{t-i} + \varepsilon_t$$

y se contrasta $H_0:\gamma=0$ (raíz unitaria) con el estadístico $t$ de $\gamma$, comparado con los valores críticos de Dickey-Fuller (con constante: −3.43, −2.86 y −2.57 al 1 %, 5 % y 10 %). Los rezagos $k$ se eligen por AIC.

### 3.3 Autocorrelación y prueba de Ljung-Box

La autocorrelación muestral $\hat\rho_k$ mide la relación lineal entre $r_t$ y $r_{t-k}$. La autocorrelación parcial se calcula con el algoritmo de Durbin-Levinson. Para contrastar que las primeras $m$ autocorrelaciones son cero:

$$Q = n(n+2)\sum_{k=1}^{m}\frac{\hat\rho_k^2}{n-k} \;\sim\; \chi^2_m$$

Aplicada a $r_t^2$, detecta dependencia en la varianza.

### 3.4 Modelo de media ARMA(p,q)

$$r_t = c + \sum_{i=1}^{p}\phi_i\,r_{t-i} + \sum_{j=1}^{q}\theta_j\,\varepsilon_{t-j} + \varepsilon_t$$

Se exige estacionariedad (raíces del polinomio AR fuera del círculo unitario) e invertibilidad (ídem para el polinomio MA). Se estima por **mínimos cuadrados condicionales** (minimizar $\sum\varepsilon_t^2$ con condiciones iniciales en cero) y se elige el orden con el **BIC**, que penaliza más la complejidad que el AIC:

$$\text{AIC}=2k-2\ln L,\qquad \text{BIC}=k\ln n-2\ln L$$

### 3.5 Efectos ARCH: prueba LM de Engle

Se regresa $\hat\varepsilon_t^2$ sobre una constante y $q$ de sus rezagos. Bajo $H_0$ (varianza constante), $LM=nR^2\sim\chi^2_q$.

### 3.6 Modelo GARCH(1,1)

Engle (1982) propuso que la varianza condicional dependa de los choques pasados (ARCH); Bollerslev (1986) la generalizó:

$$\varepsilon_t=\sigma_t z_t,\qquad z_t\overset{iid}{\sim}(0,1)$$

$$\sigma_t^2=\omega+\alpha\,\varepsilon_{t-1}^2+\beta\,\sigma_{t-1}^2,\qquad \omega>0,\ \alpha,\beta\ge 0$$

- $\alpha$ es la **reacción** de la varianza a un choque reciente.
- $\beta$ es la **memoria** de la varianza.
- **Persistencia:** $\alpha+\beta$. Si es menor que 1, el proceso es estacionario en covarianza y su varianza incondicional es
$$\bar\sigma^2=\frac{\omega}{1-\alpha-\beta}$$
- **Vida media** de un choque: $\;\dfrac{\ln 0.5}{\ln(\alpha+\beta)}$ días.

**Distribución de $z_t$.** Con $z_t$ normal las colas siguen siendo demasiado ligeras. Bollerslev (1987) propuso la **t de Student estandarizada** con $\nu>2$ grados de libertad (varianza 1), cuya densidad de $\varepsilon_t$ condicional es

$$f(\varepsilon_t)=\frac{\Gamma\!\left(\frac{\nu+1}{2}\right)}{\Gamma\!\left(\frac{\nu}{2}\right)\sqrt{\pi(\nu-2)\,\sigma_t^2}}\left(1+\frac{\varepsilon_t^2}{\sigma_t^2(\nu-2)}\right)^{-\frac{\nu+1}{2}}$$

### 3.7 Estimación por máxima verosimilitud

Se maximiza $\ln L(\theta)=\sum_t \ln f(\varepsilon_t\mid\sigma_t^2)$ con $\theta=(\omega,\alpha,\beta,\nu)$. La varianza se calcula con la recursión del modelo, inicializada con la varianza muestral. Los errores estándar salen de la inversa de la matriz hessiana numérica del negativo de la log-verosimilitud. La estimación es en **dos pasos**: primero el ARMA (residuos $\hat\varepsilon_t$) y luego el GARCH sobre esos residuos.

### 3.8 Diagnóstico

Si el modelo es adecuado, los residuos estandarizados $\hat z_t=\hat\varepsilon_t/\hat\sigma_t$ deben comportarse como ruido blanco y sus cuadrados no deben tener estructura: Ljung-Box sobre $\hat z_t$ y $\hat z_t^2$ y prueba ARCH-LM deben **no** rechazar.

### 3.9 Pronóstico de volatilidad

La varianza a $h$ pasos revierte a su valor de largo plazo:

$$\hat\sigma^2_{t+h}=\bar\sigma^2+(\alpha+\beta)^{h-1}\left(\hat\sigma^2_{t+1}-\bar\sigma^2\right)$$

### 3.10 Valor en Riesgo (VaR)

El VaR al nivel $1-p$ es la pérdida que no se excede con probabilidad $1-p$ en un día. Con el modelo ARMA-GARCH-t:

$$\text{VaR}_{t+1}=-\left(\hat\mu_{t+1}+q_p(\nu)\,\hat\sigma_{t+1}\right)$$

donde $q_p(\nu)=t_\nu^{-1}(p)\sqrt{(\nu-2)/\nu}$ es el cuantil de la t con varianza 1. Alternativas de comparación:

- **Simulación histórica:** el cuantil empírico de los últimos 500 rendimientos.
- **Normal con σ constante:** media y desviación de los últimos 500 rendimientos con cuantil normal.

### 3.11 Pruebas de respaldo (backtesting)

Sea $I_t=1$ si el rendimiento real fue peor que $-\text{VaR}_t$ (una *violación*).

- **Kupiec (1995), cobertura incondicional.** Contrasta que la frecuencia de violaciones sea $p$:
$$LR_{POF}=-2\ln\frac{(1-p)^{N-x}p^{x}}{(1-\hat p)^{N-x}\hat p^{x}}\sim\chi^2_1,\quad \hat p=x/N$$
- **Christoffersen (1998), independencia.** Contrasta que las violaciones no se agrupen, comparando las probabilidades de violación tras un día sin violación y tras un día con violación ($\chi^2_1$).

## 4. El cómo (II): metodología

| Paso | Actividad | Código |
|---|---|---|
| 1 | Generar la serie sintética con un proceso AR(1)-GARCH(1,1)-t de parámetros conocidos y semilla fija | `src/generar_datos.py` |
| 2 | Calcular rendimientos logarítmicos y estadísticos descriptivos (asimetría, curtosis, Jarque-Bera) | `src/analisis.py` |
| 3 | Prueba ADF sobre log-precio y rendimiento | `adf()` |
| 4 | ACF, PACF y Ljung-Box sobre $r_t$ y $r_t^2$ | `acf()`, `pacf()`, `ljung_box()` |
| 5 | Ajustar ARMA(p,q) con $p,q\in\{0,1,2\}$ y elegir por BIC | `ajustar_arma()` |
| 6 | Probar efectos ARCH en los residuos | `arch_lm()` |
| 7 | Estimar GARCH(1,1) normal y t por máxima verosimilitud y compararlos por AIC/BIC | `ajustar_garch()` |
| 8 | Diagnosticar los residuos estandarizados | `ljung_box()`, `arch_lm()` |
| 9 | Pronosticar la volatilidad a 30 días | `pronostico_volatilidad()` |
| 10 | Backtesting del VaR: ventana inicial de 1,499 observaciones, 1,000 días de prueba, re-estimación cada 50 días | `kupiec()`, `christoffersen_ind()` |
| 11 | Validar el estimador con 200 simulaciones Monte Carlo | `src/validacion_montecarlo.py` |

**Por qué datos sintéticos.** El trabajo es un ejercicio de práctica y el docente indicó que podían usarse datos sintéticos. Además, al conocer el proceso que generó la serie se puede comprobar si el modelo recupera los parámetros y la volatilidad verdadera, algo imposible con datos reales.

**Decisiones de implementación.** Se programó todo con numpy y scipy (sin `statsmodels` ni `arch`) para que cada paso sea transparente; el filtrado ARMA y la recursión de la varianza usan `scipy.signal.lfilter`, que es equivalente a las recursiones y mucho más rápido que un ciclo.

## 5. Resultados

Semilla fija; la serie sintética tiene 2,500 precios y 2,499 rendimientos. Parámetros verdaderos: $c=0.03$, $\phi=0.10$, $\omega=0.02$, $\alpha=0.08$, $\beta=0.90$, $\nu=6$.

**Descriptivos.** Media 0.0679 %, desviación 1.0007 %, curtosis en exceso 5.63 y Jarque-Bera 3,426 (rechaza normalidad).

**Estacionariedad.** log(precio): $t=-0.14$ (no rechaza raíz unitaria); rendimiento: $t=-34.33$ (rechaza). Se modela el rendimiento.

**Autocorrelación.** Ljung-Box (10 rezagos): $r_t$ con $Q=61.7$ ($p<0.001$) y $r_t^2$ con $Q=762.1$ ($p<0.001$).

**Modelo de media.** El BIC elige ARMA(0,1) con $\hat\theta=0.151$. El proceso verdadero es un AR(1) con $\phi=0.10$; con coeficientes pequeños un MA(1) y un AR(1) son casi equivalentes, y la media aporta muy poco al análisis de la volatilidad. Los residuos no tienen autocorrelación (Ljung-Box $p=0.37$) pero sí efectos ARCH (ARCH-LM $=215.8$, $p<0.001$).

**GARCH(1,1).**

| Parámetro | Verdadero | Estimado (t) | Error estándar |
|---|---:|---:|---:|
| $\omega$ | 0.0200 | 0.0192 | 0.0053 |
| $\alpha$ | 0.0800 | 0.0819 | 0.0127 |
| $\beta$ | 0.9000 | 0.8987 | 0.0144 |
| $\nu$ | 6.0000 | 6.0821 | 0.7249 |

El GARCH-t supera claramente al normal (AIC 6,289.6 contra 6,425.6; BIC 6,312.9 contra 6,443.1). La persistencia es 0.9806, la vida media de un choque es 35.4 días y la volatilidad incondicional es 0.996 % diario (15.8 % anualizada). La volatilidad estimada tiene correlación 0.9995 con la verdadera (RMSE 0.011 puntos porcentuales).

**Diagnóstico de los residuos estandarizados.** Ljung-Box de $\hat z_t$ ($p=0.57$), de $\hat z_t^2$ ($p=0.71$) y ARCH-LM ($p=0.96$): ninguno rechaza, el modelo capturó la estructura de la varianza.

**Pronóstico.** $\hat\sigma_{t+1}=1.079\,\%$, $\hat\sigma_{t+10}=1.066\,\%$, $\hat\sigma_{t+30}=1.044\,\%$, que revierte hacia el valor de largo plazo (0.996 %).

**Backtesting del VaR** (1,000 días de prueba):

| Nivel | Método | Violaciones (esperadas) | Valor p Kupiec | Valor p Christoffersen |
|---|---|---:|---:|---:|
| 99 % | **GARCH-t** | 13 (10) | 0.362 | 0.558 |
| 99 % | Simulación histórica | 16 (10) | 0.079 | 0.471 |
| 99 % | Normal, σ constante | 20 (10) | **0.005** | 0.414 |
| 95 % | GARCH-t | 58 (50) | 0.257 | 0.829 |
| 95 % | Simulación histórica | 52 (50) | 0.773 | 0.183 |
| 95 % | Normal, σ constante | 50 (50) | 1.000 | 0.138 |

Al 99 % el GARCH-t es el único cuya tasa de violaciones es claramente compatible con el nivel nominal, y el modelo normal con σ constante es rechazado por Kupiec. Al 95 % los tres métodos pasan las pruebas, por lo que ahí no hay diferencia significativa. Con 1,000 días solo se esperan 10 violaciones al 99 %, de modo que las pruebas tienen poca potencia y estos resultados son indicativos, no concluyentes.

**Validación Monte Carlo** (200 series de 2,500 observaciones):

| Parámetro | Verdadero | Media estimada | Sesgo | Desv. est. | RMSE |
|---|---:|---:|---:|---:|---:|
| $\omega$ | 0.02 | 0.0227 | 0.0027 | 0.0070 | 0.0075 |
| $\alpha$ | 0.08 | 0.0803 | 0.0003 | 0.0142 | 0.0142 |
| $\beta$ | 0.90 | 0.8968 | −0.0032 | 0.0168 | 0.0170 |
| $\nu$ | 6.00 | 6.1599 | 0.1599 | 0.7295 | 0.7450 |

El estimador es prácticamente insesgado para $\alpha$ y $\beta$; $\omega$ y $\nu$ muestran un sesgo pequeño al alza, esperable con esta muestra.

## 6. Limitaciones y trabajo futuro

- **Datos sintéticos.** Los resultados demuestran que el método funciona cuando el modelo está bien especificado; con datos reales la especificación nunca es exacta y los resultados podrían diferir.
- **GARCH simétrico.** No captura el *efecto apalancamiento* (los choques negativos suben más la volatilidad que los positivos). Extensiones: GJR-GARCH y EGARCH.
- **Distribución simétrica.** La t estandarizada no modela asimetría; una t sesgada sería una alternativa.
- **Estimación en dos pasos.** El ARMA se estima por mínimos cuadrados ignorando la heterocedasticidad; la estimación conjunta es más eficiente.
- **VaR y no Expected Shortfall.** El VaR no dice cuánto se pierde cuando se excede; el *Expected Shortfall* es la medida complementaria que usa la regulación actual.
- **Valores críticos de ADF** asintóticos, no de muestra finita.
- **Potencia de las pruebas.** El backtesting usa 1,000 días.

**Trabajo futuro:** aplicar el flujo a datos reales (tipo de cambio, índice bursátil), comparar contra GJR-GARCH y EGARCH, agregar Expected Shortfall y contrastar con las librerías `statsmodels` y `arch`.

## 7. Referencias

- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics, 31*(3), 307-327.
- Bollerslev, T. (1987). A conditionally heteroskedastic time series model for speculative prices and rates of return. *The Review of Economics and Statistics, 69*(3), 542-547.
- Box, G. E. P., Jenkins, G. M., Reinsel, G. C. y Ljung, G. M. (2015). *Time Series Analysis: Forecasting and Control* (5.ª ed.). Wiley.
- Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review, 39*(4), 841-862.
- Cont, R. (2001). Empirical properties of asset returns: stylized facts and statistical issues. *Quantitative Finance, 1*(2), 223-236.
- Dickey, D. A. y Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *Journal of the American Statistical Association, 74*(366), 427-431.
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica, 50*(4), 987-1007.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *The Journal of Derivatives, 3*(2), 73-84.
- McNeil, A. J., Frey, R. y Embrechts, P. (2015). *Quantitative Risk Management* (ed. revisada). Princeton University Press.
- Tsay, R. S. (2010). *Analysis of Financial Time Series* (3.ª ed.). Wiley.
