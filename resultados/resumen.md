```
==============================================================================
1. DATOS
==============================================================================
Archivo: data/precios_sinteticos.csv  (SINTÉTICO)
Precios: 2500   Rendimientos logarítmicos (%): 2499

==============================================================================
2. ESTADÍSTICOS DESCRIPTIVOS DEL RENDIMIENTO (%)
==============================================================================
media                 0.0679
desv_est              1.0007
minimo               -4.5168
maximo                7.6721
asimetria             0.5498
curtosis_exceso       5.6299
Jarque-Bera        3426.2537
p_JB                  0.0000
-> Curtosis en exceso > 0 y JB significativo: colas más pesadas que la normal.

==============================================================================
3. ESTACIONARIEDAD (Dickey-Fuller aumentada, con constante)
==============================================================================
      serie  estadistico_t  rezagos  valor_critico_5%              decision_5%
log(precio)         -0.136        2             -2.86 NO rechaza raíz unitaria
rendimiento        -34.328        1             -2.86    rechaza raíz unitaria
-> El precio no es estacionario (d = 1); el rendimiento sí: se modela el rendimiento.

==============================================================================
4. AUTOCORRELACIÓN (Ljung-Box, 10 rezagos)
==============================================================================
Rendimientos      Q =    61.69   p = 1.731e-09
Rendimientos^2    Q =   762.06   p = 2.949e-157
-> La autocorrelación del cuadrado indica agrupamiento de volatilidad.

==============================================================================
5. SELECCIÓN DEL MODELO DE MEDIA ARMA(p,q)
==============================================================================
   modelo  loglik    AIC    BIC
ARMA(0,1) -3519.3 7044.7 7062.1
ARMA(2,0) -3517.2 7042.3 7065.6
ARMA(0,2) -3517.5 7043.0 7066.3
ARMA(1,0) -3521.4 7048.9 7066.4
ARMA(1,1) -3518.6 7045.1 7068.4
ARMA(2,1) -3517.2 7044.3 7073.4

Modelo elegido por BIC: ARMA(0, 1)   media m = 0.0676   phi = []   theta = [0.1507]

==============================================================================
6. DIAGNÓSTICO DE LOS RESIDUOS DEL MODELO DE MEDIA
==============================================================================
Ljung-Box residuos      Q =    10.84   p = 0.3703
Ljung-Box residuos^2    Q =   617.98   p = 2.467e-126
ARCH-LM (5 rezagos)     LM =  215.78   p = 1.189e-44
-> Hay efectos ARCH: la varianza no es constante, se justifica un GARCH.

==============================================================================
7. ESTIMACIÓN GARCH(1,1) POR MÁXIMA VEROSIMILITUD
==============================================================================
distribucion parametro  estimacion  error_est       z
      normal     omega      0.0200     0.0044  4.5088
      normal     alpha      0.0814     0.0108  7.5672
      normal      beta      0.8977     0.0127 70.8381
           t     omega      0.0192     0.0053  3.6352
           t     alpha      0.0819     0.0127  6.4642
           t      beta      0.8987     0.0144 62.1989
           t        nu      6.0821     0.7249  8.3905

      modelo  loglik    AIC    BIC
GARCH-normal -3209.8 6425.6 6443.1
     GARCH-t -3140.8 6289.6 6312.9

Persistencia (alpha+beta) = 0.9806
Vida media de un choque   = 35.4 días
Volatilidad incondicional = 0.9958 % diario (15.81 % anualizada)

==============================================================================
7b. PARÁMETROS ESTIMADOS vs. VERDADEROS (solo datos sintéticos)
==============================================================================
parametro  verdadero  estimado_t
    omega       0.02      0.0192
    alpha       0.08      0.0819
     beta       0.90      0.8987
       nu       6.00      6.0821

Correlación entre sigma_t estimada y verdadera = 0.9995
RMSE de la volatilidad estimada = 0.0110 (puntos porcentuales)

==============================================================================
8. DIAGNÓSTICO DE LOS RESIDUOS ESTANDARIZADOS (GARCH-t)
==============================================================================
Ljung-Box z       Q =    8.64   p = 0.5669
Ljung-Box z^2     Q =    7.20   p = 0.7061
ARCH-LM (5)       LM =   1.04   p = 0.9595
-> p > 0.05: ya no queda autocorrelación ni efecto ARCH sin explicar.

==============================================================================
9. PRONÓSTICO DE VOLATILIDAD (30 días)
==============================================================================
sigma(t+1) = 1.0792 %   sigma(t+10) = 1.0662 %   sigma(t+30) = 1.0439 %   (largo plazo = 0.9958 %)

==============================================================================
10. VALOR EN RIESGO (VaR) A 1 DÍA Y PRUEBAS DE RESPALDO
==============================================================================
Periodo de prueba: 1000 días (re-estimación del GARCH cada 50 días)

nivel               metodo  violaciones  esperadas  tasa_%  p_Kupiec  p_Christoffersen
  99%              GARCH-t           13       10.0     1.3    0.3621            0.5582
  99% Simulación histórica           16       10.0     1.6    0.0794            0.4705
  99% Normal (σ constante)           20       10.0     2.0    0.0051            0.4135
  95%              GARCH-t           58       50.0     5.8    0.2571            0.8289
  95% Simulación histórica           52       50.0     5.2    0.7730            0.1830
  95% Normal (σ constante)           50       50.0     5.0    1.0000            0.1379

-> p > 0.05 en Kupiec: la tasa de violaciones es compatible con el nivel nominal.
-> p > 0.05 en Christoffersen: las violaciones no se agrupan en el tiempo.
```
