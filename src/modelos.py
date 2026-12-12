"""
Funciones del proyecto: simulación, diagnósticos, ARMA, GARCH(1,1) y VaR.

Todo está implementado con numpy y scipy (sin statsmodels ni arch) para que
cada paso del modelo sea visible y auditable. Los rendimientos se manejan en
porcentaje (por ejemplo, 1.2 significa +1.2 %).
"""
import numpy as np
from scipy import optimize, stats
from scipy.signal import lfilter
from scipy.special import gammaln, xlogy


# ----------------------------------------------------------------------------
# 1. Simulación AR(1)-GARCH(1,1) con innovaciones t de Student
# ----------------------------------------------------------------------------
def simular_ar1_garch(n, c, phi, omega, alpha, beta, nu, semilla=123, quemado=500):
    """r_t = c + phi*r_{t-1} + e_t,  e_t = sigma_t*z_t,
    sigma_t^2 = omega + alpha*e_{t-1}^2 + beta*sigma_{t-1}^2,
    z_t ~ t(nu) estandarizada (media 0, varianza 1).
    Devuelve (rendimientos, volatilidad_verdadera)."""
    rng = np.random.default_rng(semilla)
    N = n + quemado
    z = rng.standard_t(nu, N) * np.sqrt((nu - 2) / nu)
    e = np.zeros(N)
    s2 = np.zeros(N)
    r = np.zeros(N)
    s2[0] = omega / (1 - alpha - beta)
    e[0] = np.sqrt(s2[0]) * z[0]
    r[0] = c / (1 - phi) + e[0]
    for t in range(1, N):
        s2[t] = omega + alpha * e[t - 1] ** 2 + beta * s2[t - 1]
        e[t] = np.sqrt(s2[t]) * z[t]
        r[t] = c + phi * r[t - 1] + e[t]
    return r[quemado:], np.sqrt(s2[quemado:])


# ----------------------------------------------------------------------------
# 2. Diagnósticos de series de tiempo
# ----------------------------------------------------------------------------
def acf(x, nlags):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    d = np.sum(x ** 2)
    return np.array([np.sum(x[k:] * x[:n - k]) / d for k in range(nlags + 1)])


def pacf(x, nlags):
    """Autocorrelación parcial con el algoritmo de Durbin-Levinson."""
    r = acf(x, nlags)
    phi = np.zeros((nlags + 1, nlags + 1))
    out = [1.0, r[1]]
    phi[1, 1] = r[1]
    for k in range(2, nlags + 1):
        num = r[k] - np.sum(phi[k - 1, 1:k] * r[1:k][::-1])
        den = 1 - np.sum(phi[k - 1, 1:k] * r[1:k])
        phi[k, k] = num / den
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        out.append(phi[k, k])
    return np.array(out)


def ljung_box(x, rezagos, gl_perdidos=0):
    """Estadístico Q de Ljung-Box y su valor p (chi-cuadrada)."""
    x = np.asarray(x, float)
    n = len(x)
    r = acf(x, rezagos)[1:]
    q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, rezagos + 1)))
    return q, stats.chi2.sf(q, rezagos - gl_perdidos)


def arch_lm(e, rezagos=5):
    """Prueba LM de Engle: regresa e_t^2 contra sus rezagos; LM = n*R^2."""
    e2 = np.asarray(e, float) ** 2
    y = e2[rezagos:]
    X = np.column_stack([np.ones(len(y))] + [e2[rezagos - k:-k] for k in range(1, rezagos + 1)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    r2 = 1 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)
    lm = len(y) * r2
    return lm, stats.chi2.sf(lm, rezagos)


# Valores críticos asintóticos de Dickey-Fuller (modelo con constante)
VC_ADF = {"1%": -3.43, "5%": -2.86, "10%": -2.57}


def adf(x, max_rezagos=None):
    """Prueba de Dickey-Fuller aumentada con constante.
    dy_t = a + g*y_{t-1} + sum d_i*dy_{t-i} + e_t ; H0: g = 0 (raíz unitaria).
    Selecciona el número de rezagos por AIC. Devuelve (estadístico t, rezagos)."""
    x = np.asarray(x, float)
    n = len(x)
    if max_rezagos is None:
        max_rezagos = int(np.floor(12 * (n / 100) ** 0.25))
    dx = np.diff(x)
    mejor = None
    for k in range(max_rezagos + 1):
        y = dx[max_rezagos:]
        cols = [np.ones(len(y)), x[max_rezagos:-1]]
        for i in range(1, k + 1):
            cols.append(dx[max_rezagos - i:len(dx) - i])
        X = np.column_stack(cols)
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ b
        sse = np.sum(res ** 2)
        m = len(y)
        aic = m * np.log(sse / m) + 2 * X.shape[1]
        if mejor is None or aic < mejor[0]:
            s2 = sse / (m - X.shape[1])
            cov = s2 * np.linalg.inv(X.T @ X)
            mejor = (aic, b[1] / np.sqrt(cov[1, 1]), k)
    return mejor[1], mejor[2]


# ----------------------------------------------------------------------------
# 3. Modelo ARMA(p,q) estimado por mínimos cuadrados condicionales (CSS)
# ----------------------------------------------------------------------------
def _residuos_arma(m, phi, theta, y):
    """Innovaciones e_t del ARMA sobre (y - m), con condiciones iniciales en 0."""
    ar = np.r_[1.0, -np.asarray(phi)]
    ma = np.r_[1.0, np.asarray(theta)]
    return lfilter(ar, ma, np.asarray(y, float) - m)


def _estable(phi, theta):
    """Estacionariedad (raíces de 1 - phi1 z - ... fuera del círculo unitario) e
    invertibilidad (raíces de 1 + theta1 z + ... fuera del círculo unitario)."""
    ok = True
    if len(phi):
        raices = np.roots(np.r_[-np.asarray(phi)[::-1], 1.0])
        ok = ok and bool(np.all(np.abs(raices) > 1.0001))
    if len(theta):
        raices = np.roots(np.r_[np.asarray(theta)[::-1], 1.0])
        ok = ok and bool(np.all(np.abs(raices) > 1.0001))
    return ok


def ajustar_arma(y, p, q):
    """Estima ARMA(p,q) con media m (si p=q=0 es solo la media).
    Devuelve dict con parámetros, residuos, log-verosimilitud, AIC y BIC."""
    y = np.asarray(y, float)
    n = len(y)

    def sse(par):
        m, phi, theta = par[0], par[1:1 + p], par[1 + p:1 + p + q]
        if not _estable(phi, theta):
            return 1e12
        e = _residuos_arma(m, phi, theta, y)[max(p, q):]
        return np.sum(e ** 2)

    x0 = np.r_[y.mean(), np.zeros(p + q)]
    if p + q == 0:
        par = x0
    else:
        res = optimize.minimize(sse, x0, method="Nelder-Mead",
                                options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})
        par = res.x
    m, phi, theta = par[0], par[1:1 + p], par[1 + p:1 + p + q]
    e = _residuos_arma(m, phi, theta, y)
    ef = e[max(p, q):]
    s2 = np.mean(ef ** 2)
    ll = -0.5 * len(ef) * (np.log(2 * np.pi * s2) + 1)
    k = p + q + 2
    return {"p": p, "q": q, "m": m, "phi": phi, "theta": theta,
            "c": m * (1 - np.sum(phi)), "sigma2": s2, "residuos": e,
            "loglik": ll, "aic": 2 * k - 2 * ll, "bic": k * np.log(len(ef)) - 2 * ll}


def pronostico_media(y, e, m, phi, theta):
    """Pronóstico de un paso de la media condicional."""
    w = np.asarray(y, float) - m
    pred = 0.0
    for i, f in enumerate(phi):
        pred += f * w[-1 - i]
    for j, t in enumerate(theta):
        pred += t * e[-1 - j]
    return m + pred


# ----------------------------------------------------------------------------
# 4. GARCH(1,1) por máxima verosimilitud (normal o t de Student)
# ----------------------------------------------------------------------------
def varianza_garch(e, omega, alpha, beta, s2_0=None):
    """Recursión sigma2_t = omega + alpha*e_{t-1}^2 + beta*sigma2_{t-1}."""
    e = np.asarray(e, float)
    if s2_0 is None:
        s2_0 = np.var(e)
    u = omega + alpha * e[:-1] ** 2
    resto = lfilter([1.0], [1.0, -beta], u, zi=[beta * s2_0])[0]
    return np.r_[s2_0, resto]


def _loglik_garch(par, e, dist):
    omega, alpha, beta = par[:3]
    s2 = varianza_garch(e, omega, alpha, beta)
    if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
        return -1e10
    if dist == "normal":
        ll = -0.5 * (np.log(2 * np.pi) + np.log(s2) + e ** 2 / s2)
    else:
        nu = par[3]
        ll = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
              - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(e ** 2 / (s2 * (nu - 2))))
    return np.sum(ll)


def _hessiana(f, x, h=None):
    x = np.asarray(x, float)
    k = len(x)
    h = np.maximum(np.abs(x) * 1e-4, 1e-6) if h is None else h
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k); ei[i] = h[i]
            ej = np.zeros(k); ej[j] = h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej)
                                 - f(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    return H


def ajustar_garch(e, dist="t"):
    """Estima GARCH(1,1) sobre las innovaciones e. dist: 'normal' o 't'.
    Devuelve parámetros, errores estándar, log-verosimilitud, AIC/BIC y sigma_t."""
    e = np.asarray(e, float)
    v = np.var(e)
    if dist == "normal":
        x0 = np.array([0.05 * v, 0.08, 0.88])
        cotas = [(1e-8, None), (1e-6, 0.6), (1e-6, 0.9999)]
        nombres = ["omega", "alpha", "beta"]
    else:
        x0 = np.array([0.05 * v, 0.08, 0.88, 8.0])
        cotas = [(1e-8, None), (1e-6, 0.6), (1e-6, 0.9999), (2.1, 100.0)]
        nombres = ["omega", "alpha", "beta", "nu"]

    def nll(par):
        if par[1] + par[2] >= 0.9999:
            return 1e10
        return -_loglik_garch(par, e, dist)

    res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=cotas)
    res = optimize.minimize(nll, res.x, method="Nelder-Mead",
                            options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 6000})
    par = res.x
    try:
        H = _hessiana(nll, par)
        ee = np.sqrt(np.abs(np.diag(np.linalg.inv(H))))
    except np.linalg.LinAlgError:
        ee = np.full(len(par), np.nan)
    ll = -res.fun
    k = len(par)
    s2 = varianza_garch(e, *par[:3])
    return {"dist": dist, "nombres": nombres, "par": par, "ee": ee, "loglik": ll,
            "aic": 2 * k - 2 * ll, "bic": k * np.log(len(e)) - 2 * ll,
            "sigma": np.sqrt(s2), "z": e / np.sqrt(s2)}


def persistencia(alpha, beta):
    return alpha + beta


def vida_media(alpha, beta):
    """Días que tarda un choque de volatilidad en disiparse a la mitad."""
    return np.log(0.5) / np.log(alpha + beta)


def pronostico_volatilidad(omega, alpha, beta, s2_siguiente, horizonte):
    """sigma^2_{t+h} = sigma_bar^2 + (alpha+beta)^(h-1) * (sigma^2_{t+1} - sigma_bar^2)."""
    sbar = omega / (1 - alpha - beta)
    h = np.arange(1, horizonte + 1)
    return sbar + (alpha + beta) ** (h - 1) * (s2_siguiente - sbar)


# ----------------------------------------------------------------------------
# 5. Valor en Riesgo (VaR) y pruebas de respaldo (backtesting)
# ----------------------------------------------------------------------------
def cuantil_t_estandar(nivel, nu):
    """Cuantil de una t con varianza 1."""
    return stats.t.ppf(nivel, nu) * np.sqrt((nu - 2) / nu)


def kupiec(violaciones, n, p0):
    """Prueba de cobertura incondicional de Kupiec (POF). Devuelve (LR, valor p)."""
    x = int(np.sum(violaciones))
    ph = x / n
    ll0 = xlogy(n - x, 1 - p0) + xlogy(x, p0)
    ll1 = xlogy(n - x, 1 - ph) + xlogy(x, ph)
    lr = -2 * (ll0 - ll1)
    return lr, stats.chi2.sf(lr, 1)


def christoffersen_ind(violaciones):
    """Prueba de independencia de Christoffersen. Devuelve (LR, valor p)."""
    v = np.asarray(violaciones, int)
    a, b = v[:-1], v[1:]
    n00 = np.sum((a == 0) & (b == 0)); n01 = np.sum((a == 0) & (b == 1))
    n10 = np.sum((a == 1) & (b == 0)); n11 = np.sum((a == 1) & (b == 1))
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll0 = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)
    ll1 = (xlogy(n00, 1 - p01) + xlogy(n01, p01)
           + xlogy(n10, 1 - p11) + xlogy(n11, p11))
    lr = -2 * (ll0 - ll1)
    return lr, stats.chi2.sf(lr, 1)
