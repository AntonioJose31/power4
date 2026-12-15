"""Método Power 4 - Escáner de Swing Trading + Paper Trading (Streamlit)."""
import math
import random
from io import StringIO
import numpy as np
import requests
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Power 4", page_icon="📈", layout="wide")

DEFAULT_TICKERS = (
    "AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO COST NFLX AMD ADBE CSCO PEP QCOM "
    "TXN INTU AMAT ISRG BKNG ADP GILD MU LRCX PANW KLAC SNPS CDNS MELI JPM V MA "
    "UNH XOM JNJ PG HD WMT BAC KO LLY ABBV CVX MRK CRM ORCL ACN MCD LIN ABT TMO "
    "DIS NKE CAT GS HON UBER PYPL INTC PFE"
)
ACCOUNTS = {10000: 60, 20000: 120, 50000: 150, 100000: 300}
ERRORS = ["Ninguno", "Entrada anticipada", "Entrada tardía", "No fijar stop",
          "Error de plataforma", "Presentación de resultados", "Entrada impulsiva"]
# Umbrales de forma (V / redondeado). Unidad: rangos medios de vela por vela. Ajustables en la barra lateral.
SHAPE = {"tol": 0.5, "v_width": 2, "v_slope": 0.5, "r_width": 4, "r_slope": 0.35}
STAGE_NAME = {1: "E1 Base", 2: "E2 Alcista", 3: "E3 Techo", 4: "E4 Bajista"}
MIRROR_STAGE = {1: 3, 2: 4, 3: 1, 4: 2}


# ---------------------------------------------------------------- datos
def _clean(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


@st.cache_data(ttl=3600, show_spinner=False)
def get_one(ticker):
    df = yf.download(ticker, period="5y", auto_adjust=True, progress=False)
    return _clean(df) if len(df) else df


@st.cache_data(ttl=3600, show_spinner=False)
def get_many(tickers, period="5y"):
    raw = yf.download(list(tickers), period=period, auto_adjust=True,
                      group_by="ticker", progress=False, threads=True)
    out = {}
    for t in tickers:
        try:
            d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
            if len(d):
                out[t] = d
        except Exception:
            pass
    return out


@st.cache_data(ttl=86400, show_spinner=False)
def index_tickers(name):
    """Componentes del S&P 500 ('sp500') o del NASDAQ 100 ('ndx') desde Wikipedia. Si falla, lanza error (no se cachea)."""
    url, col, minimo = {
        "sp500": ("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "Symbol", 400),
        "ndx": ("https://en.wikipedia.org/wiki/Nasdaq-100", "Ticker", 80),
    }[name]
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (power4-scanner)"}, timeout=20).text
    for tb in pd.read_html(StringIO(html)):
        if col in tb.columns:
            lista = tuple(dict.fromkeys(str(x).strip().upper().replace(".", "-") for x in tb[col].dropna()))
            if len(lista) >= minimo:
                return lista
    raise ValueError("lista no encontrada")


def weekly(d):
    return d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min",
                                    "Close": "last", "Volume": "sum"}).dropna()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def earnings_soon(ticker):
    """Devuelve la fecha si hay resultados en los próximos 10 días."""
    try:
        cal = yf.Ticker(ticker).calendar
        dates = cal.get("Earnings Date", []) if isinstance(cal, dict) else []
        today = pd.Timestamp.today().normalize()
        for d in dates:
            days = (pd.Timestamp(d) - today).days
            if 0 <= days <= 10:
                return str(pd.Timestamp(d).date())
    except Exception:
        pass
    return None


# ---------------------------------------------------------------- estructura
def mirror(d, s):
    """Para cortos se refleja el gráfico y se reutiliza la lógica de largos."""
    O, H, L, C = (d[c].values.astype(float) for c in ["Open", "High", "Low", "Close"])
    return (O, H, L, C) if s == 1 else (-O, -L, -H, -C)


def pivots(a, k=3, hi=True):
    """Índices de máximos (hi) o mínimos relevantes: estrictamente mayores/menores que k velas a cada lado."""
    a = np.asarray(a, dtype=float)
    if len(a) < 2 * k + 1:
        return []
    w = np.lib.stride_tricks.sliding_window_view(a, 2 * k + 1)
    c, left, right = w[:, k], w[:, :k], w[:, k + 1:]
    ok = (c > left.max(axis=1)) & (c > right.max(axis=1)) if hi else (c < left.min(axis=1)) & (c < right.min(axis=1))
    return [int(i) + k for i in np.nonzero(ok)[0]]


def stage(O, H, L, C):
    """Etapa en el gráfico (espejado: 2 = tendencia a favor)."""
    c = pd.Series(C)
    s20, s40 = c.rolling(20).mean().values, c.rolling(40).mean().values
    if np.isnan(s40[-1]) or np.isnan(s20[-16]):
        return 1
    g20 = (s20[-1] - s20[-6]) / abs(s20[-6])
    g40 = (s40[-1] - s40[-6]) / abs(s40[-6])
    piv = pivots(L, 3, False)
    ok = (not piv) or C[-1] >= L[piv[-1]]
    if g20 > 0.004 and g40 > 0 and C[-1] > s20[-1] - 0.03 * abs(s20[-1]) and ok:
        return 2
    if g20 < -0.004 and g40 < 0 and C[-1] < s20[-1]:
        return 4
    ref = s20[-36] if len(s20) >= 36 and not np.isnan(s20[-36]) else s20[-16]
    prev = (s20[-6] - ref) / abs(ref)
    return 3 if prev > 0.02 else 1  # venía de una subida clara -> techo; si no -> base


def real_stage(d, side="LARGO"):
    s = 1 if side == "LARGO" else -1
    st_ = stage(*mirror(d, s))
    return st_ if s == 1 else MIRROR_STAGE[st_]


# ---------------------------------------------------------------- patrón PC1 / PV1
def analyze(dd, dw, side, R, min_vol, allow_exc=False):
    s = 1 if side == "LARGO" else -1
    if len(dd) < 210 or len(dw) < 60:
        return None
    if dd["Volume"].rolling(20).mean().iloc[-1] < min_vol:
        return None
    if stage(*mirror(dw, s)) != 2 or stage(*mirror(dd, s)) != 2:
        return None
    O, H, L, C = mirror(dd, s)
    n, i = 0, len(H) - 1
    while i > 0 and H[i] < H[i - 1]:
        n, i = n + 1, i - 1
    sw = i  # vela del máximo del swing
    if not (3 <= n <= 5 or (allow_exc and n in (2, 6))):
        return None

    rng = H - L
    avg = pd.Series(rng).rolling(20).mean().values
    sma20 = pd.Series(C).rolling(20).mean().values

    entry = s * H[-1] * (1 + 0.003 * s)
    stop = s * min(L[-1], L[-2]) * (1 - 0.01 * s)
    real_sma = s * sma20[-1]
    dist = abs(entry - real_sma) / abs(real_sma) * 100
    if dist > 4.0:
        return None
    risk = abs(entry - stop)
    if risk == 0:
        return None

    # Exclusiones (regla del retest)
    flags = []
    j = sw + 1
    ov = [max(0, (min(H[k], H[k - 1]) - max(L[k], L[k - 1])) / max(rng[k], 1e-9))
          for k in range(sw + 1, len(H))]
    if np.mean(ov) > 0.65:
        flags.append("Inhalación congestionada")
    if j < len(H) and rng[j] >= 2 * avg[sw] and C[j] < O[j] and abs(C[j] - O[j]) / max(rng[j], 1e-9) > 0.7:
        flags.append("Arranca con GVS")
    if j < len(H) and O[j] < L[sw]:
        flags.append("Arranca con hueco profesional")
    if sw >= 8 and (C[sw] - C[sw - 8]) / abs(C[sw - 8]) > 0.20:
        flags.append("Impulso previo muy vertical")
    prev_piv = [H[k] for k in pivots(H, 3, True) if k < sw - 3 and k > sw - 45]
    if any(abs(H[sw] - h) / abs(h) < 0.015 for h in prev_piv):
        flags.append("Posible doble máximo")
    if flags:
        return None

    # Potenciadores
    body = abs(C[-1] - O[-1])
    ranges_ok = rng[-1] <= np.min(rng[-4:-1]) or body <= 0.25 * rng[-1]
    pots = []
    if min(O[-1], C[-1]) - L[-1] > body:
        pots.append("Cola de giro")
    if C[-1] > O[-1]:
        pots.append("Cambio de poder")
    if ranges_ok:
        pots.append("Vela estrecha")
    if any(abs(L[-1] - h) / abs(h) <= 0.015 for h in [H[k] for k in pivots(H, 3, True) if k < sw]):
        pots.append("Nivel menor")
    lo_body = np.minimum(O, C)[max(0, sw - 20):sw].min()
    hi_body = np.maximum(O, C)[sw]
    pull_low = np.minimum(O, C)[sw + 1:].min()
    retr = (hi_body - pull_low) / (hi_body - lo_body) if hi_body > lo_body else 0
    if 0.4 <= retr <= 0.6:
        pots.append("Retroceso 40-60%")
    if dist <= 3.0:
        pots.append("Entorno MMS20")
    score = 20 + 10 * len(pots)

    # Objetivo mínimo: extremo relevante previo a la izquierda
    cands = [s * H[k] for k in pivots(H, 3, True) if (s * H[k] - entry) * s > 0]
    target = min(cands, key=lambda v: abs(v - entry)) if cands else None

    close_real = float(dd["Close"].iloc[-1])
    return {
        "Ticker": "", "Lado": side, "Patrón": "PC1" if s == 1 else "PV1",
        "Puntos": score, "Cierre": round(close_real, 2),
        "Velas": n, "Dist MMS20 %": round(dist, 2), "Entrada": round(entry, 2),
        "Entrada máx": round(s * H[-1] * (1 + 0.008 * s), 2),
        "Stop": round(stop, 2),
        "Objetivo": round(float(target), 2) if target is not None else None,
        "Riesgo %": round(risk / entry * 100, 2),
        "R/B": round(abs(target - entry) / risk, 2) if target is not None else None,
        "Acciones": math.floor(R / risk), "Retroceso %": round(retr * 100),
        "Potenciadores": ", ".join(pots) or "-",
    }


# ---------------------------------------------------------------- patrón 1-2-3
def analyze_123(dd, dw, side, R, min_vol):
    """Vela 1 = GVS tras consolidación; Vela 2 = 1-3 velas de pausa en el 30% superior de su cuerpo."""
    s = 1 if side == "LARGO" else -1
    if len(dd) < 210 or len(dw) < 60:
        return None
    if dd["Volume"].rolling(20).mean().iloc[-1] < min_vol:
        return None
    O, H, L, C = mirror(dd, s)
    rng = H - L
    avg = pd.Series(rng).rolling(20).mean().values
    sma20 = pd.Series(C).rolling(20).mean().values

    found = None
    for n in range(1, 31):  # nº de velas de pausa (sin tope de método; 30 es solo el límite de búsqueda)
        i1 = len(H) - 1 - n
        if i1 < 30:
            break
        body1 = C[i1] - O[i1]
        # Vela 1: gran vela sólida a favor, rango >= 2x la media de 20 sesiones, mechas pequeñas
        if body1 <= 0 or rng[i1] < 2 * avg[i1 - 1] or body1 / rng[i1] < 0.7:
            continue
        # Consolidación previa (6 velas con rango total contenido)
        if H[i1 - 6:i1].max() - L[i1 - 6:i1].min() > 4 * avg[i1 - 1]:
            continue
        # Pausas: cuerpo dentro del 30% superior del cuerpo de la vela 1 y sin superar el
        # máximo más alto de la vela 1 y las pausas anteriores (si lo supera, ya activa el patrón)
        zone_low = C[i1] - 0.3 * body1
        run_max = H[i1]
        ok = True
        for k in range(i1 + 1, len(H)):
            if min(O[k], C[k]) < zone_low or max(O[k], C[k]) > C[i1] or H[k] > run_max:
                ok = False
                break
            run_max = max(run_max, H[k])
        if ok:
            found = (n, i1)
            break
    if not found:
        return None
    n, i1 = found

    top = H[i1:].max()  # máximo más alto (mínimo más bajo en cortos) de vela 1 y pausas
    entry = s * top * (1 + 0.003 * s)
    entry_max = s * top * (1 + 0.008 * s)
    stop = s * min(L[-1], L[-2]) * (1 - 0.01 * s)
    risk = abs(entry - stop)
    if risk == 0:
        return None

    # Jerarquía: cerca de la MMS20 y sin resistencias inmediatas a la izquierda
    dist1 = abs(L[i1] - sma20[i1]) / abs(sma20[i1]) * 100
    near = dist1 <= 3.0
    margin = 0.05 * abs(H[i1])
    res = any(H[i1] < H[k] <= H[i1] + margin for k in pivots(H, 3, True) if i1 - 60 <= k < i1 - 3)
    if near and not res:
        prio, lot_factor = "Máxima", 1.0
    elif near:
        prio, lot_factor = "Alta (resistencia cercana)", 1.0
    else:
        prio, lot_factor = "Operable lejos de MMS20: reducir lote 50%", 0.5

    cands = [s * H[k] for k in pivots(H, 3, True) if (s * H[k] - entry) * s > 0]
    target = min(cands, key=lambda v: abs(v - entry)) if cands else None

    return {
        "Ticker": "", "Lado": side, "Patrón": "-".join(str(i) for i in range(1, n + 3)),
        "Puntos": np.nan,
        "Cierre": round(float(dd["Close"].iloc[-1]), 2), "Velas": n,
        "Dist MMS20 %": round(dist1, 2), "Entrada": round(entry, 2), "Entrada máx": round(entry_max, 2),
        "Stop": round(stop, 2),
        "Objetivo": round(float(target), 2) if target is not None else None,
        "Riesgo %": round(risk / entry * 100, 2),
        "R/B": round(abs(target - entry) / risk, 2) if target is not None else None,
        "Acciones": math.floor(R * lot_factor / risk), "Retroceso %": None,
        "Potenciadores": "-", "Prioridad": prio, "Semanal": STAGE_NAME[real_stage(dw)],
    }


# ---------------------------------------------------------------- acunamiento / PRCA-PRCB / transiciones
def analyze_cradle(dd, dw, side, R, min_vol):
    """Acunamiento: mínimos sobre la MMS20 sin cortarla (máximos bajo ella en cortos); no se alejan >1% dos velas seguidas.
    E2 + volumen decreciente -> PRCA/PRCB. E1 (o E3 en cortos) con extremos crecientes -> Transición A/C."""
    s = 1 if side == "LARGO" else -1
    if len(dd) < 210 or len(dw) < 60:
        return None
    if dd["Volume"].rolling(20).mean().iloc[-1] < min_vol:
        return None
    O, H, L, C = mirror(dd, s)
    V = dd["Volume"].values.astype(float)
    cs = pd.Series(C)
    sma20, sma200 = cs.rolling(20).mean().values, cs.rolling(200).mean().values
    n = len(C)

    for off in (1, 0):  # 1 = ruptura hoy sobre un acunamiento que acabó ayer; 0 = acunamiento pendiente
        end = n - 1 - off
        run, k, far_next = 0, end, False
        while k >= 0 and run < 15 and not np.isnan(sma20[k]) and L[k] > sma20[k]:
            far = (L[k] - sma20[k]) / abs(sma20[k]) > 0.01
            if far and far_next:
                break
            run, far_next, k = run + 1, far, k - 1
        if run < 2:
            continue
        st = end - run + 1
        stg = stage(O[:end + 1], H[:end + 1], L[:end + 1], C[:end + 1])
        vol = V[st:end + 1]
        runmax = H[st:end + 1].max()
        if stg == 2:
            tipo = "PRCA" if s == 1 else "PRCB"
            dec = (np.polyfit(np.arange(run), vol, 1)[0] < 0) if run >= 3 else vol[-1] < vol[0]
            if not dec:
                continue
        elif stg == 1:
            tipo = "Transición A" if s == 1 else "Transición C"
            if not L[end] > L[st]:  # extremos crecientes
                continue
        else:
            continue

        piv = [i for i in pivots(H, 3, True) if n - 120 <= i <= n - 4]
        res = [H[i] for i in piv if H[i] > runmax]
        rmayor = min(res) if res else runmax  # Resistencia (Soporte en cortos) Mayor más cercana
        trigger = runmax if tipo.startswith("PRC") else rmayor
        entry = s * trigger * (1 + 0.003 * s)
        entry_max = s * trigger * (1 + 0.008 * s)
        if off == 1:
            if not ((s * H[-1] - entry) * s >= 0 and (tipo.startswith("Trans") or V[-1] > vol.mean())):
                continue
            estado = "ACTIVADA hoy" + (" con volumen" if tipo.startswith("PRC") else "")
        else:
            estado = "Pendiente: vigilar rotura"
        stop = s * min(L[-1], L[-2]) * (1 - 0.01 * s)
        risk = abs(entry - stop)
        if risk == 0:
            continue
        cands = [s * H[i] for i in pivots(H, 3, True) if (s * H[i] - entry) * s > 0]
        target = min(cands, key=lambda v: abs(v - entry)) if cands else None
        gap200 = (sma200[-1] - C[-1]) / abs(C[-1]) * 100
        if gap200 < 0:
            m200 = "MMS200 a favor"
        elif gap200 <= 3:
            m200 = f"MMS200 frena ({gap200:.1f}% por delante)"
        else:
            m200 = "MMS200 en contra (lejos)"
        notas = f"{m200}; volumen pausa {'decreciente' if (run < 3 and vol[-1] < vol[0]) or (run >= 3 and np.polyfit(np.arange(run), vol, 1)[0] < 0) else 'no decreciente'}"
        return {
            "Ticker": "", "Lado": side, "Patrón": tipo, "Puntos": np.nan,
            "Cierre": round(float(dd["Close"].iloc[-1]), 2), "Velas": run,
            "Dist MMS20 %": round((L[-1] - sma20[-1]) / abs(sma20[-1]) * 100, 2),
            "Entrada": round(entry, 2), "Entrada máx": round(entry_max, 2), "Stop": round(stop, 2),
            "Objetivo": round(float(target), 2) if target is not None else None,
            "Riesgo %": round(risk / entry * 100, 2),
            "R/B": round(abs(target - entry) / risk, 2) if target is not None else None,
            "Acciones": math.floor(R / risk), "Retroceso %": None, "Potenciadores": "-",
            "Prioridad": estado, "Semanal": STAGE_NAME[real_stage(dw)], "Notas": notas,
        }
    return None


# ---------------------------------------------------------------- explosivos contra-tendencia ExA / ExB
def analyze_explosive(dd, dw, side, R, min_vol):
    """ExA (largo) / ExB (corto): precio >=10% lejos de la MMS20, 5+ velas seguidas, semanal+diario alineados
    en contra de la operación, vela de giro y volumen novato (>= 2x la media)."""
    s = 1 if side == "LARGO" else -1
    if len(dd) < 210 or len(dw) < 60:
        return None
    if dd["Volume"].rolling(20).mean().iloc[-1] < min_vol:
        return None
    O, H, L, C = mirror(dd, s)
    if stage(*mirror(dw, s)) != 4 or stage(O, H, L, C) != 4:   # tendencia en contra de la operación
        return None
    V = dd["Volume"].values.astype(float)
    sma20 = pd.Series(C).rolling(20).mean().values
    ext = (sma20[-1] - C[-1]) / abs(sma20[-1]) * 100
    if ext < 10:
        return None
    run, k = 0, len(C) - 2
    while k > 0 and C[k] < C[k - 1]:
        run, k = run + 1, k - 1
    if run < 5:
        return None
    body, rng = abs(C[-1] - O[-1]), H[-1] - L[-1]
    avg_rng = float(np.mean(H[-21:-1] - L[-21:-1]))
    giro = []
    if min(O[-1], C[-1]) - L[-1] > body:
        giro.append("cola de giro")
    if rng > 0 and body <= 0.1 * rng:
        giro.append("doji")
    if rng <= 0.7 * avg_rng:
        giro.append("VRE")
    elif body <= 0.25 * avg_rng:
        giro.append("VCE")
    if O[-1] < L[-2] and C[-1] > O[-1]:
        giro.append("hueco novato")
    if not giro:
        return None
    vsma = float(np.mean(V[-21:-1]))
    if vsma <= 0 or V[-1] < 2 * vsma:
        return None
    n = len(C)
    entry = s * H[-1] * (1 + 0.003 * s)
    entry_max = s * H[-1] * (1 + 0.008 * s)
    stop = s * min(L[-1], L[-2]) * (1 - 0.01 * s)
    risk = abs(entry - stop)
    if risk == 0:
        return None
    cands = [s * H[i] for i in pivots(H, 3, True) if (s * H[i] - entry) * s > 0]
    target = min(cands, key=lambda v: abs(v - entry)) if cands else None
    return {
        "Ticker": "", "Lado": side, "Patrón": "ExA" if s == 1 else "ExB", "Puntos": np.nan,
        "Cierre": round(float(dd["Close"].iloc[-1]), 2), "Velas": run,
        "Dist MMS20 %": round(-ext, 2), "Entrada": round(entry, 2), "Entrada máx": round(entry_max, 2),
        "Stop": round(stop, 2),
        "Objetivo": round(float(target), 2) if target is not None else None,
        "Riesgo %": round(risk / entry * 100, 2),
        "R/B": round(abs(target - entry) / risk, 2) if target is not None else None,
        "Acciones": math.floor(R / risk), "Retroceso %": None, "Potenciadores": "-",
        "Prioridad": "Contra tendencia (~5% de la operativa): stop vela a vela",
        "Semanal": STAGE_NAME[real_stage(dw)],
        "Notas": f"Extensión {ext:.1f}% de MMS20 (en {s * sma20[-1]:.2f}); {run} velas seguidas; "
                 f"giro: {', '.join(giro)}; volumen x{V[-1] / vsma:.1f}",
    }


def detect_all(dd, dw, side, R, min_vol, allow_exc=False):
    out = []
    for r in (analyze(dd, dw, side, R, min_vol, allow_exc), analyze_123(dd, dw, side, R, min_vol),
              analyze_cradle(dd, dw, side, R, min_vol), analyze_explosive(dd, dw, side, R, min_vol)):
        if r:
            out.append(r)
    return out


# ---------------------------------------------------------------- alertas estructurales
def structural_alerts(dd, far_pct=8.0):
    """Isla, Trampa, Shakeout, Envolvente en soporte/resistencia y VRI/VVI (sobre las últimas 130 velas)."""
    out = []
    t = dd.tail(130)
    n = len(t)
    if n < 60:
        return out
    Hr, Lr = t["High"].values.astype(float), t["Low"].values.astype(float)

    # Patrón Isla: velas aisladas entre dos huecos opuestos (el último hueco, en las 3 últimas velas)
    for a in range(max(1, n - 13), n - 1):
        if Lr[a] > Hr[a - 1]:  # hueco alcista
            for b in range(a + 1, min(n, a + 11)):
                if b >= n - 3 and Hr[b] < Lr[b - 1] and Lr[a:b].min() > Hr[a - 1] and Hr[b] < Lr[a:b].min():
                    out.append(f"Isla techo (bajista, {b - a} velas)")
        if Hr[a] < Lr[a - 1]:  # hueco bajista
            for b in range(a + 1, min(n, a + 11)):
                if b >= n - 3 and Lr[b] > Hr[b - 1] and Hr[a:b].max() < Lr[a - 1] and Lr[b] > Hr[a:b].max():
                    out.append(f"Isla suelo (alcista, {b - a} velas)")

    for s in (1, -1):
        O, Hm, Lm, C = mirror(t, s)
        sma20 = pd.Series(C).rolling(20).mean().values
        # Trampa / corredor cansado: ruptura en la 5ª+ vela, lejos de la MMS20, negada al día siguiente
        j, run, k = n - 2, 0, n - 2
        while k > 0 and C[k] > C[k - 1]:
            run, k = run + 1, k - 1
        if run >= 5 and Hm[j] > Hm[j - 5:j].max():
            dist = (C[j] - sma20[j]) / abs(sma20[j]) * 100
            if dist >= far_pct and C[-1] < min(O[j], C[j]):
                out.append("Trampa alcista (riesgo bajista)" if s == 1 else "Trampa bajista (riesgo alcista)")
        # Pivotes de soporte (en espejo: resistencia para s=-1) de las últimas ~70 velas
        piv = [i for i in pivots(Lm, 3, False) if n - 70 <= i <= n - 8]
        # Shakeout: falsa ruptura del nivel recuperada en 1-2 velas
        for pi in piv:
            S = Lm[pi]
            if any(C[q] < S and C[q - 1] >= S for q in (n - 3, n - 2)) and C[-1] > S:
                out.append("Shakeout alcista (soporte recuperado)" if s == 1
                           else "Shakeout bajista (resistencia recuperada)")
                break
        # Envolvente en soporte/resistencia
        if C[-1] > O[-1] and O[-2] > C[-2] and O[-1] <= C[-2] and C[-1] >= O[-2]:
            if any(abs(Lm[-1] - Lm[pi]) / abs(Lm[pi]) <= 0.015 for pi in piv):
                out.append("Envolvente alcista en soporte" if s == 1 else "Envolvente bajista en resistencia")
        # VRI / VVI: vela contraria a la tendencia ignorada (el precio cierra más allá de su extremo)
        if stage(O, Hm, Lm, C) == 2 and O[-2] > C[-2] and C[-1] > Hm[-2]:
            out.append("VRI vela roja ignorada (sigue al alza)" if s == 1 else "VVI vela verde ignorada (sigue a la baja)")
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------- avisos de cambio de tendencia
def _trend_events(O, H, L, C, s):
    """Cambios de etapa sobre arrays espejados (en el gráfico espejado la tendencia vigilada es alcista)."""
    n = len(C)
    out = []
    if n < 70:
        return out
    # 1) Fin de etapa: cierre bajo el último mínimo relevante creciente (-> E3) o exhalación que
    #    elimina 2+ mínimos relevantes crecientes a cierre (-> E4)
    piv = [i for i in pivots(L, 3, False) if n - 90 <= i <= n - 4]
    seq = []
    for i in piv[::-1]:
        if not seq or L[i] < L[seq[-1]]:
            seq.append(i)
        else:
            break
    seq = seq[::-1]
    if len(seq) >= 2 and stage(O[:-1], H[:-1], L[:-1], C[:-1]) == 2:
        lv = [L[i] for i in seq]
        if C[-1] < lv[-1] and C[-2] >= lv[-1]:
            elim = sum(1 for v in lv if C[-1] < v)
            if s == 1:
                out.append("Cambio de tendencia: exhalación elimina 2+ mínimos relevantes crecientes (E2 -> E4)"
                           if elim >= 2 else
                           "Cambio de tendencia: cierre bajo el último mínimo relevante creciente (E2 -> E3)")
            else:
                out.append("Cambio de tendencia: exhalación supera 2+ máximos relevantes decrecientes (E4 -> E2)"
                           if elim >= 2 else
                           "Cambio de tendencia: cierre sobre el último máximo relevante decreciente (E4 -> E1)")
    # 2) Doble techo (doble suelo en el espejo)
    peaks = [i for i in pivots(H, 3, True) if n - 80 <= i <= n - 4]
    if len(peaks) >= 2:
        a, b = peaks[-2], peaks[-1]
        if (a >= 45 and 5 <= b - a <= 60 and b >= n - 25
                and abs(H[a] - H[b]) / abs(H[a]) <= 0.015
                and stage(O[:a + 1], H[:a + 1], L[:a + 1], C[:a + 1]) in (2, 3)
                and C[-1] < max(H[a], H[b])):
            valley = L[a:b + 1].min()
            nombre = "Doble techo" if s == 1 else "Doble suelo"
            if C[-1] < valley and max(C[-3:-1]) >= valley:
                out.append(f"{nombre} CONFIRMADO: cierre {'bajo' if s == 1 else 'sobre'} el valle ({s * valley:.2f})")
            elif C[-1] >= valley:
                out.append(f"{nombre} en formación (vigila cierre {'bajo' if s == 1 else 'sobre'} {s * valley:.2f})")
    return out


# ---------------------------------------------------------------- formas: V y redondeado
def _shape_events(O, H, L, C, s):
    """Vuelta en V o techo/suelo redondeado alrededor del último máximo relevante (en el gráfico espejado)."""
    n = len(C)
    out = []
    if n < 70:
        return out
    piv = [i for i in pivots(H, 3, True) if n - 30 <= i <= n - 4]
    if not piv:
        return out
    p = piv[-1]
    if p < 45 or stage(O[:p + 1], H[:p + 1], L[:p + 1], C[:p + 1]) not in (2, 3):
        return out
    avg = float(np.mean(H[-20:] - L[-20:]))
    if avg <= 0:
        return out
    lw, rw = min(8, p), min(8, n - 1 - p)
    sl = (C[p] - C[p - lw]) / lw / avg   # velocidad de subida hasta el vértice (rangos por vela)
    sr = (C[p] - C[p + rw]) / rw / avg   # velocidad de bajada desde el vértice
    if sl <= 0 or sr <= 0:
        return out
    win = C[p - lw:p + rw + 1]
    ancho = int((win >= win.max() - SHAPE["tol"] * avg).sum())  # velas pegadas al vértice
    hace = n - 1 - p
    if ancho <= SHAPE["v_width"] and sl >= SHAPE["v_slope"] and sr >= SHAPE["v_slope"]:
        out.append(f"{'Vuelta en V invertida (posible techo)' if s == 1 else 'Vuelta en V (posible suelo)'}, "
                   f"vértice hace {hace} velas")
    elif ancho >= SHAPE["r_width"] and sl <= SHAPE["r_slope"] and sr <= SHAPE["r_slope"]:
        x = np.arange(len(win))
        a2, b2, c2 = np.polyfit(x, win, 2)
        ss_res = float(np.sum((win - np.polyval([a2, b2, c2], x)) ** 2))
        ss_tot = float(np.sum((win - win.mean()) ** 2)) or 1e-9
        if a2 < 0 and 1 - ss_res / ss_tot >= 0.7:
            out.append(f"{'Techo redondeado (posible)' if s == 1 else 'Suelo redondeado (posible)'}, "
                       f"vértice hace {hace} velas")
    return out


def trend_alerts(dd, dw):
    """Avisos de cambio de tendencia en diario y semanal; revisa también la vela anterior."""
    out = []
    for nombre, d in (("Diario", dd), ("Semanal", dw)):
        for s in (1, -1):
            O, H, L, C = mirror(d, s)
            for txt in _shape_events(O, H, L, C, s):
                out.append(f"{nombre}: {txt}")
            for cut in (0, 1):  # última vela y la anterior
                end = len(C) - cut
                for txt in _trend_events(O[:end], H[:end], L[:end], C[:end], s):
                    if cut and "en formación" in txt:
                        continue  # "en formación" solo se muestra con la última vela
                    out.append(f"{nombre}: {txt}" + (" (ayer)" if cut else ""))
    out = list(dict.fromkeys(out))
    hoy = {x for x in out if not x.endswith("(ayer)")}
    return [x for x in out if not (x.endswith(" (ayer)") and x[:-7] in hoy)]


# ---------------------------------------------------------------- backtest
def run_backtest(data, start, capital, risk, max_pos, max_days, commission, sides, allow_exc, min_vol, progress=None):
    """Simula el método día a día usando solo datos hasta cada fecha. Devuelve (operaciones, curva de capital, resumen)."""
    arr = {t: tuple(d[c].values.astype(float) for c in ("Open", "High", "Low", "Close")) for t, d in data.items()}
    idx_map = {t: {ts: i for i, ts in enumerate(d.index)} for t, d in data.items()}
    cal = sorted(set().union(*[set(d.index) for d in data.values()]))
    cal = [x for x in cal if x >= pd.Timestamp(start)]
    open_, pending, trades, equity = {}, [], [], []
    st_ = {"realized": 0.0, "placed": 0, "filled": 0}

    def invested():
        return sum(p_["fill"] * p_["shares"] for p_ in open_.values())

    def close_trade(t, pos, dt, price, reason):
        pnl = pos["sgn"] * (price - pos["fill"]) * pos["shares"] - 2 * commission
        st_["realized"] += pnl
        risk_eur = abs(pos["fill"] - pos["stop0"]) * pos["shares"]
        trades.append({
            "Ticker": t, "Lado": pos["side"], "Patrón": pos["pattern"], "Fecha señal": pos["sig_date"].date(),
            "Fecha entrada": pos["entry_date"].date(), "Entrada": round(pos["fill"], 2),
            "Stop inicial": round(pos["stop0"], 2), "Acciones": pos["shares"],
            "Fecha salida": dt.date(), "Salida": round(price, 2), "Motivo": reason, "Días": pos["k"],
            "Resultado €": round(pnl, 2), "R": round(pnl / risk_eur, 2) if risk_eur else 0.0,
        })
        del open_[t]

    for di, dt in enumerate(cal):
        # a) gestionar posiciones abiertas antes de hoy: stop, tiempo y trailing
        for t, pos in list(open_.items()):
            p = idx_map[t].get(dt)
            if p is None:
                continue
            O_, H_, L_, C_ = arr[t]
            pos["k"] += 1
            pos["last"] = C_[p]
            sgn, stop, exit_price, reason = pos["sgn"], pos["stop"], None, ""
            if sgn == 1 and O_[p] <= stop or sgn == -1 and O_[p] >= stop:
                exit_price, reason = O_[p], "Stop (hueco)"
            elif sgn == 1 and L_[p] <= stop or sgn == -1 and H_[p] >= stop:
                exit_price, reason = stop, "Stop"
            elif max_days and pos["k"] >= max_days:
                exit_price, reason = C_[p], f"Tiempo ({max_days} días)"
            elif pos["k"] >= 3 and p >= 2:  # tras 2 días de holgura, trailing si la vela avanza en precio y rango
                if sgn == 1 and H_[p] > H_[p - 1] and L_[p] > L_[p - 1]:
                    pos["stop"] = max(stop, min(L_[p - 1], L_[p - 2]) * 0.99)
                elif sgn == -1 and H_[p] < H_[p - 1] and L_[p] < L_[p - 1]:
                    pos["stop"] = min(stop, max(H_[p - 1], H_[p - 2]) * 1.01)
            if exit_price is not None:
                close_trade(t, pos, dt, exit_price, reason)
        # b) ejecutar las órdenes de ayer
        for od in pending:
            t = od["ticker"]
            p = idx_map[t].get(dt)
            if t in open_ or p is None or len(open_) >= max_pos:
                continue
            o, h, l, c = (a_[p] for a_ in arr[t])
            sgn, E, M = od["sgn"], od["entry"], od["entry_max"]
            if sgn == 1:
                fill = None if o > M else (o if o >= E else (E if h >= E else None))
            else:
                fill = None if o < M else (o if o <= E else (E if l <= E else None))
            if fill is None:
                continue
            stop0 = min(l, od["sig_low"]) * 0.99 if sgn == 1 else max(h, od["sig_high"]) * 1.01
            if sgn * (fill - stop0) <= 0:
                continue
            if fill * od["shares"] > capital + st_["realized"] - invested():
                continue
            open_[t] = {"side": od["side"], "sgn": sgn, "pattern": od["pattern"], "sig_date": od["sig_date"],
                        "entry_date": dt, "fill": fill, "shares": od["shares"], "stop": stop0, "stop0": stop0,
                        "k": 1, "last": c}
            st_["filled"] += 1
        pending = []
        # c) valorar la cartera al cierre
        unreal = sum(p_["sgn"] * (p_["last"] - p_["fill"]) * p_["shares"] for p_ in open_.values())
        equity.append((dt, capital + st_["realized"] + unreal))
        # d) buscar señales al cierre de hoy -> órdenes para mañana
        if di < len(cal) - 1 and len(open_) < max_pos:
            best = {}
            for t, d in data.items():
                p = idx_map[t].get(dt)
                if t in open_ or p is None or p < 329:
                    continue
                sl = d.iloc[p - 329:p + 1]
                dw = weekly(sl)
                for sd in sides:
                    for r in detect_all(sl, dw, sd, risk, min_vol, allow_exc):
                        if "ACTIVADA" in str(r.get("Prioridad", "")) or r["Acciones"] < 1:
                            continue
                        pts = 0 if pd.isna(r["Puntos"]) else r["Puntos"]
                        rb = r["R/B"] if r["R/B"] is not None and not pd.isna(r["R/B"]) else 0
                        if t not in best or (pts, rb) > best[t][0]:
                            best[t] = ((pts, rb), sd, r, p)
            cash = capital + st_["realized"] - invested()
            slots = max_pos - len(open_)
            for t, (_, sd, r, p) in sorted(best.items(), key=lambda kv: kv[1][0], reverse=True):
                if len(pending) >= slots:
                    break
                cost = r["Entrada"] * r["Acciones"]
                if cost > cash:
                    continue
                cash -= cost
                _, H_, L_, _ = arr[t]
                pending.append({"ticker": t, "side": sd, "sgn": 1 if sd == "LARGO" else -1, "pattern": r["Patrón"],
                                "entry": r["Entrada"], "entry_max": r["Entrada máx"], "shares": int(r["Acciones"]),
                                "sig_low": L_[p], "sig_high": H_[p], "sig_date": dt})
            st_["placed"] += len(pending)
        if progress:
            progress((di + 1) / len(cal), dt)

    if cal:
        for t, pos in list(open_.items()):
            close_trade(t, pos, cal[-1], pos["last"], "Abierta (valorada al último cierre)")
    tdf = pd.DataFrame(trades)
    eq = pd.Series({d_: v for d_, v in equity}, dtype=float)
    return tdf, eq, backtest_stats(tdf, eq, capital, st_)


def backtest_stats(tdf, eq, capital, st_):
    out = {"ordenes": st_["placed"], "ejecutadas": st_["filled"], "n": len(tdf)}
    if tdf.empty:
        return out
    win = tdf[tdf["Resultado €"] > 0]
    loss = tdf[tdf["Resultado €"] <= 0]
    gw, gl = win["Resultado €"].sum(), abs(loss["Resultado €"].sum())
    peak = eq.cummax()
    out.update({
        "total": round(float(tdf["Resultado €"].sum()), 2),
        "rend_pct": round(float(tdf["Resultado €"].sum()) / capital * 100, 2),
        "aciertos": round(len(win) / len(tdf) * 100, 1),
        "ganancia_media": round(float(win["Resultado €"].mean()), 2) if len(win) else 0.0,
        "perdida_media": round(float(loss["Resultado €"].mean()), 2) if len(loss) else 0.0,
        "pf": round(gw / gl, 2) if gl else None,
        "esperanza_R": round(float(tdf["R"].mean()), 2),
        "dd_eur": round(float((eq - peak).min()), 2),
        "dd_pct": round(float((eq / peak - 1).min() * 100), 2),
        "dias_medios": round(float(tdf["Días"].mean()), 1),
    })
    return out


# ---------------------------------------------------------------- gráficos
def make_fig(d, title, levels=None, bars=130):
    c = d["Close"]
    sma = {n: c.rolling(n).mean() for n in (20, 40, 200)}
    vsma = d["Volume"].rolling(20).mean()
    t = d.tail(bars)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=t.index, open=t.Open, high=t.High, low=t.Low, close=t.Close,
                                 name="Precio"), row=1, col=1)
    for n, col in ((20, "green"), (40, "orange"), (200, "blue")):
        fig.add_trace(go.Scatter(x=t.index, y=sma[n].loc[t.index], name=f"MMS{n}",
                                 line=dict(color=col, width=1.5)), row=1, col=1)
    fig.add_trace(go.Bar(x=t.index, y=t.Volume, name="Volumen", marker_color="gray"), row=2, col=1)
    fig.add_trace(go.Scatter(x=t.index, y=vsma.loc[t.index], name="MMS20 vol",
                             line=dict(color="red", width=1)), row=2, col=1)
    for name, val, col in (levels or []):
        fig.add_hline(y=val, line_dash="dash", line_color=col, annotation_text=name, row=1, col=1)
    fig.update_layout(title=title, xaxis_rangeslider_visible=False, height=480,
                      dragmode="pan",
                      margin=dict(l=5, r=5, t=40, b=5), legend=dict(orientation="h"))
    return fig


# ---------------------------------------------------------------- UI
st.title("📈 Método Power 4")
st.caption("Swing trading 2-10 días · Datos yfinance (precios ajustados) · Paper trading. "
           "Herramienta educativa, no es asesoramiento financiero.")

# Contexto de mercado
with st.container():
    cols = st.columns(2)
    for col, (sym, nm) in zip(cols, (("^GSPC", "S&P 500"), ("^NDX", "NASDAQ 100"))):
        try:
            dm = get_one(sym)
            col.metric(nm, f"S: {STAGE_NAME[real_stage(weekly(dm))]}",
                       f"D: {STAGE_NAME[real_stage(dm)]}", delta_color="off")
        except Exception:
            col.metric(nm, "sin datos")
    st.info("Recuerda: 95% de las operaciones a favor de tendencia y solo 5% contra tendencia.")

with st.sidebar:
    st.header("Parámetros")
    cap = st.selectbox("Capital virtual (€)", list(ACCOUNTS), format_func=lambda x: f"{x:,} €")
    R = st.number_input("Riesgo máximo R (€)", value=float(ACCOUNTS[cap]), step=10.0)
    min_vol = st.number_input("Liquidez mín. (MMS20 volumen)", value=300000, step=50000)
    allow_exc = st.checkbox("Permitir 2 o 6 velas (excepcional)")
    with st.expander("Ajuste de formas (V / redondeado)"):
        st.caption("Unidades: rangos medios de vela. Ajusta mirando el gráfico.")
        SHAPE["tol"] = st.number_input("Tolerancia al vértice", 0.1, 2.0, SHAPE["tol"], 0.1)
        SHAPE["v_width"] = st.number_input("V: velas máx. en el vértice", 1, 4, SHAPE["v_width"])
        SHAPE["v_slope"] = st.number_input("V: pendiente mínima", 0.1, 2.0, SHAPE["v_slope"], 0.05)
        SHAPE["r_width"] = st.number_input("Redondeado: velas mín. en el vértice", 3, 12, SHAPE["r_width"])
        SHAPE["r_slope"] = st.number_input("Redondeado: pendiente máxima", 0.05, 1.0, SHAPE["r_slope"], 0.05)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🔎 Escáner", "📊 Visor", "🧮 Calculadora", "📒 Diario", "🧪 Backtest"])

# --- 1. Escáner
with tab1:
    tick_txt = st.text_area("Tickers (separados por espacio)", DEFAULT_TICKERS, height=100)
    sides = st.multiselect("Lados", ["LARGO", "CORTO"], default=["LARGO", "CORTO"])
    def run_scan(tickers, label):
        chunks = [tickers[i:i + 100] for i in range(0, len(tickers), 100)]
        data, dbar = {}, st.progress(0.0, text="Descargando datos...")
        for i, ch in enumerate(chunks):
            data.update(get_many(tuple(ch), "3y"))
            dbar.progress((i + 1) / len(chunks), text=f"Descargando datos... {i + 1}/{len(chunks)}")
        dbar.empty()
        rows, alert_rows, bar = [], [], st.progress(0.0, text="Analizando...")
        for k, (t, dd) in enumerate(data.items()):
            bar.progress((k + 1) / len(data))
            try:
                dw = weekly(dd)
                liquid = dd["Volume"].rolling(20).mean().iloc[-1] >= min_vol
                al = (structural_alerts(dd) + trend_alerts(dd, dw)) if liquid else []
                if al:
                    alert_rows.append({"Ticker": t, "Cierre": round(float(dd["Close"].iloc[-1]), 2),
                                       "Alertas": "; ".join(al)})
                for sd in sides:
                    for r in detect_all(dd, dw, sd, R, min_vol, allow_exc):
                        r["Ticker"] = t
                        e = earnings_soon(t)
                        r["Resultados"] = f"🔴 {e} PROHIBIDO mantener" if e else "OK"
                        r["Alertas"] = "; ".join(al) if al else "-"
                        rows.append(r)
            except Exception:
                continue
        bar.empty()
        st.session_state["alerts"] = pd.DataFrame(alert_rows)
        st.session_state["scan"] = (pd.DataFrame(rows).sort_values("Puntos", ascending=False, na_position="last")
                                    if rows else pd.DataFrame())
        st.session_state["scanned"] = len(data)
        st.session_state["requested"] = len(tickers)
        st.session_state["scan_label"] = label

    c1, c2, c3 = st.columns(3)
    go_list = c1.button("Escanear lista", type="primary")
    go_sp = c2.button("S&P 500")
    go_ndx = c3.button("NASDAQ 100")
    if go_list:
        run_scan(tuple(dict.fromkeys(t.strip().upper() for t in tick_txt.split() if t.strip())),
                 "Lista personalizada")
    elif go_sp or go_ndx:
        nombre = "S&P 500" if go_sp else "NASDAQ 100"
        try:
            lista = index_tickers("sp500" if go_sp else "ndx")
        except Exception:
            st.error("No pude descargar la lista de componentes. Pega los tickers en el cuadro "
                     "y usa «Escanear lista».")
        else:
            st.info(f"{nombre}: {len(lista)} acciones. Puede tardar varios minutos.")
            run_scan(lista, nombre)
    if "scan" in st.session_state:
        res = st.session_state["scan"]
        st.caption(f"{st.session_state.get('scan_label', '')}: analizadas {st.session_state['scanned']} "
                   f"de {st.session_state.get('requested', st.session_state['scanned'])}")
        if res.empty:
            st.warning("Sin oportunidades activas hoy con estos filtros.")
        else:
            st.dataframe(res, use_container_width=True, hide_index=True)
        al_df = st.session_state.get("alerts", pd.DataFrame())
        st.subheader("Alertas estructurales")
        if al_df.empty:
            st.caption("Sin alertas estructurales hoy.")
        else:
            st.dataframe(al_df, use_container_width=True, hide_index=True)

# --- 2. Visor
with tab2:
    scan = st.session_state.get("scan", pd.DataFrame())
    default = scan["Ticker"].iloc[0] if len(scan) else "AAPL"
    c1, c2 = st.columns(2)
    tk = c1.text_input("Ticker", default).upper().strip()
    side_v = c2.radio("Lado", ["LARGO", "CORTO"], horizontal=True)
    if tk:
        dd = get_one(tk)
        if len(dd) < 60:
            st.error("No hay datos suficientes para ese ticker.")
        else:
            dw = weekly(dd)
            lv = None
            found = detect_all(dd, dw, side_v, R, min_vol, allow_exc) if len(dd) >= 210 else []
            r = found[0] if found else None
            if r:
                lv = [("Entrada", r["Entrada"], "green"), ("Stop", r["Stop"], "red")]
                if r["Objetivo"] is not None and not pd.isna(r["Objetivo"]):
                    lv.append(("Objetivo", r["Objetivo"], "blue"))
                else:
                    st.caption("Sin objetivo a la izquierda (el precio está en máximos/mínimos): fíjalo tú.")
                extra = (f"{r['Puntos']:.0f} pts · {r['Potenciadores']}" if r["Patrón"] in ("PC1", "PV1")
                         else f"Prioridad: {r['Prioridad']}")
                st.success(f"Señal {r['Patrón']} activa · {extra}")
            else:
                st.caption("Sin señal Power 4 activa para este ticker y lado.")
            for al_txt in structural_alerts(dd) + trend_alerts(dd, dw):
                st.warning(f"Alerta estructural: {al_txt}")
            e = earnings_soon(tk)
            if e:
                st.error(f"Presenta resultados pronto ({e}) — Prohibido mantener posición")
            st.caption(f"Semanal: {STAGE_NAME[real_stage(dw, side_v)]} · Diario: {STAGE_NAME[real_stage(dd, side_v)]}")
            f1, f2 = make_fig(dw, f"{tk} — Semanal", lv, 120), make_fig(dd, f"{tk} — Diario", lv, 130)
            if st.toggle("2 columnas (PC)", value=False):
                a, b = st.columns(2)
                a.plotly_chart(f1, use_container_width=True)
                b.plotly_chart(f2, use_container_width=True)
            else:
                st.plotly_chart(f1, use_container_width=True)
                st.plotly_chart(f2, use_container_width=True)

# --- 3. Calculadora
with tab3:
    st.subheader("Calculadora de riesgo y lote")
    side_c = st.radio("Lado", ["LARGO", "CORTO"], horizontal=True, key="sc")
    c1, c2 = st.columns(2)
    entry = c1.number_input("Entrada", value=100.0, step=0.1)
    stop = c2.number_input("Stop", value=94.0 if side_c == "LARGO" else 106.0, step=0.1)
    target = st.number_input("Objetivo mínimo (opcional)", value=0.0, step=0.1)
    risk = abs(entry - stop)
    if risk > 0:
        shares = math.floor(R / risk)
        rp = risk / entry * 100
        m1, m2, m3 = st.columns(3)
        m1.metric("Acciones", shares)
        m2.metric("Riesgo posición", f"{rp:.2f}%")
        m3.metric("Capital", f"{shares * entry:,.0f} €")
        if rp <= 7:
            st.success("Riesgo dentro del rango (óptimo 6%-7%).")
        elif rp <= 12:
            st.warning("Riesgo 7%-12%: descartar o reducir lote.")
        else:
            st.error("Riesgo > 12%: descartar la operación.")
        if target:
            st.metric("Relación Recompensa/Riesgo", f"{abs(target - entry) / risk:.2f}")
    st.table(pd.DataFrame({"Cuenta (€)": list(ACCOUNTS), "R (€)": list(ACCOUNTS.values())}))
    with st.expander("Guía de Trailing Stop"):
        st.markdown(
            "- **Días 1-2:** no mover el stop (salvo GVS o ExA/ExB: vela a vela).\n"
            "- **Desde el 3er día:** stop 1% detrás de las 2 velas anteriores, solo si la vela actual "
            "avanza a favor en precio y rango.\n"
            "- **GVS que aleja el stop >7-12%:** usar mín/máx relevante en 1h o el 50% del cuerpo, "
            "en un precio que no termine en 0 ni en 5.\n"
            "- **Salida/ajuste agresivo:** 3ª GVS en el impulso, Volumen Novato, envolvente en contra "
            "o vela de reversión fuerte (>60-100%).")

# --- 4. Diario
with tab4:
    st.subheader("Diario de operaciones (paper trading)")
    cols_j = ["Fecha", "Ticker", "Lado", "Entrada", "Stop", "Objetivo", "Acciones",
              "Salida", "Resultado €", "Error", "Notas"]
    if "diario" not in st.session_state:
        st.session_state["diario"] = pd.DataFrame(columns=cols_j)
    up = st.file_uploader("Cargar diario (CSV)", type="csv")
    if up is not None and st.button("Cargar este CSV"):
        st.session_state["diario"] = pd.read_csv(up)
    with st.form("nuevo", clear_on_submit=True):
        a, b, c = st.columns(3)
        f_t, f_l, f_f = a.text_input("Ticker"), b.selectbox("Lado", ["LARGO", "CORTO"]), c.date_input("Fecha")
        a, b, c = st.columns(3)
        f_e, f_s, f_o = a.number_input("Entrada", 0.0), b.number_input("Stop", 0.0), c.number_input("Objetivo", 0.0)
        a, b = st.columns(2)
        f_a, f_x = a.number_input("Acciones", 0, step=1), b.number_input("Salida (0 = abierta)", 0.0)
        f_err, f_n = st.selectbox("Error del método", ERRORS), st.text_input("Notas")
        if st.form_submit_button("Añadir operación"):
            sg = 1 if f_l == "LARGO" else -1
            res = round((f_x - f_e) * f_a * sg, 2) if f_x > 0 else None
            row = dict(zip(cols_j, [str(f_f), f_t.upper(), f_l, f_e, f_s, f_o, f_a, f_x, res, f_err, f_n]))
            st.session_state["diario"] = pd.concat(
                [st.session_state["diario"], pd.DataFrame([row])], ignore_index=True)
    ed = st.data_editor(st.session_state["diario"], num_rows="dynamic", use_container_width=True)
    st.session_state["diario"] = ed
    if len(ed):
        done = pd.to_numeric(ed["Resultado €"], errors="coerce").dropna()
        if len(done):
            st.metric("Resultado acumulado", f"{done.sum():,.2f} €",
                      f"{(done > 0).mean() * 100:.0f}% aciertos")
        errs = ed["Error"].value_counts()
        st.bar_chart(errs[errs.index != "Ninguno"]) if (errs.index != "Ninguno").any() else None
    if st.button("Revisar alertas de mis operaciones abiertas"):
        abiertas = ed[pd.to_numeric(ed["Salida"], errors="coerce").fillna(0) == 0] if len(ed) else ed
        if abiertas.empty:
            st.info("No hay operaciones abiertas (Salida = 0).")
        for _, row in abiertas.iterrows():
            tk_ = str(row["Ticker"]).upper().strip()
            if not tk_ or tk_ == "NAN":
                continue
            try:
                d_ = get_one(tk_)
                al_ = structural_alerts(d_) + trend_alerts(d_, weekly(d_))
                (st.warning if al_ else st.success)(f"{tk_} ({row['Lado']}): " + ("; ".join(al_) if al_ else "sin alertas"))
            except Exception:
                st.error(f"No pude revisar {tk_}.")
    st.download_button("Descargar diario (CSV)", ed.to_csv(index=False).encode("utf-8"),
                       "diario_power4.csv", "text/csv")
    st.caption("Descarga el CSV antes de cerrar o refrescar: Streamlit no guarda datos entre sesiones.")


# --- 5. Backtest
with tab5:
    st.subheader("Backtest del método")
    st.caption("Simula día a día usando solo los datos disponibles en cada fecha y mide qué habría pasado.")
    c1, c2 = st.columns(2)
    bt_start = c1.date_input("Desde", value=pd.Timestamp(2026, 1, 2).date(), min_value=pd.Timestamp(2025, 1, 1).date())
    bt_cap = c2.number_input("Capital inicial (€)", value=10000.0, step=1000.0)
    c1, c2 = st.columns(2)
    bt_risk = c1.number_input("Riesgo por operación (€)", value=100.0, step=10.0)
    bt_maxpos = c2.number_input("Máx. operaciones abiertas", 1, 20, 5)
    c1, c2 = st.columns(2)
    bt_days = c1.number_input("Salida por tiempo (días, 0 = sin límite)", 0, 60, 10)
    bt_comm = c2.number_input("Comisión por operación (€)", value=0.0, step=0.5)
    bt_src = st.radio("Acciones a probar", ["Lista del Escáner", "S&P 500", "NASDAQ 100"], horizontal=True)
    bt_n = st.number_input("Máx. acciones (más acciones = más tiempo)", 5, 500, 40)
    bt_sides = st.multiselect("Lados", ["LARGO", "CORTO"], default=["LARGO", "CORTO"], key="bt_sides")
    st.warning("Puede tardar varios minutos: con 40 acciones y un año de datos, calcula unos 3-6 minutos. "
               "No cierres la pantalla mientras corre.")
    if st.button("Lanzar backtest", type="primary"):
        if bt_src == "Lista del Escáner":
            lista = tuple(dict.fromkeys(t.strip().upper() for t in tick_txt.split() if t.strip()))
        else:
            try:
                lista = index_tickers("sp500" if bt_src == "S&P 500" else "ndx")
            except Exception:
                lista = ()
                st.error("No pude descargar la lista del índice. Usa la lista del Escáner.")
        if len(lista) > bt_n:
            lista = tuple(random.Random(0).sample(list(lista), int(bt_n)))
        if lista and bt_sides:
            chunks = [lista[i:i + 100] for i in range(0, len(lista), 100)]
            data, dbar = {}, st.progress(0.0, text="Descargando datos...")
            for i, ch in enumerate(chunks):
                data.update(get_many(tuple(ch), "3y"))
                dbar.progress((i + 1) / len(chunks), text=f"Descargando datos... {i + 1}/{len(chunks)}")
            dbar.empty()
            sbar = st.progress(0.0, text="Simulando...")
            tdf, eq, stats = run_backtest(
                data, bt_start, bt_cap, bt_risk, int(bt_maxpos), int(bt_days), bt_comm, bt_sides,
                allow_exc, min_vol, progress=lambda f, d: sbar.progress(f, text=f"Simulando... {d.date()}"))
            sbar.empty()
            st.session_state["bt"] = (tdf, eq, stats, len(data), bt_cap)
    if "bt" in st.session_state:
        tdf, eq, stats, nt, cap_ = st.session_state["bt"]
        st.markdown(f"**Resultado** · {nt} acciones · órdenes colocadas {stats['ordenes']} · ejecutadas {stats['ejecutadas']}")
        if tdf.empty:
            st.info("Sin operaciones en este periodo con estos parámetros.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Resultado", f"{stats['total']:,.0f} €", f"{stats['rend_pct']}%")
            m2.metric("Acierto", f"{stats['aciertos']}%", f"{stats['n']} operaciones", delta_color="off")
            m3.metric("Factor de beneficio", "∞" if stats["pf"] is None else stats["pf"])
            m1, m2, m3 = st.columns(3)
            m1.metric("Esperanza (R)", stats["esperanza_R"])
            m2.metric("Ganancia / pérdida media", f"{stats['ganancia_media']:.0f} / {stats['perdida_media']:.0f} €")
            m3.metric("Caída máxima", f"{stats['dd_eur']:,.0f} €", f"{stats['dd_pct']}%", delta_color="off")
            st.line_chart(eq.rename("Capital (€)"))
            g = tdf.groupby("Patrón").agg(Operaciones=("R", "size"), Aciertos=("Resultado €", lambda x: f"{(x > 0).mean() * 100:.0f}%"),
                                          Total=("Resultado €", "sum"), R_medio=("R", "mean")).round(2)
            st.markdown("**Por patrón**")
            st.dataframe(g, use_container_width=True)
            st.markdown("**Operaciones**")
            st.dataframe(tdf, use_container_width=True, hide_index=True)
            st.download_button("Descargar operaciones (CSV)", tdf.to_csv(index=False).encode("utf-8"),
                               "backtest_power4.csv", "text/csv")
    with st.expander("Qué supone esta simulación (léelo antes de fiarte del resultado)"):
        st.markdown(
            "- Cada día se buscan señales **solo con datos hasta ese cierre**; la orden se coloca para el día siguiente.\n"
            "- Entrada: se ejecuta en el precio de disparo; si abre con hueco superior al 0,8%, no se persigue.\n"
            "- Stop inicial: mínimo (máximo en cortos) entre el día de entrada y el previo, ±1%. El lote se calcula antes con el stop previsto.\n"
            "- Trailing: 2 días sin mover; desde el 3º, 1% tras las 2 velas anteriores si la vela avanza en precio y rango. "
            "No se aplican las reglas especiales de GVS ni de salida inmediata.\n"
            "- Si en un mismo día el precio toca el stop, se sale en el stop (o en la apertura si hay hueco).\n"
            "- **No se aplica el filtro de resultados (earnings)** ni comisiones/deslizamiento, salvo la comisión que pongas.\n"
            "- **Sesgo de la lista:** las listas son los componentes de hoy, así que las acciones que salieron del índice no están. "
            "Eso suele favorecer el resultado.\n"
            "- Con pocas operaciones, el porcentaje de acierto no es fiable. Una muestra pequeña no demuestra nada.\n"
            "- Se ignoran las señales ya activadas (ruptura del mismo día) y se elige por puntuación si hay más señales que huecos o capital.")
