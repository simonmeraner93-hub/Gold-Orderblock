"""FVG-Strategie (Fair Value Gap nach dem Video-Ablauf) - Backtest.

Getrennt vom Gold-Orderblock-Bot und von break_retest.py. Importiert nichts aus diesen Dateien.
Schreibt nur docs/fvg.json.

Abruf: wie break_retest.py (Capital.com Demo; Secrets CAPITAL_API_KEY, CAPITAL_IDENTIFIER,
CAPITAL_PASSWORD). Offline-Pruefung ohne Login: --offline PFAD (Format wie docs/data.json).

REGELN (Long; Short spiegelbildlich)
  1 Richtung       Trend nach der zuletzt respektierten H1-FVG. Respektiert: der Kurs tippt die Luecke an
                   und schliesst danach auf der Herkunftsseite (bullisch: ueber der Oberkante).
                   Bullisch -> long, baerisch -> short. Noch keine respektierte Luecke: neutral, kein Trade.
                   Vergleich: --trend ema (EMA20 ueber/unter EMA50 und Schluss, wie der Bot).
  2 Zone           Bullische FVG auf H1 (Variante "H1") bzw. auf 4H, aus H1 gebildet (Variante "4H").
                   Lücke: Tief der 3. Kerze liegt ueber dem Hoch der 1. Kerze.
                   Zone = Hoch der 1. bis Tief der 3. Kerze. Gueltig ab Schluss der 3. Kerze, 72 Stunden.
                   Beruehrt: ein 5M-Tief erreicht die Oberkante. Gebrochen: 5M-Schluss unter der Unterkante.
  3 Manipulation   5M-Liquiditaetssweep innerhalb der beruehrten Zone: Kerze unterschreitet das Tief
                   der letzten 10 Kerzen und schliesst wieder darueber.
  4 Bestaetigung   Displacement: 1 bis 3 Kerzen nach dem Sweep eine bullische Kerze mit Koerper
                   >= 1,5x dem Durchschnitt der letzten 20 Koerper, die ueber dem Hoch des Sweeps
                   schliesst und selbst eine neue 5M-FVG erzeugt (Tief der Folgekerze ueber Hoch der Vorkerze).
  5 Einstieg       Limit an der Oberkante der neuen 5M-FVG. Gefuellt, sobald ein Tief dort hineinlaeuft
                   (ab der 2. Kerze nach der FVG). Storniert bei Schluss unter deren Unterkante oder nach 24 Kerzen.
  6 Stop           Tief des Sweeps. Stop-Abstand hoechstens 3x ATR(14) auf 5M.
  7 Ziel           1R, 2R, 3R und 'hoch' getrennt ausgewertet. 'hoch' = naechstes bestaetigtes Swing-Hoch
                   ueber dem Einstieg (mind. 1R entfernt, im Zeitlimit gesucht); fehlt es, kein Trade in dieser Variante.
                   Trifft eine Kerze Stop und Ziel gleichzeitig: Verlust.
                   Nach 288 Kerzen (1 Tag) Ausstieg zum Schlusskurs. Ein Trade gleichzeitig je Markt und Variante.

ZUORDNUNG WIE IM VIDEO
  - 1H-Zone: Manipulation und Einstieg auf 5M. 4H-Zone: Manipulation und Einstieg auf 15M (aus 5M gebildet).
  - Ziel (Hauptergebnis "teil"): bei 1R die Haelfte raus, danach Stop auf dem Einstieg, Rest bis 3R.
    Zum Vergleich: volle Position auf 1R, 2R oder 3R.

ABWEICHUNGEN VOM VIDEO (wegen der Daten)
  - Haupteinstieg wird auf 5M bzw. 15M simuliert. Zusaetzlich Variante "1M" (Ruecksetzer im Minutenchart),
    wenn 1M-Kerzen abgerufen werden. Regeln siehe VARIANTE 1M weiter unten.
  - Der erste Take Profit liegt im Video auf einem Level, hier auf 1R. Die Aufteilung 50/50 ist eine Annahme.
  - Sitzungen (9-12 Uhr London, 15:30-18 Uhr New York, Rom-Zeit) nur zur Auswertung, kein Filter.
"""
import os
import json
import time
import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

BASE = "https://demo-api-capital.backend-capital.com/api/v1"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "fvg.json")

# Name, Schluessel im Chart, Kandidaten fuer den Epic (bei Indizes mehrere Schreibweisen)
MARKTE = [
    ("gold", "Gold", ["GOLD"]),
    ("us100", "Nasdaq 100", ["US100"]),
]
RES = {"M1": "MINUTE", "M5": "MINUTE_5", "H1": "HOUR"}
TAGE = {"M1": (60, 30, 14), "M5": (180, 120, 60), "H1": (540, 365, 180)}  # Tage zurueck, kuerzer falls die API weniger liefert

N_SWEEP = 10          # Sweep: Tief der letzten 10 Kerzen
AVG_N = 20            # Durchschnittskoerper der letzten 20 Kerzen
DISP_BODY = 1.5       # Displacement: Koerper >= 1,5x Durchschnitt
DISP_WIN = 3          # Displacement innerhalb von 3 Kerzen nach dem Sweep
ENTRY_WAIT = 24       # Einstieg innerhalb von 24 M5-Kerzen (2 Stunden)
TIME_STOP = 288       # Ausstieg nach 288 M5-Kerzen (1 Tag)
ZONE_AGE = 72 * 3600  # Zone gueltig 72 Stunden
ATR_N = 14
MAX_RISK_ATR = 3.0    # Stop-Abstand hoechstens 3x ATR auf M5
RRS = (1, 2, 3)       # Ziele in R
TREND = "gaps"       # "gaps": letzte respektierte H1-FVG (Video). "ema": EMA20/EMA50 (Vergleich)
ROME = ZoneInfo("Europe/Rome")

REGELN = [
    "1 Richtung: Trend nach der zuletzt respektierten H1-FVG. Respektiert: Kurs tippt die Luecke an und schliesst",
    "   danach auf der Herkunftsseite (bullisch: ueber der Oberkante). Bullisch: long. Baerisch: short. Noch keine: kein Trade.",
    "2 Zone: bullische FVG auf H1 bzw. 4H. Zone = Hoch der 1. bis Tief der 3. Kerze. 72 Stunden gueltig.",
    "   Beruehrt: 5M-Tief erreicht die Oberkante. Gebrochen: 5M-Schluss unter der Unterkante.",
    "3 Manipulation: Sweep in der Zone (5M bei H1-Zonen, 15M bei 4H-Zonen). Kerze unterschreitet das Tief der",
    "   letzten 10 Kerzen und schliesst darueber.",
    "4 Bestaetigung: Displacement innerhalb 3 Kerzen. Koerper >= 1,5x Durchschnitt, schliesst ueber dem Sweep-Hoch,",
    "   und erzeugt selbst eine neue 5M-FVG.",
    "5 Einstieg: Limit an der Oberkante der neuen 5M-FVG, bis 24 Kerzen. Storno bei Schluss unter der Unterkante.",
    "6 Stop: Tief des Sweeps. Hoechstens 3x ATR(14) auf 5M.",
    "7 Ziele (je getrennt ausgewertet): 1R, 2R, 3R. 'teil' (Hauptergebnis): bei 1R die Haelfte raus, danach Stop auf",
    "   Einstieg (Break-even), Rest bis 3R. 'hoch': naechstes bestaetigtes Swing-Hoch ueber dem Einstieg, mindestens",
    "   1R entfernt. Fehlt es im Zeitlimit, kein Trade in dieser Variante. Stop und Ziel in derselben Kerze: Verlust.",
    "   Ausstieg nach 1 Tag. Ein Trade gleichzeitig je Markt und Variante.",
    "Abweichung: Haupteinstieg auf 5M bzw. 15M statt 1M. Sitzungen nur zur Auswertung, kein Filter.",
    "Variante 1M (zusaetzlich, wenn 1M-Daten vorliegen): 5M-FVG in Trendrichtung innerhalb einer gehaltenen 1H/4H-Zone.",
    "   Schwingtief T in der FVG. Der Kurs unterschreitet T innerhalb 30 Minutenkerzen. Danach schliesst eine",
    "   bullische Kerze ueber dem Schwinghoch vor T, Koerper >= 1,5x Durchschnitt, innerhalb 60 Minutenkerzen ab T.",
    "   Einstieg: Schluss der Bruchkerze. Stop: tiefster Punkt von T bis dahin. Ziele wie oben, Ausstieg nach 1 Tag.",
]


# ---------- Daten ----------

def login():
    r = requests.post(
        f"{BASE}/session",
        headers={"X-CAP-API-KEY": os.environ["CAPITAL_API_KEY"]},
        json={"identifier": os.environ["CAPITAL_IDENTIFIER"], "password": os.environ["CAPITAL_PASSWORD"]},
        timeout=20,
    )
    r.raise_for_status()
    return {"CST": r.headers["CST"], "X-SECURITY-TOKEN": r.headers["X-SECURITY-TOKEN"]}


def resolve(h, cands):
    for ep in cands:
        r = requests.get(f"{BASE}/markets/{ep}", headers=h, timeout=20)
        if r.status_code == 200:
            return ep
    return None


def fetch(h, epic, tf, days, per_call=1000):
    """Mittelkurse (Bid/Ask) in Abschnitten, damit jede Anfrage unter dem API-Limit bleibt."""
    tfm = {"M1": 1, "M5": 5, "H1": 60}[tf]
    chunk = 900 * tfm / 1440.0
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    cur = (end - timedelta(days=days)).replace(hour=0, minute=0)
    rows = {}
    while cur < end:
        nxt = min(cur + timedelta(days=chunk), end)
        params = {"resolution": RES[tf], "from": cur.strftime("%Y-%m-%dT%H:%M:%S"),
                  "to": nxt.strftime("%Y-%m-%dT%H:%M:%S"), "max": per_call}
        for attempt in range(4):
            r = requests.get(f"{BASE}/prices/{epic}", headers=h, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(3 * (attempt + 1))
                continue
            break
        r.raise_for_status()
        for p in r.json().get("prices", []):
            t = int(pd.Timestamp(p["snapshotTimeUTC"], tz="UTC").timestamp())
            mid = lambda k: (p[k]["bid"] + p[k]["ask"]) / 2
            rows[t] = (mid("openPrice"), mid("highPrice"), mid("lowPrice"), mid("closePrice"))
        cur = nxt
        time.sleep(0.4)
    if len(rows) < 300:
        raise RuntimeError(f"zu wenige Kerzen {tf}: {len(rows)}")
    ts = sorted(rows)
    arr = np.array([rows[t] for t in ts], dtype=float)
    # letzte, evtl. noch laufende Kerze weglassen
    return {"t": np.array(ts[:-1], dtype=np.int64), "o": arr[:-1, 0], "h": arr[:-1, 1],
            "l": arr[:-1, 2], "c": arr[:-1, 3]}


def load_offline(path):
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for m in d["markets"]:
        frames = {}
        for tf in [x for x in ("M5", "H1", "M1") if x in m["frames"]]:
            c = m["frames"][tf]["candles"]
            frames[tf] = {
                "t": np.array([x["t"] for x in c], dtype=np.int64),
                "o": np.array([x["o"] for x in c], dtype=float),
                "h": np.array([x["h"] for x in c], dtype=float),
                "l": np.array([x["l"] for x in c], dtype=float),
                "c": np.array([x["c"] for x in c], dtype=float),
            }
        out[m["key"]] = frames
    return out


# ---------- Hilfsfunktionen ----------

def flip(A, sign):
    """Short = Long mit gespiegelten Preisen. So gilt die Long-Logik fuer beide Richtungen."""
    if sign == 1:
        return A
    return {"t": A["t"], "o": -A["o"], "h": -A["l"], "l": -A["h"], "c": -A["c"]}


def agg(A, sec, min_n):
    """Kerzen zu groesseren Zeitrahmen zusammensetzen (UTC-Raster). Bloecke mit weniger als min_n Kerzen fallen weg.
    agg(H1, 14400, 3) = 4H aus H1; agg(M5, 900, 3) = M15 aus M5."""
    b = (A["t"] // sec) * sec
    df = pd.DataFrame({"b": b, "o": A["o"], "h": A["h"], "l": A["l"], "c": A["c"]})
    g = df.groupby("b", sort=True)
    out = pd.DataFrame({"t": g.size().index.values, "o": g["o"].first().values,
                        "h": g["h"].max().values, "l": g["l"].min().values,
                        "c": g["c"].last().values, "n": g.size().values})
    out = out[out["n"] >= min_n]
    return {"t": out["t"].values.astype(np.int64), "o": out["o"].values.astype(float),
            "h": out["h"].values.astype(float), "l": out["l"].values.astype(float),
            "c": out["c"].values.astype(float)}


def trend_gaps(H):
    """Trend je H1-Kerze aus den respektierten H1-FVGs: die zuletzt respektierte Luecke bestimmt die Richtung.
    Respektiert: der Kurs tippt die Luecke an (Tief erreicht die Oberkante) und schliesst danach auf der
    Herkunftsseite, bevor er die Gegenseite schliesst. Gilt ab dem Schluss dieser Kerze. Anfang: 0 (neutral)."""
    n = len(H["c"])
    ev = np.full(n, np.nan)
    if n < 3:
        return np.zeros(n, dtype=int)
    for sign in (1, -1):
        F = flip(H, sign)
        h, l, c = F["h"], F["l"], F["c"]
        m = np.arange(1, n - 1)
        for i in m[l[m + 1] > h[m - 1]]:
            lo, hi = float(h[i - 1]), float(l[i + 1])
            j0 = int(i) + 2
            tou = np.nonzero(l[j0:] <= hi)[0]
            if len(tou) == 0:
                continue
            jt = j0 + int(tou[0])
            resp = np.nonzero(c[jt:] > hi)[0]
            if len(resp) == 0:
                continue
            jr = jt + int(resp[0])
            if np.any(c[jt:jr] < lo):
                continue                  # vorher unter die Unterkante geschlossen: nicht respektiert
            ev[jr] = sign
    return pd.Series(ev).ffill().fillna(0).astype(int).values


def trend_ema(H):
    """Trend je H1-Kerze: +1 long, -1 short, 0 neutral. Gleiche Regel wie der Bot (EMA20/EMA50 und Schluss)."""
    c = pd.Series(H["c"])
    e20 = c.ewm(span=20, adjust=False).mean().values
    e50 = c.ewm(span=50, adjust=False).mean().values
    cv = H["c"]
    t = np.zeros(len(cv), dtype=int)
    t[(e20 > e50) & (cv > e50)] = 1
    t[(e20 < e50) & (cv < e50)] = -1
    return t


def trend_arr(H):
    """Trend je H1-Kerze (+1 long, -1 short, 0 neutral). Auswahl ueber TREND: 'gaps' (Standard) oder 'ema'."""
    return trend_gaps(H) if TREND == "gaps" else trend_ema(H)


def find_gaps(A, tf_sec):
    """Bullische FVGs in den Daten (Long-Sicht). Liste (Unterkante, Oberkante, bekannt ab Zeit)."""
    h, l, t = A["h"], A["l"], A["t"]
    if len(h) < 3:
        return []
    m = np.arange(1, len(h) - 1)
    idx = m[l[m + 1] > h[m - 1]]
    return [(float(h[i - 1]), float(l[i + 1]), int(t[i + 1] + tf_sec)) for i in idx]


def prep_m5(M):
    """Vorberechnung auf 5M: Sweep-Maske, grosser Koerper, FVG-Maske, ATR."""
    n = len(M["c"])
    o, h, l, c = M["o"], M["h"], M["l"], M["c"]
    pm = np.full(n, np.inf)
    if n > N_SWEEP:
        wmin = np.lib.stride_tricks.sliding_window_view(l, N_SWEEP).min(axis=1)
        pm[N_SWEEP:] = wmin[:n - N_SWEEP]
    sweep = (l < pm) & (c > pm)
    body = np.abs(c - o)
    avg = np.full(n, np.nan)
    cs = np.concatenate([[0.0], np.cumsum(body)])
    if n > AVG_N:
        avg[AVG_N:] = (cs[AVG_N:n] - cs[0:n - AVG_N]) / AVG_N
    prev_c = np.concatenate([[c[0]], c[:-1]]) if n else c
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr).rolling(ATR_N).mean().values
    big = (c > o) & (body >= DISP_BODY * avg)
    gap3 = np.zeros(n, dtype=bool)
    if n > 2:
        gap3[1:n - 1] = l[2:] > h[:-2]
    sw_hi = np.zeros(n, dtype=bool)
    if n > 2:
        sw_hi[1:n - 1] = (h[1:n - 1] > h[:n - 2]) & (h[1:n - 1] > h[2:])
    return {"t": M["t"], "o": o, "h": h, "l": l, "c": c, "pm": pm, "sweep": sweep,
            "big": big, "gap3": gap3, "atr": atr, "sw_hi": np.nonzero(sw_hi)[0]}


def zone_range(M, lo, hi, known):
    """Index-Bereich der Zone auf M5: ab Bekanntwerden bis Ablauf."""
    t = M["t"]
    j0 = int(np.searchsorted(t, known, side="left"))
    jx = min(int(np.searchsorted(t, known + ZONE_AGE, side="left")), len(t))
    return j0, jx


def gap_status(M, lo, hi, known, t_end):
    """offen / verfallen / gehalten / gebrochen. Gebrochen = 5M-Schluss unter der Unterkante nach dem Test."""
    j0, jx = zone_range(M, lo, hi, known)
    if j0 >= jx:
        return "offen" if known + ZONE_AGE > t_end else "verfallen"
    l, c = M["l"][j0:jx], M["c"][j0:jx]
    tou = np.nonzero(l <= hi)[0]
    brk = np.nonzero(c < lo)[0]
    if len(tou) == 0:
        return "verfallen" if known + ZONE_AGE <= t_end else "offen"
    if len(brk) and brk[0] > tou[0]:
        return "gebrochen"
    if len(brk) and brk[0] <= tou[0]:
        return "gebrochen"
    return "gehalten"


def find_setups(M, lo, hi, known):
    """Alle Setups einer Zone (Richtung in Long-Sicht): Sweep, Displacement mit neuer FVG, Einstieg."""
    t, h, l, c = M["t"], M["h"], M["l"], M["c"]
    n = len(c)
    j0, jx = zone_range(M, lo, hi, known)
    if j0 >= jx:
        return []
    tou = np.nonzero(l[j0:jx] <= hi)[0]
    brk = np.nonzero(c[j0:jx] < lo)[0]
    if len(tou) == 0:
        return []
    tb = int(tou[0])
    bk = int(brk[0]) if len(brk) else None
    if bk is not None and bk <= tb:
        return []                       # Zone schon gebrochen, bevor sie beruehrt wurde
    start = j0 + tb
    end = j0 + bk if bk is not None else jx
    cand = np.nonzero(M["sweep"][start:end] & (l[start:end] <= hi))[0] + start
    out = []
    last = -1
    for s in cand:
        if s <= last:
            continue
        d_found = None
        for d in range(s + 1, min(s + DISP_WIN, n - 2) + 1):
            if M["big"][d] and M["gap3"][d] and c[d] > h[s]:
                d_found = d
                break
        if d_found is None:
            continue
        d = d_found
        last = d
        glo, ghi = float(h[d - 1]), float(l[d + 1])
        k_fill = None
        for k in range(d + 2, min(d + 2 + ENTRY_WAIT, n)):
            if l[k] <= ghi:              # zuerst Fuellung pruefen (Limit an der Oberkante)
                k_fill = k
                break
            if c[k] < glo:               # FVG geschlossen unter der Unterkante: storniert
                break
        if k_fill is None:
            continue
        entry = min(float(M["o"][k_fill]), ghi)
        sl = float(l[s])
        R = entry - sl
        a = M["atr"][k_fill]
        if not (R > 0 and a == a and R <= MAX_RISK_ATR * a):
            continue
        out.append({"s": int(s), "d": int(d), "k": int(k_fill), "entry": entry, "sl": sl, "R": R})
    return out


def sim(M, k_fill, entry, sl, R, kk, ts=TIME_STOP):
    """Ergebnis in R und Ausstiegskerze. None = noch offen am Datenende."""
    tp = entry + kk * R
    n = len(M["c"])
    end = k_fill + ts
    for m in range(k_fill, min(end, n)):
        if M["l"][m] <= sl:
            return -1.0, m
        if M["h"][m] >= tp:
            return float(kk), m
    if end <= n:
        m = end - 1
        return float((M["c"][m] - entry) / R), m
    return None, n - 1


TEIL_ANTEIL = 0.5   # Video-Variante: Haelfte der Position wird bei 1R genommen
TEIL_REST_R = 3     # der Rest laeuft bis 3R; nach dem ersten Teilgewinn liegt der Stop auf dem Einstieg


def sim_teil(M, k_fill, entry, sl, R, ts=TIME_STOP):
    """Video-Variante: bei 1R die Haelfte, danach Stop auf dem Einstieg (Break-even), Rest bis 3R.
    Ergebnis in R fuer die ganze Position. Stop und Ziel in derselben Kerze: Stop zuerst.
    Ein Teilgewinn wird erst ab der naechsten Kerze auf Break-even gesetzt (konservativ)."""
    tp1 = entry + R
    tp2 = entry + TEIL_REST_R * R
    n = len(M["c"])
    end = k_fill + ts
    teil = False
    for m in range(k_fill, min(end, n)):
        if not teil:
            if M["l"][m] <= sl:
                return -1.0, m
            if M["h"][m] >= tp1:
                teil = True
            continue
        if M["l"][m] <= entry:
            return TEIL_ANTEIL * 1.0, m
        if M["h"][m] >= tp2:
            return TEIL_ANTEIL * 1.0 + (1 - TEIL_ANTEIL) * TEIL_REST_R, m
    if end <= n:
        m = end - 1
        rest = (M["c"][m] - entry) / R
        if teil:
            return TEIL_ANTEIL * 1.0 + (1 - TEIL_ANTEIL) * rest, m
        return float(rest), m
    return None, n - 1


def sim_ziel(M, k_fill, entry, sl, tp, ts=TIME_STOP):
    """Ergebnis in R bei festem Kursziel tp (Long-Sicht). Stop und Ziel in derselben Kerze: Stop zuerst."""
    R = entry - sl
    n = len(M["c"])
    end = k_fill + ts
    for m in range(k_fill, min(end, n)):
        if M["l"][m] <= sl:
            return -1.0, m
        if M["h"][m] >= tp:
            return float((tp - entry) / R), m
    if end <= n:
        m = end - 1
        return float((M["c"][m] - entry) / R), m
    return None, n - 1


def ziel_hoch(h, sw, k, entry, sl, lb):
    """Naechstes bestaetigtes Swing-Hoch ueber dem Einstieg, mindestens 1R entfernt (Long-Sicht).
    Bestaetigt: die Kerze rechts davon ist vor dem Einstieg geschlossen (q <= k-2). Suche hoechstens lb Kerzen zurueck.
    None, wenn keins passt."""
    R = entry - sl
    a = int(np.searchsorted(sw, max(0, k - lb), side="left"))
    b = int(np.searchsorted(sw, k - 2, side="right"))
    if b <= a:
        return None
    vals = h[sw[a:b]]
    ok = vals >= entry + R
    if not np.any(ok):
        return None
    return float(vals[ok].min())


def ergebnisse(M, sw, k_fill, entry, sl, R, ts):
    """Alle Ziele eines Setups: 1R, 2R, 3R, Teil, naechstes Hoch. Zeitlimit ts Kerzen ab dem Einstieg."""
    res, ex = {}, {}
    for kk in RRS:
        r, m = sim(M, k_fill, entry, sl, R, kk, ts)
        res[kk] = r
        ex[kk] = int(M["t"][m])
    r, m = sim_teil(M, k_fill, entry, sl, R, ts)
    res["teil"] = r
    ex["teil"] = int(M["t"][m])
    tp = ziel_hoch(M["h"], sw, k_fill, entry, sl, ts)
    if tp is None:
        res["hoch"] = "kein_ziel"
        ex["hoch"] = None
    else:
        r, m = sim_ziel(M, k_fill, entry, sl, tp, ts)
        res["hoch"] = r
        ex["hoch"] = int(M["t"][m])
    return res, ex


# ---------- Variante 1M: Ruecksetzer im Minutenchart (Video) ----------
# Regeln (Long-Sicht, Short ueber flip):
#   a) 5M-FVG in Trendrichtung, die in einer gehaltenen 1H- oder 4H-Zone liegt (zum Zeitpunkt ihres Bekanntwerdens).
#   b) Schwingtief T im 1M-Chart liegt innerhalb dieser FVG.
#   c) Der Kurs unterschreitet T innerhalb von 30 Minutenkerzen.
#   d) Danach schliesst eine bullische Kerze ueber dem Schwinghoch S vor T, Koerper >= 1,5x Durchschnitt,
#      innerhalb von 60 Minutenkerzen ab T und bevor die FVG unter ihrer Unterkante schliesst.
#   e) Einstieg: Schlusskurs dieser Bruchkerze. Stop: tiefster Punkt von T bis zur Bruchkerze.
#      Risiko hoechstens 3x ATR(14) auf 1M. Ziele und Ausstieg wie bei der Hauptvariante, Ausstieg nach 1 Tag.
# Schwingpunkte: Kerze mit tieferem Tief bzw. hoeherem Hoch als je eine Kerze links und rechts.

TIME_STOP_1M = 1440   # Ausstieg nach 1 Tag (1440 Minutenkerzen)
OVER_WAIT_1M = 30     # Unterschreiten von T innerhalb von 30 Minutenkerzen
BREAK_WAIT_1M = 60    # Bruch innerhalb von 60 Minutenkerzen ab T


def prep_1m(M):
    """Vorberechnung auf 1M: ATR, Durchschnittskoerper, Schwingtiefs und Schwinghochs."""
    o, h, l, c = M["o"], M["h"], M["l"], M["c"]
    n = len(c)
    body = np.abs(c - o)
    avg = np.full(n, np.nan)
    cs = np.concatenate([[0.0], np.cumsum(body)])
    if n > AVG_N:
        avg[AVG_N:] = (cs[AVG_N:n] - cs[0:n - AVG_N]) / AVG_N
    prev_c = np.concatenate([[c[0]], c[:-1]]) if n else c
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr).rolling(ATR_N).mean().values
    sw_lo = np.zeros(n, dtype=bool)
    sw_hi = np.zeros(n, dtype=bool)
    if n > 2:
        sw_lo[1:n - 1] = (l[1:n - 1] < l[:n - 2]) & (l[1:n - 1] < l[2:])
        sw_hi[1:n - 1] = (h[1:n - 1] > h[:n - 2]) & (h[1:n - 1] > h[2:])
    return {"t": M["t"], "o": o, "h": h, "l": l, "c": c, "avg": avg, "atr": atr,
            "sw_lo": np.nonzero(sw_lo)[0], "sw_hi": np.nonzero(sw_hi)[0]}


def held_zones(Z, tfs, M5):
    """1H/4H-Zonen (Long-Sicht), die vor ihrem Bruch beruehrt wurden.
    Liste (Unterkante, Oberkante, bekannt ab, Beruehrung ab, Bruch ab). Bruch = np.inf, wenn keiner."""
    out = []
    t5, l5, c5 = M5["t"], M5["l"], M5["c"]
    for lo, hi, known in find_gaps(Z, tfs):
        j0 = int(np.searchsorted(t5, known, side="left"))
        tou = np.nonzero(l5[j0:] <= hi)[0]
        if len(tou) == 0:
            continue
        jt = j0 + int(tou[0])
        if np.any(c5[j0:jt + 1] < lo):
            continue                              # vor der Beruehrung gebrochen: nicht gueltig
        brk = np.nonzero(c5[jt:] < lo)[0]
        t_brk = float(t5[jt + int(brk[0])]) if len(brk) else float("inf")
        out.append((lo, hi, known, float(t5[jt]), t_brk))
    return out


def find_setup_1m(M, P, lo, hi, known):
    """Erstes gueltiges Ruecksetzer-Setup innerhalb der 5M-FVG (lo bis hi, ab known), Long-Sicht.
    Gibt None zurueck, wenn keins gefunden wird."""
    t, h, l, c, o = M["t"], M["h"], M["l"], M["c"], M["o"]
    n = len(c)
    i0 = int(np.searchsorted(t, known, side="left"))
    i1 = min(int(np.searchsorted(t, known + ZONE_AGE, side="left")), n)
    if i0 >= i1:
        return None
    unter = np.nonzero(c[i0:i1] < lo)[0]
    cb = i0 + int(unter[0]) if len(unter) else n      # erster 1M-Schluss unter der FVG: danach kein Setup
    for p in P["sw_lo"][(P["sw_lo"] > i0) & (P["sw_lo"] < i1 - 1)]:
        p = int(p)
        if p >= cb or not (lo <= l[p] <= hi):
            continue
        pos = int(np.searchsorted(P["sw_hi"], p - 2, side="right")) - 1
        if pos < 0 or P["sw_hi"][pos] < i0:
            continue
        q = int(P["sw_hi"][pos])
        S = float(h[q])
        ov = np.nonzero(l[p + 1:min(p + 1 + OVER_WAIT_1M, n)] < l[p])[0]
        if len(ov) == 0:
            continue
        k = p + 1 + int(ov[0])
        br_end = min(p + BREAK_WAIT_1M + 1, n, cb)
        seg = np.arange(k + 1, br_end)
        if len(seg) == 0:
            continue
        body = np.abs(c[seg] - o[seg])
        ok = (c[seg] > S) & (c[seg] > o[seg]) & (body >= DISP_BODY * P["avg"][seg])
        if not np.any(ok):
            continue
        k2 = int(seg[int(np.argmax(ok))])
        sl = float(l[p:k2 + 1].min())
        entry = float(c[k2])
        R = entry - sl
        a = P["atr"][k2]
        if not (R > 0 and a == a and R <= MAX_RISK_ATR * a):
            continue
        return {"p": p, "q": q, "k": k2, "k_fill": k2 + 1, "entry": entry, "sl": sl, "R": R,
                "t_entry": int(t[k2])}
    return None


def summarize(trades, t_split):
    """Gleiche Auswertung wie bei der Hauptvariante: je Markt und Ziel nur ein Trade gleichzeitig."""
    varianten, gewaehlt = {}, {}
    for kk in list(RRS) + ["teil", "hoch"]:
        busy = -1
        taken = []
        for tr in trades:
            if tr["res"][kk] == "kein_ziel" or tr["t_fill"] < busy:
                continue
            taken.append(tr)
            busy = tr["t_exit"][kk] if tr["res"][kk] is not None else float("inf")
        gewaehlt[kk] = {id(tr) for tr in taken}
        rs = [tr["res"][kk] for tr in taken]
        spaet = [tr["res"][kk] for tr in taken if tr["t_fill"] >= t_split]
        sess = {name: stats([tr["res"][kk] for tr in taken if tr["sitzung"] == name], kk)
                for name in ("09-12 Uhr", "15:30-18 Uhr", "uebrige")}
        varianten[str(kk)] = {"gesamt": stats(rs, kk), "letztes_drittel": stats(spaet, kk), "sitzung": sess}
    return varianten, gewaehlt


def analyse_1m(M5, H1, M1):
    """Variante 1M: Ruecksetzer im Minutenchart innerhalb einer 5M-FVG, die in einer gehaltenen 1H/4H-Zone liegt."""
    trH = trend_arr(H1)
    kn1 = H1["t"] + 3600
    t0 = int(M5["t"][0])
    t_split = t0 + (int(M5["t"][-1]) - t0) * 2 / 3
    H4 = agg(H1, 14400, 3)
    trades = []
    container_n = 0
    for sign in (1, -1):
        M5f, M1f = flip(M5, sign), flip(M1, sign)
        P = prep_1m(M1f)
        held = held_zones(flip(H1, sign), 3600, M5f) + held_zones(flip(H4, sign), 14400, M5f)
        for lo, hi, known in find_gaps(M5f, 300):
            if known < t0:
                continue
            ok = any(zl <= hi and zh >= lo and tt <= known < tb and known <= zk + ZONE_AGE
                     for zl, zh, zk, tt, tb in held)
            if not ok:
                continue
            container_n += 1
            su = find_setup_1m(M1f, P, lo, hi, known)
            if su is None:
                continue
            ih = int(np.searchsorted(kn1, su["t_entry"], side="right") - 1)
            if ih < 0 or trH[ih] != sign:
                continue
            res, ex = ergebnisse(M1f, P["sw_hi"], su["k_fill"], su["entry"], su["sl"], su["R"], TIME_STOP_1M)
            zlo, zhi = (lo, hi) if sign == 1 else (-hi, -lo)
            trades.append({
                "richtung": "long" if sign == 1 else "short", "t_fill": su["t_entry"],
                "t_exit": ex, "res": res, "einstieg": round(sign * su["entry"], 2),
                "stop": round(sign * su["sl"], 2), "zone": [round(zlo, 2), round(zhi, 2)],
                "sitzung": sitzung(su["t_entry"]),
            })
    trades.sort(key=lambda x: x["t_fill"])
    varianten, gewaehlt = summarize(trades, t_split)
    setups = []
    for tr in trades[-40:]:
        rec = {x: tr[x] for x in ("richtung", "einstieg", "stop", "zone", "sitzung")}
        rec["zeit"] = fmt(tr["t_fill"])
        rec["ergebnis"] = {str(kk): tr["res"][kk] for kk in list(RRS) + ["teil", "hoch"]}
        rec["genommen_teil"] = id(tr) in gewaehlt["teil"]
        setups.append(rec)
    return {"container_gesamt": container_n, "setups_gesamt": len(trades),
            "varianten": varianten, "setups": setups}


def sitzung(ts):
    dt = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(ROME)
    m = dt.hour * 60 + dt.minute
    if 9 * 60 <= m < 12 * 60:
        return "09-12 Uhr"
    if 15 * 60 + 30 <= m < 18 * 60:
        return "15:30-18 Uhr"
    return "uebrige"


def fmt(ts):
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone(ROME).strftime("%d.%m %H:%M")


def stats(rs, kk):
    closed = [r for r in rs if r is not None]
    w = sum(1 for r in closed if r > 0)
    v = sum(1 for r in closed if r < 0)
    return {"trades": len(rs), "offen": len(rs) - len(closed), "gewonnen": w, "verloren": v,
            "quote": round(100.0 * w / (w + v), 1) if w + v else None,
            "noetige_quote": round(100.0 / (1 + kk), 1) if isinstance(kk, int) else None,
            "summe_R": round(float(sum(closed)), 2),
            "schnitt_R": round(float(np.mean(closed)), 2) if closed else None}


# ---------- Auswertung ----------

def analyse(M5, H1):
    trH = trend_arr(H1)
    kn1 = H1["t"] + 3600
    t_end = int(M5["t"][-1]) if len(M5["t"]) else 0
    t0 = int(M5["t"][0]) if len(M5["t"]) else 0
    t_split = t0 + (t_end - t0) * 2 / 3
    # Wie im Video: 1H-Zone -> 5M-Manipulation, 4H-Zone -> 15M-Manipulation
    M15 = agg(M5, 900, 3)
    zonen = {"H1": (H1, 3600, M5), "4H": (agg(H1, 14400, 3), 14400, M15)}
    out = {}
    for zname, (Z, tfs, Mbase) in zonen.items():
        gap_cnt = defaultdict(int)
        trades = []
        for sign in (1, -1):
            Mf = prep_m5(flip(Mbase, sign))
            for lo, hi, known in find_gaps(flip(Z, sign), tfs):
                if known >= t0:          # Zonen vor dem Datenbeginn: Status unbekannt, nicht zaehlen
                    gap_cnt[gap_status(Mf, lo, hi, known, t_end)] += 1
                for su in find_setups(Mf, lo, hi, known):
                    ts = int(Mf["t"][su["s"]])
                    ih = int(np.searchsorted(kn1, ts, side="right") - 1)
                    if ih < 0 or trH[ih] != sign:
                        continue
                    k = su["k"]
                    res, ex = ergebnisse(Mf, Mf["sw_hi"], k, su["entry"], su["sl"], su["R"], TIME_STOP)
                    zlo, zhi = (lo, hi) if sign == 1 else (-hi, -lo)
                    trades.append({
                        "richtung": "long" if sign == 1 else "short",
                        "t_fill": int(Mf["t"][k]), "t_exit": ex, "res": res,
                        "einstieg": round(sign * su["entry"], 2), "stop": round(sign * su["sl"], 2),
                        "zone": [round(zlo, 2), round(zhi, 2)], "sitzung": sitzung(int(Mf["t"][k])),
                    })
        trades.sort(key=lambda x: x["t_fill"])
        varianten, gewaehlt = summarize(trades, t_split)
        setups = []
        for tr in trades[-40:]:
            rec = {x: tr[x] for x in ("richtung", "einstieg", "stop", "zone", "sitzung")}
            rec["zeit"] = fmt(tr["t_fill"])
            rec["ergebnis"] = {str(kk): tr["res"][kk] for kk in list(RRS) + ["teil", "hoch"]}
            rec["genommen_teil"] = id(tr) in gewaehlt["teil"]
            setups.append(rec)
        out[zname] = {"gaps": {"gesamt": sum(gap_cnt.values()), **{k: gap_cnt.get(k, 0) for k in
                                ("offen", "verfallen", "gehalten", "gebrochen")}},
                      "varianten": varianten, "setups": setups}
    return out


def write(res, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", default=None, help="docs/data.json-Format, nur zum Pruefen ohne Login")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--trend", choices=["gaps", "ema"], default="gaps",
                    help="gaps: letzte respektierte H1-FVG (Video, Standard); ema: EMA20/EMA50 (Vergleich)")
    a = ap.parse_args()
    global TREND
    TREND = a.trend

    if a.offline:
        modus = "offline"
        daten = load_offline(a.offline)
        quellen = {key: (name, frames) for key, name, _ in MARKTE for frames in [daten.get(key)] if frames}
    else:
        modus = "live"
        h = login()
        quellen = {}
        for key, name, cands in MARKTE:
            ep = resolve(h, cands)
            if not ep:
                print(f"{name}: kein Epic gefunden", flush=True)
                continue
            frames = {}
            for tf in ("M5", "H1", "M1"):
                for days in TAGE[tf]:
                    try:
                        frames[tf] = fetch(h, ep, tf, days)
                        break
                    except Exception as e:  # kuerzere Historie versuchen
                        print(f"{name} {tf} {days} Tage: {e}", flush=True)
            if "M5" in frames and "H1" in frames:     # 1M ist optional
                quellen[key] = (name, frames)

    maerkte = []
    for key, name, _ in MARKTE:
        if key not in quellen:
            continue
        _, frames = quellen[key]
        M5, H1 = frames["M5"], frames["H1"]
        ergebnis = analyse(M5, H1)
        einstieg_1m = analyse_1m(M5, H1, frames["M1"]) if "M1" in frames else None
        maerkte.append({
            "key": key, "name": name,
            "zeitraum": {"M5": [fmt(M5["t"][0]), fmt(M5["t"][-1])], "H1": [fmt(H1["t"][0]), fmt(H1["t"][-1])]},
            "zonen": ergebnis,
            "einstieg_1m": einstieg_1m,
        })
        print(f"{name}: ok", flush=True)

    res = {
        "stand": datetime.now(timezone.utc).astimezone(ROME).strftime("%d.%m.%Y %H:%M"),
        "modus": modus,
        "regeln": REGELN,
        "parameter": {"trend": TREND, "sweep_kerzen": N_SWEEP, "koerper_faktor": DISP_BODY, "displacement_fenster": DISP_WIN,
                      "einstieg_kerzen": ENTRY_WAIT, "ausstieg_kerzen": TIME_STOP, "zone_stunden": 72,
                      "max_risiko_atr": MAX_RISK_ATR, "ziele_R": list(RRS),
                      "hauptziel": "teil", "teil": {"anteil_bei_1R": TEIL_ANTEIL, "rest_ziel_R": TEIL_REST_R},
                      "ziel_hoch": {"mindestens_R": 1, "suche_kerzen": TIME_STOP},
                      "manipulation": {"H1": "5M", "4H": "15M"},
                      "einstieg_1m": {"schwung": "1 Kerze links und rechts", "ueberschreiten_kerzen": OVER_WAIT_1M,
                                      "bruch_kerzen": BREAK_WAIT_1M, "ausstieg_kerzen": TIME_STOP_1M,
                                      "koerper_faktor": DISP_BODY, "max_risiko_atr": MAX_RISK_ATR,
                                      "einstieg": "Schluss der Bruchkerze"}},
        "maerkte": maerkte,
    }
    write(res, a.out)
    print(f"geschrieben: {a.out}", flush=True)


if __name__ == "__main__":
    main()
