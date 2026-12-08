"""FVG-Strategie (Fair Value Gap nach dem Video-Ablauf) - Backtest.

Getrennt vom Gold-Orderblock-Bot und von break_retest.py. Importiert nichts aus diesen Dateien.
Schreibt nur docs/fvg.json.

Abruf: wie break_retest.py (Capital.com Demo; Secrets CAPITAL_API_KEY, CAPITAL_IDENTIFIER,
CAPITAL_PASSWORD). Offline-Pruefung ohne Login: --offline PFAD (Format wie docs/data.json).

REGELN (Long; Short spiegelbildlich)
  1 Richtung       H1-Trend long: EMA20 ueber EMA50 und Schlusskurs ueber EMA50 (wie der Bot).
                   Neutral: kein Trade.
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
  7 Ziel           1R, 2R und 3R getrennt ausgewertet. Trifft eine Kerze Stop und Ziel gleichzeitig: Verlust.
                   Nach 288 Kerzen (1 Tag) Ausstieg zum Schlusskurs. Ein Trade gleichzeitig je Markt und Variante.

ZUORDNUNG WIE IM VIDEO
  - 1H-Zone: Manipulation und Einstieg auf 5M. 4H-Zone: Manipulation und Einstieg auf 15M (aus 5M gebildet).
  - Ziel (Hauptergebnis "teil"): bei 1R die Haelfte raus, danach Stop auf dem Einstieg, Rest bis 3R.
    Zum Vergleich: volle Position auf 1R, 2R oder 3R.

ABWEICHUNGEN VOM VIDEO (wegen der Daten)
  - Einstieg wird auf 5M bzw. 15M simuliert, nicht im 1M-Chart (1M wird nicht abgerufen).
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
    ("dax", "DAX", ["DE40", "GER40", "DAX40"]),
    ("eurusd", "EUR/USD", ["EURUSD"]),
    ("gbpusd", "GBP/USD", ["GBPUSD"]),
]
RES = {"M5": "MINUTE_5", "H1": "HOUR"}
TAGE = {"M5": (180, 120, 60), "H1": (540, 365, 180)}  # Tage zurueck, kuerzer falls die API weniger liefert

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
ROME = ZoneInfo("Europe/Rome")

REGELN = [
    "1 Richtung: H1-Trend long (EMA20 ueber EMA50 und Schluss ueber EMA50). Neutral: kein Trade.",
    "2 Zone: bullische FVG auf H1 bzw. 4H. Zone = Hoch der 1. bis Tief der 3. Kerze. 72 Stunden gueltig.",
    "   Beruehrt: 5M-Tief erreicht die Oberkante. Gebrochen: 5M-Schluss unter der Unterkante.",
    "3 Manipulation: Sweep in der Zone (5M bei H1-Zonen, 15M bei 4H-Zonen). Kerze unterschreitet das Tief der",
    "   letzten 10 Kerzen und schliesst darueber.",
    "4 Bestaetigung: Displacement innerhalb 3 Kerzen. Koerper >= 1,5x Durchschnitt, schliesst ueber dem Sweep-Hoch,",
    "   und erzeugt selbst eine neue 5M-FVG.",
    "5 Einstieg: Limit an der Oberkante der neuen 5M-FVG, bis 24 Kerzen. Storno bei Schluss unter der Unterkante.",
    "6 Stop: Tief des Sweeps. Hoechstens 3x ATR(14) auf 5M.",
    "7 Ziel (Video, Hauptergebnis 'teil'): bei 1R die Haelfte raus, danach Stop auf Einstieg (Break-even),",
    "   Rest bis 3R. Zum Vergleich: volle Position auf 1R, 2R oder 3R. Stop und Ziel in derselben Kerze: Verlust.",
    "   Ausstieg nach 1 Tag. Ein Trade gleichzeitig je Markt und Variante.",
    "Abweichung: Einstieg auf 5M bzw. 15M statt 1M. Keine Teilgewinne und kein Break-even wie im Video.",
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
    tfm = {"M5": 5, "H1": 60}[tf]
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
        for tf in ("M5", "H1"):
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


def trend_arr(H):
    """Trend je H1-Kerze: +1 long, -1 short, 0 neutral. Gleiche Regel wie der Bot (EMA20/EMA50 und Schluss)."""
    c = pd.Series(H["c"])
    e20 = c.ewm(span=20, adjust=False).mean().values
    e50 = c.ewm(span=50, adjust=False).mean().values
    cv = H["c"]
    t = np.zeros(len(cv), dtype=int)
    t[(e20 > e50) & (cv > e50)] = 1
    t[(e20 < e50) & (cv < e50)] = -1
    return t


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
    return {"t": M["t"], "o": o, "h": h, "l": l, "c": c, "pm": pm, "sweep": sweep,
            "big": big, "gap3": gap3, "atr": atr}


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


def sim(M, k_fill, entry, sl, R, kk):
    """Ergebnis in R und Ausstiegskerze. None = noch offen am Datenende."""
    tp = entry + kk * R
    n = len(M["c"])
    end = k_fill + TIME_STOP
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


def sim_teil(M, k_fill, entry, sl, R):
    """Video-Variante: bei 1R die Haelfte, danach Stop auf dem Einstieg (Break-even), Rest bis 3R.
    Ergebnis in R fuer die ganze Position. Stop und Ziel in derselben Kerze: Stop zuerst.
    Ein Teilgewinn wird erst ab der naechsten Kerze auf Break-even gesetzt (konservativ)."""
    tp1 = entry + R
    tp2 = entry + TEIL_REST_R * R
    n = len(M["c"])
    end = k_fill + TIME_STOP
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
                    res, ex = {}, {}
                    for kk in RRS:
                        r, m = sim(Mf, k, su["entry"], su["sl"], su["R"], kk)
                        res[kk] = r
                        ex[kk] = int(Mf["t"][m])
                    r, m = sim_teil(Mf, k, su["entry"], su["sl"], su["R"])
                    res["teil"] = r
                    ex["teil"] = int(Mf["t"][m])
                    zlo, zhi = (lo, hi) if sign == 1 else (-hi, -lo)
                    trades.append({
                        "richtung": "long" if sign == 1 else "short",
                        "t_fill": int(Mf["t"][k]), "t_exit": ex, "res": res,
                        "einstieg": round(sign * su["entry"], 2), "stop": round(sign * su["sl"], 2),
                        "zone": [round(zlo, 2), round(zhi, 2)], "sitzung": sitzung(int(Mf["t"][k])),
                    })
        trades.sort(key=lambda x: x["t_fill"])
        varianten = {}
        gewaehlt = {}
        for kk in list(RRS) + ["teil"]:
            busy = -1
            taken = []
            for tr in trades:
                if tr["t_fill"] < busy:
                    continue
                taken.append(tr)
                r = tr["res"][kk]
                busy = tr["t_exit"][kk] if r is not None else float("inf")
            gewaehlt[kk] = {id(tr) for tr in taken}
            rs = [tr["res"][kk] for tr in taken]
            spät = [tr["res"][kk] for tr in taken if tr["t_fill"] >= t_split]
            sess = {}
            for name in ("09-12 Uhr", "15:30-18 Uhr", "uebrige"):
                sess[name] = stats([tr["res"][kk] for tr in taken if tr["sitzung"] == name], kk)
            varianten[str(kk)] = {"gesamt": stats(rs, kk), "letztes_drittel": stats(spät, kk), "sitzung": sess}
        setups = []
        for tr in trades[-40:]:
            rec = {x: tr[x] for x in ("richtung", "einstieg", "stop", "zone", "sitzung")}
            rec["zeit"] = fmt(tr["t_fill"])
            rec["ergebnis"] = {str(kk): tr["res"][kk] for kk in list(RRS) + ["teil"]}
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
    a = ap.parse_args()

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
            for tf in ("M5", "H1"):
                for days in TAGE[tf]:
                    try:
                        frames[tf] = fetch(h, ep, tf, days)
                        break
                    except Exception as e:  # kuerzere Historie versuchen
                        print(f"{name} {tf} {days} Tage: {e}", flush=True)
            if len(frames) == 2:
                quellen[key] = (name, frames)

    maerkte = []
    for key, name, _ in MARKTE:
        if key not in quellen:
            continue
        _, frames = quellen[key]
        M5, H1 = frames["M5"], frames["H1"]
        ergebnis = analyse(M5, H1)
        maerkte.append({
            "key": key, "name": name,
            "zeitraum": {"M5": [fmt(M5["t"][0]), fmt(M5["t"][-1])], "H1": [fmt(H1["t"][0]), fmt(H1["t"][-1])]},
            "zonen": ergebnis,
        })
        print(f"{name}: ok", flush=True)

    res = {
        "stand": datetime.now(timezone.utc).astimezone(ROME).strftime("%d.%m.%Y %H:%M"),
        "modus": modus,
        "regeln": REGELN,
        "parameter": {"sweep_kerzen": N_SWEEP, "koerper_faktor": DISP_BODY, "displacement_fenster": DISP_WIN,
                      "einstieg_kerzen": ENTRY_WAIT, "ausstieg_kerzen": TIME_STOP, "zone_stunden": 72,
                      "max_risiko_atr": MAX_RISK_ATR, "ziele_R": list(RRS),
                      "hauptziel": "teil", "teil": {"anteil_bei_1R": TEIL_ANTEIL, "rest_ziel_R": TEIL_REST_R},
                      "manipulation": {"H1": "5M", "4H": "15M"}},
        "maerkte": maerkte,
    }
    write(res, a.out)
    print(f"geschrieben: {a.out}", flush=True)


if __name__ == "__main__":
    main()
