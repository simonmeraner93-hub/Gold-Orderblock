"""Heikin-Ashi-Strategie - Backtest (H1 und M5, Gold und Nasdaq 100).

Getrennt von Orderblock-Bot, FVG-Strategie und break_retest.py. Importiert nichts aus diesen Dateien.
Aendert keinen Live-Bot und committet nichts. Schreibt nur ha_backtest.json und ha_backtest.txt
in das Arbeitsverzeichnis (im Workflow als Artefakt hochgeladen).

Abruf wie fvg_strategie.py (Capital.com Demo; Secrets CAPITAL_API_KEY, CAPITAL_IDENTIFIER,
CAPITAL_PASSWORD). Offline-Pruefung ohne Login: --offline PFAD (Format wie docs/data.json).

REGELN (Long; Short spiegelbildlich)
  Heikin-Ashi (HA) aus echten Kerzen:
    HA-Schluss       = (O + H + L + C) / 4
    HA-Eroeffnung    = (HA-Eroeffnung vorher + HA-Schluss vorher) / 2
    HA-Hoch          = max(H, HA-Eroeffnung, HA-Schluss)
    HA-Tief          = min(L, HA-Eroeffnung, HA-Schluss)
  Signal (je Zeitrahmen H1 bzw. M5): die letzten 3 abgeschlossenen HA-Kerzen sind gruen und haben
    keinen unteren Docht (HA-Tief = HA-Eroeffnung). Short: rot, ohne oberen Docht.
    Nur das ERSTE Signal einer Serie zaehlt.
  Einstieg: Schlusskurs der dritten Kerze (echte Kurse, nicht HA-Kurse).
  Stop:     Tief der letzten 3 echten Kerzen (Short: Hoch). Ist der Abstand groesser als 3x ATR(14),
            wird der Trade ausgelassen.
  Ausstieg, je Ausstiegsart getrennt ausgewertet:
    R1, R2, R3  Ziel bei 1R, 2R bzw. 3R, sonst Stop.
    FARBE       Ausstieg zum Schlusskurs der ersten Gegenfarben-HA-Kerze.
    Zeitlimit:  24 H1-Kerzen bzw. 288 M5-Kerzen (je 1 Tag), dann zum Schlusskurs.
    Trifft eine Kerze Stop und Ziel gleichzeitig: Verlust (wie im FVG-Backtest).
  Varianten:
    Basis       nur das HA-Signal
    Trend       wie Basis, aber Long nur bei EMA20 ueber EMA50, Short nur bei EMA20 unter EMA50
                (EMA auf echten Schlusskursen desselben Zeitrahmens)
    Bot-Trend   wie Basis, aber nur in Richtung des H1-Trends wie get_trend() im Bot:
                long = H1-EMA20 ueber EMA50 und H1-Schluss ueber EMA50, short umgekehrt, sonst kein Trade.
                Bei M5 zaehlt die letzte H1-Kerze, die vor dem Start der M5-Kerze abgeschlossen war.
    Zwei-Kerzen wie Basis, aber das Signal kommt schon nach 2 passenden HA-Kerzen (statt 3).
                Quelle: therighttrader.com, "Two-bar confirmation" (zweite Kerze in neuer Farbe ohne Docht).
                Stop, Ziele und Ausstiege bleiben wie bei Basis, damit nur das Signal geaendert wird.
  Ein Trade gleichzeitig je Markt, Zeitrahmen, Variante und Ausstiegsart.

AUSWERTUNG
  Trefferquote mit 95%-Bereich (Wilson), Durchschnitt in R (Ø R), Aufteilung in Entwicklung
  (erste 2/3 der Daten) und Kontrolle (letztes Drittel).
  Kosten-Grenze: Punkte pro Trade, bei denen das Ergebnis genau 0 wird. Liegt der echte Spread
  darueber, bleibt kein Vorteil.
  Vergleich mit Zufallseinstiegen: gleiche Anzahl, gleiche Stop- und Zielregeln, zufaellige Richtung
  (Ausstieg 2R, Basis).
  Spread und Gebuehren sind nicht eingerechnet.
"""
import os
import sys
import json
import time
import argparse
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

BASE = "https://demo-api-capital.backend-capital.com/api/v1"
MARKTE = [("gold", "Gold", ["GOLD"]), ("us100", "Nasdaq 100", ["US100"])]
RES = {"M5": "MINUTE_5", "H1": "HOUR"}
TAGE = {"M5": 180, "H1": 540}            # Tage zurueck, wie beim FVG-Backtest
ZEITRAHMEN = ("H1", "M5")
TS = {"H1": 24, "M5": 288}               # Zeitlimit in Kerzen, je 1 Tag
SIG_N = 3                                # Anzahl HA-Kerzen fuer das Signal
SIG_ZWEI = 2                             # Variante Zwei-Kerzen: Signal schon nach 2 HA-Kerzen
STOP_N = 3                               # Stop: Tief bzw. Hoch der letzten 3 echten Kerzen (alle Varianten)
MAX_RISK_ATR = 3.0
ATR_N = 14
EMA_SCHNELL, EMA_LANGSAM = 20, 50
VARIANTEN = ("Basis", "Trend", "Bot-Trend", "Zwei-Kerzen")
AUSSTIEGE = ("R1", "R2", "R3", "FARBE")
ZUFALL_RUNS = 200
ZUFALL_SEED = 42
EPS = 1e-9
OUT_JSON = "ha_backtest.json"
OUT_TXT = "ha_backtest.txt"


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
            rows[t] = tuple((p[k]["bid"] + p[k]["ask"]) / 2 for k in ("openPrice", "highPrice", "lowPrice", "closePrice"))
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
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    out = {}
    for m in d["markets"]:
        frames = {}
        for tf in ZEITRAHMEN:
            if tf not in m["frames"]:
                continue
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


# ---------- Indikatoren und Signal ----------

def heikin_ashi(o, h, l, c):
    hc = (o + h + l + c) / 4.0
    ho = np.empty_like(hc)
    ho[0] = (o[0] + c[0]) / 2.0
    for i in range(1, len(hc)):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2.0
    hh = np.maximum(np.maximum(h, ho), hc)
    hl = np.minimum(np.minimum(l, ho), hc)
    return ho, hh, hl, hc


def atr(h, l, c, n=ATR_N):
    pc = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).rolling(n).mean().to_numpy()


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def bot_trend(c):
    """Trend wie get_trend() im Bot: EMA20 ueber EMA50 und Schluss ueber EMA50 = long, umgekehrt = short.
    Auf H1-Schlusskursen. +1 long, -1 short, 0 neutral. Nur vergangene Kerzen (kausal)."""
    e_s, e_l = ema(c, EMA_SCHNELL), ema(c, EMA_LANGSAM)
    warm = np.arange(len(c)) >= EMA_LANGSAM
    tr = np.zeros(len(c), dtype=int)
    tr[warm & (e_s > e_l) & (c > e_l)] = 1
    tr[warm & (e_s < e_l) & (c < e_l)] = -1
    return tr


def trend_aus_h1(t_ziel, t_h1, trend_h1, dauer_h1=3600):
    """Pro Zielkerze der H1-Trend (+1, -1, 0) der letzten H1-Kerze, die vor dem Start der Zielkerze abgeschlossen war.
    Konservativ: H1-Kerze m zaehlt erst, wenn t_h1[m] + 3600 <= Start der Zielkerze. So gibt es keinen
    Blick in die Zukunft, egal ob die API den Kerzen-Start oder das Kerzen-Ende als Zeit liefert."""
    m = np.searchsorted(t_h1 + dauer_h1, t_ziel, side="right") - 1
    return np.where(m >= 0, trend_h1[np.clip(m, 0, None)], 0)


def erlaubt_aus_h1(t_ziel, t_h1, trend_h1, dauer_h1=3600):
    tr = trend_aus_h1(t_ziel, t_h1, trend_h1, dauer_h1)
    return {1: tr == 1, -1: tr == -1}


def zufall_bot(n, h, l, c, ho, hc, at, bot_tr, anz, tf, ausstieg, rng):
    """Zufallseinstiege mit den gleichen Regeln wie Bot-Trend: zufaellige Kerze, Richtung = H1-Trend dort.
    Gleiche Anzahl Einstiege wie die echten Bot-Trend-Signale. Liefert das Ø R je Lauf."""
    werte = []
    for _ in range(ZUFALL_RUNS):
        ks = rng.integers(SIG_N - 1, n - 1, size=anz)
        sg = bot_tr[ks]
        ok = sg != 0
        zk = sorted(zip(ks[ok].tolist(), sg[ok].tolist()))
        tr = run_trades(zk, h, l, c, ho, hc, at, None, tf, ausstieg)
        if tr:
            werte.append(float(np.mean([x["R"] for x in tr])))
    return np.array(werte)


def signal_idx(ho, hh, hl, hc, sign, n_kerzen=SIG_N):
    """Indizes der ERSTEN Kerze jeder Serie von n_kerzen passenden HA-Kerzen."""
    if sign == 1:
        ok = (hc > ho) & (hl >= ho - EPS)
    else:
        ok = (hc < ho) & (hh <= ho + EPS)
    n = len(ok)
    cond = np.zeros(n, dtype=bool)
    if n >= n_kerzen:
        run = np.ones(n - n_kerzen + 1, dtype=bool)
        for s in range(n_kerzen):
            run &= ok[s: n - n_kerzen + 1 + s]
        cond[n_kerzen - 1:] = run
    new = cond.copy()
    new[1:] &= ~cond[:-1]
    return np.nonzero(new)[0]


def kandidaten(ho, hh, hl, hc, n_kerzen=SIG_N):
    lang = [(int(k), 1) for k in signal_idx(ho, hh, hl, hc, 1, n_kerzen)]
    kurz = [(int(k), -1) for k in signal_idx(ho, hh, hl, hc, -1, n_kerzen)]
    return sorted(lang + kurz)


# ---------- Trades ----------

def run_trades(kand, h, l, c, ho, hc, at, filt, tf, ausstieg):
    """kand: Liste (k, richtung), nach k sortiert. filt: None oder {1: bool-Array, -1: bool-Array}."""
    n = len(c)
    ts = TS[tf]
    out = []
    busy = -1
    for k, sign in kand:
        if k <= busy or k < STOP_N - 1 or k + 1 >= n:
            continue
        if filt is not None and not filt[sign][k]:
            continue
        entry = c[k]
        if sign == 1:
            stop = np.min(l[k - STOP_N + 1: k + 1])
            risk = entry - stop
        else:
            stop = np.max(h[k - STOP_N + 1: k + 1])
            risk = stop - entry
        if not (risk > 0) or not np.isfinite(at[k]) or risk > MAX_RISK_ATR * at[k]:
            continue
        end = min(n - 1, k + ts)
        fut = slice(k + 1, end + 1)
        if sign == 1:
            hit_s = np.nonzero(l[fut] <= stop)[0]
        else:
            hit_s = np.nonzero(h[fut] >= stop)[0]
        j_s = k + 1 + int(hit_s[0]) if hit_s.size else None

        if ausstieg != "FARBE":
            R = float(ausstieg[1])
            tgt = entry + sign * R * risk
            if sign == 1:
                hit_t = np.nonzero(h[fut] >= tgt)[0]
            else:
                hit_t = np.nonzero(l[fut] <= tgt)[0]
            j_t = k + 1 + int(hit_t[0]) if hit_t.size else None
            if j_s is not None and (j_t is None or j_s <= j_t):
                j, r = j_s, -1.0
            elif j_t is not None:
                j, r = j_t, R
            else:
                j, r = end, sign * (c[end] - entry) / risk
        else:
            if sign == 1:
                flip = np.nonzero(hc[fut] < ho[fut])[0]
            else:
                flip = np.nonzero(hc[fut] > ho[fut])[0]
            j_f = k + 1 + int(flip[0]) if flip.size else None
            if j_s is not None and (j_f is None or j_s <= j_f):
                j, r = j_s, -1.0
            elif j_f is not None:
                j, r = j_f, sign * (c[j_f] - entry) / risk
            else:
                j, r = end, sign * (c[end] - entry) / risk

        out.append({"k": int(k), "j": int(j), "sign": int(sign), "R": float(r), "risk": float(risk)})
        busy = j
    return out


# ---------- Auswertung ----------

def wilson(s, n, z=1.96):
    if n == 0:
        return None, None
    p = s / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(m - w), float(m + w)


def zusammen(trades):
    n = len(trades)
    if n == 0:
        return {"n": 0}
    rs = np.array([t["R"] for t in trades], dtype=float)
    risks = np.array([t["risk"] for t in trades], dtype=float)
    win = int((rs > 0).sum())
    lo, hi = wilson(win, n)
    avg = float(rs.mean())
    inv = float(np.mean(1.0 / risks))
    return {"n": n, "gewinner": win, "trefferquote": win / n, "ci": [lo, hi],
            "avgR": avg, "sumR": float(rs.sum()), "grenze_punkte": avg / inv}


def analyse_tf(F, tf, h1=None):
    """F: Kerzen des Zeitrahmens tf. h1: H1-Kerzen desselben Marktes (fuer die Variante Bot-Trend)."""
    o, h, l, c = F["o"], F["h"], F["l"], F["c"]
    n = len(c)
    ho, hh, hl, hc = heikin_ashi(o, h, l, c)
    at = atr(h, l, c)
    e_s, e_l = ema(c, EMA_SCHNELL), ema(c, EMA_LANGSAM)
    warm = np.arange(n) >= EMA_LANGSAM
    erlaubt = {1: warm & (e_s > e_l), -1: warm & (e_s < e_l)}
    if h1 is None:
        bot_tr = np.zeros(n, dtype=int)
    else:
        bot_tr = trend_aus_h1(F["t"], h1["t"], bot_trend(h1["c"]))
    bot = {1: bot_tr == 1, -1: bot_tr == -1}
    filter_je = {"Basis": None, "Trend": erlaubt, "Bot-Trend": bot, "Zwei-Kerzen": None}
    kand = kandidaten(ho, hh, hl, hc)
    kand_zwei = kandidaten(ho, hh, hl, hc, n_kerzen=SIG_ZWEI)
    split = int(n * 2 / 3)

    res = {}
    for var in VARIANTEN:
        filt = filter_je[var]
        k_liste = kand_zwei if var == "Zwei-Kerzen" else kand
        res[var] = {}
        for ex in AUSSTIEGE:
            tr = run_trades(k_liste, h, l, c, ho, hc, at, filt, tf, ex)
            res[var][ex] = {
                "gesamt": zusammen(tr),
                "lang": zusammen([x for x in tr if x["sign"] == 1]),
                "kurz": zusammen([x for x in tr if x["sign"] == -1]),
                "entwicklung": zusammen([x for x in tr if x["k"] < split]),
                "kontrolle": zusammen([x for x in tr if x["k"] >= split]),
            }

    # Zufallsvergleich: gleiche Anzahl Einstiege, zufaellige Richtung, Basis, Ausstieg 2R
    rng = np.random.default_rng(ZUFALL_SEED)
    werte = []
    anz = len(kand)
    if anz and n > SIG_N + 2:
        for _ in range(ZUFALL_RUNS):
            ks = rng.integers(SIG_N - 1, n - 1, size=anz)
            ss = rng.choice(np.array([1, -1]), size=anz)
            zk = sorted(zip(ks.tolist(), ss.tolist()))
            tr = run_trades(zk, h, l, c, ho, hc, at, None, tf, "R2")
            if tr:
                werte.append(float(np.mean([x["R"] for x in tr])))
    real = res["Basis"]["R2"]["gesamt"].get("avgR")
    zufall = None
    if werte and real is not None:
        arr = np.array(werte)
        zufall = {"runs": len(werte), "median": float(np.median(arr)),
                  "p05": float(np.percentile(arr, 5)), "p95": float(np.percentile(arr, 95)),
                  "anteil_gleich_oder_besser": float(np.mean(arr >= real)), "ha_avgR": real}

    # Zufallsvergleich fuer Bot-Trend: gleiche Anzahl wie die echten Bot-Trend-Signale, gleiche Regeln,
    # nur der Einstieg ist zufaellig (Richtung = H1-Trend an dieser Kerze). Je Ausstieg getrennt.
    anz_bot = sum(1 for k, s in kand if bot[s][k])
    zufall_bot_ergebnis = {}
    if anz_bot and n > SIG_N + 2:
        rng_b = np.random.default_rng(ZUFALL_SEED)
        for ex in AUSSTIEGE:
            arr = zufall_bot(n, h, l, c, ho, hc, at, bot_tr, anz_bot, tf, ex, rng_b)
            real_b = res["Bot-Trend"][ex]["gesamt"].get("avgR")
            if arr.size and real_b is not None:
                zufall_bot_ergebnis[ex] = {"runs": int(arr.size), "median": float(np.median(arr)),
                                           "p05": float(np.percentile(arr, 5)),
                                           "p95": float(np.percentile(arr, 95)),
                                           "anteil_gleich_oder_besser": float(np.mean(arr >= real_b)),
                                           "bot_avgR": real_b}
    return {"kerzen": int(n), "signale": int(anz), "varianten": res, "zufall": zufall,
            "zufall_bot": zufall_bot_ergebnis}


def analyse(daten):
    ergebnis = {}
    for key, name, _ in MARKTE:
        if key not in daten:
            continue
        ergebnis[key] = {"name": name, "zeitrahmen": {}}
        for tf in ZEITRAHMEN:
            if tf in daten[key]:
                ergebnis[key]["zeitrahmen"][tf] = analyse_tf(daten[key][tf], tf, daten[key].get("H1"))
    return ergebnis


# ---------- Bericht ----------

def de(x, nd=2, vorz=False):
    if x is None:
        return "-"
    s = f"{x:+.{nd}f}" if vorz else f"{x:.{nd}f}"
    return s.replace(".", ",")


def pct(x):
    return "-" if x is None else f"{x * 100:.1f} %".replace(".", ",")


def bericht(ergebnis, zeitraum):
    z = []
    z.append("HEIKIN-ASHI-BACKTEST (Demo-Daten, ohne Spread und Gebuehren)")
    z.append(f"Zeitraum: {zeitraum}")
    z.append("Ø R = Durchschnitt in Risikoeinheiten (1R = Stop-Abstand). Trefferquote = Anteil Trades mit R > 0.")
    z.append("Kosten-Grenze = Punkte pro Trade, bei denen das Ergebnis genau 0 wird. Liegt der echte Spread darueber, bleibt kein Vorteil.")
    for key, m in ergebnis.items():
        for tf, t in m["zeitrahmen"].items():
            z.append("")
            z.append(f"--- {m['name']} · {tf} · {t['kerzen']} Kerzen · {t['signale']} Signale ---")
            zf = t["zufall"]
            if zf:
                z.append(f"Zufall (Basis, 2R): Ø R Median {de(zf['median'], 2, True)} "
                         f"(90 %: {de(zf['p05'], 2, True)} bis {de(zf['p95'], 2, True)}). "
                         f"Anteil Zufallslaeufe mit gleichem oder besserem Ø R: {pct(zf['anteil_gleich_oder_besser'])}")
            zb = t.get("zufall_bot") or {}
            if zb:
                teile = []
                for ex in AUSSTIEGE:
                    if ex in zb:
                        x = zb[ex]
                        teile.append(f"{ex}: Median {de(x['median'], 2, True)}, Anteil gleich/besser "
                                     f"{pct(x['anteil_gleich_oder_besser'])} (Bot-Trend Ø R {de(x['bot_avgR'], 2, True)})")
                z.append("Zufall in Bot-Trend-Richtung, gleiche Regeln: " + " · ".join(teile))
            for var in VARIANTEN:
                for ex in AUSSTIEGE:
                    e = t["varianten"][var][ex]
                    g = e["gesamt"]
                    if g["n"] == 0:
                        z.append(f"{var} {ex}: keine Trades")
                        continue
                    lo, hi = g["ci"]
                    if g["avgR"] > 0:
                        grenze = f"{de(g['grenze_punkte'], 2)} Punkte"
                    else:
                        grenze = "kein Vorteil auch ohne Kosten"
                    dv, kt = e["entwicklung"], e["kontrolle"]
                    dv_s = f"Entw. {de(dv['avgR'], 2, True)} (n={dv['n']})" if dv["n"] else "Entw. -"
                    kt_s = f"Kontr. {de(kt['avgR'], 2, True)} (n={kt['n']})" if kt["n"] else "Kontr. -"
                    lg, kz = e["lang"], e["kurz"]
                    lg_s = f"Long {de(lg['avgR'], 2, True)} (n={lg['n']})" if lg["n"] else "Long -"
                    kz_s = f"Short {de(kz['avgR'], 2, True)} (n={kz['n']})" if kz["n"] else "Short -"
                    z.append(f"{var} {ex}: n={g['n']}, Trefferq. {pct(g['trefferquote'])} "
                             f"(95 %: {pct(lo)} bis {pct(hi)}), Ø R {de(g['avgR'], 2, True)}, "
                             f"{dv_s}, {kt_s}, {lg_s}, {kz_s}, Kosten-Grenze: {grenze}")
    return "\n".join(z) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", default=None, help="Pfad zu einer Datei im Format docs/data.json")
    args = ap.parse_args()

    if args.offline:
        daten = load_offline(args.offline)
    else:
        h = login()
        daten = {}
        for key, name, cands in MARKTE:
            epic = resolve(h, cands)
            if epic is None:
                print(f"Markt nicht gefunden: {name}", file=sys.stderr)
                continue
            daten[key] = {tf: fetch(h, epic, tf, TAGE[tf]) for tf in ZEITRAHMEN}
            print(f"{name}: " + ", ".join(f"{tf} {len(daten[key][tf]['c'])} Kerzen" for tf in ZEITRAHMEN))

    ergebnis = analyse(daten)

    zeiten = [F["t"][0] for m in daten.values() for F in m.values() if len(F["t"])]
    zeiten_bis = [F["t"][-1] for m in daten.values() for F in m.values() if len(F["t"])]
    zeitraum = ""
    if zeiten:
        von = datetime.fromtimestamp(int(min(zeiten)), tz=timezone.utc).strftime("%d.%m.%Y")
        bis = datetime.fromtimestamp(int(max(zeiten_bis)), tz=timezone.utc).strftime("%d.%m.%Y")
        zeitraum = f"{von} bis {bis} (UTC)"

    txt = bericht(ergebnis, zeitraum)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"zeitraum": zeitraum, "regeln": {"sig_n": SIG_N, "max_risk_atr": MAX_RISK_ATR,
                                                       "zeitlimit": TS, "varianten": list(VARIANTEN)},
                   "ergebnis": ergebnis}, f, ensure_ascii=False, indent=1)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("```\n" + txt + "```\n")


if __name__ == "__main__":
    main()
