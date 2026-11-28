"""LTF-Szenariotest, nur Gold, Ziel 1:1. Nur Statistik, kein Alarm, kein Telegram.

Alle Szenarien nutzen 540 Tage M5 und H1, damit kein H1-Block wegen fehlender M5-Daten entfaellt.
Die Szenarien lockern die Regel in Stufen (vorab festgelegt):
  1 Basis: Strukturbruch Pflicht, FVG Pflicht, Bestaetigungskerze mit Koerper >= 1,5x Durchschnitt
  2 ohne Strukturbruch
  3 ohne FVG-Pflicht
  4 weichere Bestaetigung: Koerper >= 1,0x Durchschnitt
  5 alles gelockert: ohne Strukturbruch, ohne FVG, weiche Bestaetigung

Kriterium (vorab festgelegt): Ein Szenario ist nur dann ein Kandidat, wenn es in der Frischperiode
(Trades vor den letzten 180 Tagen) beide Kriterien erfuellt:
R: Gewinnquote ueber Break-even inkl. Spread UND Untergrenze des R-Werts je Trade ueber 0.
EUR (10.000 EUR je Trade): EUR je Trade ueber 0 UND Untergrenze des 95-%-Bereichs ueber 0.
Mehrere Szenarien auf denselben Daten erhoehen die Chance auf einen Zufallstreffer. Auch ein Kandidat
ist deshalb nur ein Hinweis fuer einen spaeteren Vorwaertstest, kein Beweis.
"""
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

os.environ.setdefault("TELEGRAM_BOT_TOKEN", "nicht-benutzt")
os.environ.setdefault("TELEGRAM_CHAT_ID", "nicht-benutzt")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import signal_check as sc  # noqa: E402
import break_retest as br  # noqa: E402
from ltf_ob_test_v3 import to_df, agg, besser, eur_je_trade, besser_eur  # noqa: E402

OUT = os.path.join(ROOT, "docs", "ltf_szenarien_test.json")
TAGE = 540
FRISCH_AB_TAGE = 180     # Trades vor diesem Abstand gelten als Frischperiode
RR = 1.0                 # 1:1
LTF_BARS = 48 * 12       # wie in signal_check.py
WAIT = 12                # wie CONF_WAIT["M5"] in signal_check.py
STRUKT_N = 20            # Kerzen vor dem Block, deren Hoch bzw. Tief der Impuls brechen muss

SZENARIEN = {
    "1 Basis": {"strukt": True, "fvg": True, "strong": 1.5},
    "2 ohne Strukturbruch": {"strukt": False, "fvg": True, "strong": 1.5},
    "3 ohne FVG-Pflicht": {"strukt": True, "fvg": False, "strong": 1.5},
    "4 weiche Bestaetigung": {"strukt": True, "fvg": True, "strong": 1.0},
    "5 alles gelockert": {"strukt": False, "fvg": False, "strong": 1.0},
}
KRITERIUM = ("Vorab festgelegt (Gold, 1:1). Kandidat nur, wenn die Frischperiode (Trades vor den letzten 180 "
             "Tagen) beide Kriterien erfuellt. R: Gewinnquote ueber Break-even inkl. Spread UND Untergrenze des "
             "R-Werts je Trade ueber 0. EUR (10.000 EUR je Trade): EUR je Trade ueber 0 UND Untergrenze ueber 0. "
             "Mehrere Szenarien auf denselben Daten: nur ein Hinweis.")
HINWEIS = ("Szenariotest: Gold, Ziel 1:1, 540 Tage. Regel in Stufen gelockert. Nur Statistik, kein Alarm, "
           "kein Telegram. Keine Handelsempfehlung.")


def utc(t):
    return datetime.fromtimestamp(int(t), timezone.utc).isoformat(timespec="minutes")


def bestaetigung(o, h, l, c, start, zlo, zhi, long_, strong, body):
    """Antest und Bestaetigung wie ltf_confirm in signal_check.py, nur mit einstellbarer Koerpergroesse."""
    n = len(c)
    armed = None
    for j in range(max(start, 1), min(start + LTF_BARS + 1, n)):
        if (long_ and c[j] < zlo) or (not long_ and c[j] > zhi):
            return None
        hit = l[j] <= zhi if long_ else h[j] >= zlo
        red = c[j] < o[j] if long_ else c[j] > o[j]
        if hit and red:
            armed = j
            continue
        if armed is None or j - armed > WAIT:
            continue
        if body[j] < strong * body[max(0, j - 20):j].mean():
            continue
        if long_ and c[j] > o[j] and c[j] > h[j - 1]:
            return j
        if not long_ and c[j] < o[j] and c[j] < l[j - 1]:
            return j
    return None


def ergebnis(h, l, j, long_, stop, tgt):
    """Gleiche Regel wie outcome() im Test: liegen Stop und Ziel in einer Kerze, zaehlt der Stop."""
    if (l[j] <= stop) if long_ else (h[j] >= stop):
        return "stop", -1.0
    for q in range(j + 1, len(h)):
        if (l[q] <= stop) if long_ else (h[q] >= stop):
            return "stop", -1.0
        if (h[q] >= tgt) if long_ else (l[q] <= tgt):
            return "ziel", RR
    return "offen", None


def run(h1, m5, spread, strukt, fvg_pflicht, strong, blocks_h1=None, blocks_m5=None):
    fun = {"H1-Block mit Regel": 0, "H1-Block vor M5-Daten (ausgeschlossen)": 0, "Strukturbruch": 0,
           "H1-Zone beruehrt": 0, "M5-Block nach Reaktion": 0, "Bestaetigung auf M5": 0, "Trade eroeffnet": 0}
    trades = []
    if len(h1) < 61 or len(m5) < 2:
        return trades, fun
    h1t = np.array([int(x.timestamp()) for x in h1.time])
    m5t = np.array([int(x.timestamp()) for x in m5.time])
    h1h, h1l = h1["high"].values, h1["low"].values
    mo, mh, ml, mc = m5["open"].values, m5["high"].values, m5["low"].values, m5["close"].values
    mbody = np.abs(mc - mo)
    # Blockerkennung ist fuer alle Szenarien gleich. Sie wird einmal berechnet und hier uebergeben.
    blocks_h1 = sc.find_blocks(h1) if blocks_h1 is None else blocks_h1
    blocks_m5 = sc.find_blocks(m5, loose=True) if blocks_m5 is None else blocks_m5
    for b in blocks_h1:
        k, i = b["k"], b["i"]
        if k != i - 1 or i + 1 >= len(h1) or i + 1 < 60:
            continue
        if fvg_pflicht and not b["fvg"]:
            continue
        long_ = b["kind"] == "long"
        zlo, zhi = float(h1l[k]), float(h1h[k])
        if not zhi - zlo > 0:
            continue
        fun["H1-Block mit Regel"] += 1
        if h1t[k] < m5t[0]:
            fun["H1-Block vor M5-Daten (ausgeschlossen)"] += 1
            continue
        if strukt:
            vor = slice(max(0, k - STRUKT_N), k)
            bruch = (h1h[k:i + 2].max() > h1h[vor].max()) if long_ else (h1l[k:i + 2].min() < h1l[vor].min())
            if not bruch:
                continue
        fun["Strukturbruch"] += 1
        s = int(np.searchsorted(m5t, h1t[i + 1] + 3600))
        if s >= len(m5t):
            continue
        idx = np.flatnonzero(ml[s:] <= zhi) if long_ else np.flatnonzero(mh[s:] >= zlo)
        if idx.size == 0:
            continue
        touch = s + int(idx[0])
        fun["H1-Zone beruehrt"] += 1
        idx2 = np.flatnonzero(mc[touch:] < zlo) if long_ else np.flatnonzero(mc[touch:] > zhi)
        inv = touch + int(idx2[0]) if idx2.size else None
        stufe = 0
        for mb in blocks_m5:
            if mb["kind"] != b["kind"] or mb["k"] < touch:
                continue
            if inv is not None and mb["k"] >= inv:
                break
            mlo, mhi = float(mb["lo"]), float(mb["hi"])
            if stufe < 1:
                fun["M5-Block nach Reaktion"] += 1
                stufe = 1
            j = bestaetigung(mo, mh, ml, mc, mb["i"] + 1, mlo, mhi, long_, strong, mbody)
            if j is None:
                continue
            if inv is not None and j >= inv:
                break
            fun["Bestaetigung auf M5"] += 1
            price = float(mc[j])
            stop = mlo if long_ else mhi
            risk = abs(price - stop)
            if risk > 0:
                fun["Trade eroeffnet"] += 1
                kosten = spread / risk
                tg = price + RR * risk if long_ else price - RR * risk
                rv, rr_r = ergebnis(mh, ml, j, long_, stop, tg)
                r = None if rr_r is None else round(rr_r - kosten, 3)
                trades.append({"t": int(m5t[j]), "kind": b["kind"], "h1_block_t": int(b["t"]),
                               "m5_block_t": int(mb["t"]), "entry": price, "stop": stop, "tgt": tg,
                               "kosten_R": round(kosten, 3), "res": rv, "r": r,
                               "varianten": {"A": {"res": rv, "r": r}}})
            break
    trades.sort(key=lambda x: x["t"], reverse=True)
    return trades, fun


def auswertung(trades):
    a = agg(trades, rr=RR)
    e = eur_je_trade(trades, "A")
    return {"statistik": a, "euro": e, "entscheidung_R": besser(a), "entscheidung_EUR": besser_eur(e)}


def main():
    h = br.login()
    now = time.time()
    res = {"updated": utc(now), "hinweis": HINWEIS, "kriterium": KRITERIUM,
           "zeitraum": {"tage": TAGE, "frisch_ab_tage": FRISCH_AB_TAGE}, "errors": [], "szenarien": {}}
    try:
        epic, _ = br.resolve(h, "CFD", ["GOLD"])
        if epic is None:
            raise RuntimeError("Gold nicht gefunden")
        spread = br.measure_spread(h, epic)
        if not spread or spread <= 0:
            raise RuntimeError("Spread nicht gemessen")
        H1 = to_df(br.fetch(h, epic, "H1", TAGE))
        M5 = to_df(br.fetch(h, epic, "M5", TAGE))
        res["daten"] = {"H1_kerzen": len(H1), "M5_kerzen": len(M5),
                        "M5_von": utc(M5["time"].iloc[0].timestamp()), "H1_von": utc(H1["time"].iloc[0].timestamp())}
        grenze = now - FRISCH_AB_TAGE * 86400
        blocks_h1 = sc.find_blocks(H1)
        blocks_m5 = sc.find_blocks(M5, loose=True)
        for name, p in SZENARIEN.items():
            trades, fun = run(H1, M5, spread, p["strukt"], p["fvg"], p["strong"], blocks_h1, blocks_m5)
            frisch = [t for t in trades if t["t"] < grenze]
            letzte = [t for t in trades if t["t"] >= grenze]
            a_frisch = auswertung(frisch)
            res["szenarien"][name] = {
                "einstellungen": p, "trichter": fun,
                "trades_pro_woche": round(len(trades) / (TAGE / 7), 2),
                "gesamt": auswertung(trades),
                "frisch": a_frisch,
                "letzte_180_tage": auswertung(letzte),
                "kandidat": bool(a_frisch["entscheidung_R"] and a_frisch["entscheidung_EUR"]),
                "trades": trades,
            }
            print(name, "Trades:", len(trades))
    except Exception as e:
        res["errors"].append({"fehler": f"{type(e).__name__}: {e}"})
        print("Fehler:", res["errors"][-1]["fehler"])
    br.write(res, OUT)
    return res


if __name__ == "__main__":
    main()
