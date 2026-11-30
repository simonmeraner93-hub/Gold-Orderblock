"""H1-only-Test, nur Gold, Ziel 1:1. Nur Statistik, kein Alarm, kein Telegram.

Regel (vorab festgelegt, ohne 5-Min-Kerzen):
1. H1-Orderblock mit FVG (Standard-Blockerkennung aus signal_check.py, benachbarte Impulskerze).
2. Antest: H1-Kerze nach dem Impuls, die die Zone beruehrt (Long: Tief bis zur Zonenoberkante, Short: Hoch bis
   zur Zonenunterkante) und dabei eine Gegenkerze ist. Jeder weitere Antest mit Gegenkerze setzt die Suche neu.
3. Bestaetigung auf H1: innerhalb von 6 H1-Kerzen nach dem Antest eine grosse Kerze in Richtung (Koerper mindestens
   1,5x Durchschnitt der 20 Kerzen davor), die ueber dem Hoch (Short: unter dem Tief) der Vorkerze schliesst.
4. Einstieg zum Schluss der Bestaetigungskerze. Stop an der Zonenkante (Long: Zonenunterkante), Ziel 1:1.
5. Ungueltig, sobald eine H1-Kerze vor dem Einstieg die Zone auf der falschen Seite schliesst. Dann kein Trade.

Der Vergleich mit dem 5-Min-Test ist direkt: Hier fehlt nur die Bestaetigung auf M5, die Zone und die
Bestaetigung bleiben auf H1.

Kriterium (vorab festgelegt): Ein Ergebnis gilt nur dann als Kandidat, wenn die Frischperiode (Trades vor den
letzten 180 Tagen) beide Kriterien erfuellt:
R: Gewinnquote ueber Break-even inkl. Spread UND Untergrenze des R-Werts je Trade ueber 0.
EUR (10.000 EUR je Trade): EUR je Trade ueber 0 UND Untergrenze des 95-%-Bereichs ueber 0.
Auch ein Kandidat ist nur ein Hinweis fuer einen spaeteren Vorwaertstest, kein Beweis.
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

OUT = os.path.join(ROOT, "docs", "h1_only_test.json")
TAGE = 540
FRISCH_AB_TAGE = 180     # Trades vor diesem Abstand gelten als Frischperiode
RR = 1.0                 # 1:1
WAIT = 6                 # H1-Kerzen nach dem Antest, in denen die Bestaetigung kommen muss
STRONG = 1.5             # Koerper der Bestaetigungskerze, Vielfaches des Durchschnitts
KRITERIUM = ("Vorab festgelegt (Gold, 1:1, nur H1). Kandidat nur, wenn die Frischperiode (Trades vor den letzten "
             "180 Tagen) beide Kriterien erfuellt. R: Gewinnquote ueber Break-even inkl. Spread UND Untergrenze des "
             "R-Werts je Trade ueber 0. EUR (10.000 EUR je Trade): EUR je Trade ueber 0 UND Untergrenze ueber 0.")
HINWEIS = ("H1-only-Test: Gold, Ziel 1:1, 540 Tage. Orderblock auf H1 mit Antest und Bestaetigung auf H1, ohne "
           "5-Min-Kerzen. Nur Statistik, kein Alarm, kein Telegram. Keine Handelsempfehlung.")


def utc(t):
    return datetime.fromtimestamp(int(t), timezone.utc).isoformat(timespec="minutes")


def ergebnis(h, l, j, long_, stop, tgt):
    """Gleiche Regel wie in den anderen Tests: liegen Stop und Ziel in einer Kerze, zaehlt der Stop."""
    if (l[j] <= stop) if long_ else (h[j] >= stop):
        return "stop", -1.0
    for q in range(j + 1, len(h)):
        if (l[q] <= stop) if long_ else (h[q] >= stop):
            return "stop", -1.0
        if (h[q] >= tgt) if long_ else (l[q] <= tgt):
            return "ziel", RR
    return "offen", None


def run_h1(h1, spread):
    """Trades und Trichter, nur auf H1-Kerzen."""
    fun = {"Block mit FVG": 0, "Antest mit Gegenkerze": 0, "Bestaetigung auf H1": 0, "Trade eroeffnet": 0}
    trades = []
    if len(h1) < 61:
        return trades, fun
    o, hh, ll, cc = h1["open"].values, h1["high"].values, h1["low"].values, h1["close"].values
    body = np.abs(cc - o)
    t_ = [int(x.timestamp()) for x in h1["time"]]
    for b in sc.find_blocks(h1):
        k, i = b["k"], b["i"]
        if k != i - 1 or i + 1 >= len(h1) or i + 1 < 60 or not b["fvg"]:
            continue
        long_ = b["kind"] == "long"
        zlo, zhi = float(ll[k]), float(hh[k])
        if not zhi - zlo > 0:
            continue
        fun["Block mit FVG"] += 1
        armed = None
        gegenkerze_gezaehlt = False
        entry = None
        # Kausal wie im M5-Test: der FVG ist erst nach Schluss der Folgekerze i+1 bekannt, also startet die Suche danach
        for j in range(i + 2, len(h1)):
            if (cc[j] < zlo) if long_ else (cc[j] > zhi):
                break                                   # ungueltig, kein Trade aus diesem Block
            hit = (ll[j] <= zhi) if long_ else (hh[j] >= zlo)
            red = (cc[j] < o[j]) if long_ else (cc[j] > o[j])
            if hit and red:
                armed = j
                if not gegenkerze_gezaehlt:
                    fun["Antest mit Gegenkerze"] += 1
                    gegenkerze_gezaehlt = True
                continue
            if armed is None or j - armed > WAIT:
                continue
            if body[j] < STRONG * body[max(0, j - 20):j].mean():
                continue
            if long_ and cc[j] > o[j] and cc[j] > hh[j - 1]:
                entry = j
                break
            if not long_ and cc[j] < o[j] and cc[j] < ll[j - 1]:
                entry = j
                break
        if entry is None:
            continue
        fun["Bestaetigung auf H1"] += 1
        price = float(cc[entry])
        stop = zlo if long_ else zhi
        risk = abs(price - stop)
        if not risk > 0:
            continue
        fun["Trade eroeffnet"] += 1
        kosten = spread / risk
        tg = price + RR * risk if long_ else price - RR * risk
        rv, rr_r = ergebnis(hh, ll, entry, long_, stop, tg)
        r = None if rr_r is None else round(rr_r - kosten, 3)
        trades.append({"t": t_[entry], "kind": b["kind"], "h1_block_t": int(b["t"]), "entry": price, "stop": stop,
                       "tgt": tg, "kosten_R": round(kosten, 3), "res": rv, "r": r,
                       "varianten": {"A": {"res": rv, "r": r}}})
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
           "zeitraum": {"tage": TAGE, "frisch_ab_tage": FRISCH_AB_TAGE}, "errors": []}
    try:
        epic, _ = br.resolve(h, "CFD", ["GOLD"])
        if epic is None:
            raise RuntimeError("Gold nicht gefunden")
        spread = br.measure_spread(h, epic)
        if not spread or spread <= 0:
            raise RuntimeError("Spread nicht gemessen")
        H1 = to_df(br.fetch(h, epic, "H1", TAGE))
        res["daten"] = {"H1_kerzen": len(H1), "H1_von": utc(H1["time"].iloc[0].timestamp())}
        trades, fun = run_h1(H1, spread)
        grenze = now - FRISCH_AB_TAGE * 86400
        frisch = [t for t in trades if t["t"] < grenze]
        letzte = [t for t in trades if t["t"] >= grenze]
        a_frisch = auswertung(frisch)
        res["einstellungen"] = {"Basis": "H1-Orderblock mit FVG, Antest mit Gegenkerze, Bestaetigung auf H1",
                                "wait_H1_kerzen": WAIT, "strong": STRONG}
        res["trichter"] = fun
        res["trades_pro_woche"] = round(len(trades) / (TAGE / 7), 2)
        res["gesamt"] = auswertung(trades)
        res["frisch"] = a_frisch
        res["letzte_180_tage"] = auswertung(letzte)
        res["kandidat"] = bool(a_frisch["entscheidung_R"] and a_frisch["entscheidung_EUR"])
        res["trades"] = trades
        print("Trades:", len(trades))
    except Exception as e:
        res["errors"].append({"fehler": f"{type(e).__name__}: {e}"})
        print("Fehler:", res["errors"][-1]["fehler"])
    br.write(res, OUT)
    return res


if __name__ == "__main__":
    main()
