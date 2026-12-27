"""LTF-Ortstest v2: H1-Orderblock, Reaktion auf H1, erster starker M5-Orderblock, Einstieg nach Antest und Bestaetigung (nur Statistik).

Kein Alarm, kein Telegram. signal_check.py (Live-Bot) bleibt unveraendert.
Je Markt:
1. H1-Orderblock wie im LTF-Test: Block direkt vor dem Impuls, mit FVG, im H1-Trend.
2. Reaktion auf H1: Nach dem H1-Block beruehrt der Kurs die H1-Zone. Der H1-Block ist ungueltig, sobald
   ein M5-Schluss die Zone auf der anderen Seite verlaesst (Short: ueber die Zone, Long: unter die Zone).
3. Danach der erste starke M5-Orderblock gleicher Richtung wie der H1-Block, der nach dieser Beruehrung
   entsteht. Er muss NICHT in der H1-Zone liegen, und es gibt keine Abstandsgrenze.
   Wird ein M5-Block nicht angetestet, wird der naechste gleicher Richtung geprueft.
4. Auf M5: Antest des M5-Blocks und Bestaetigungskerze (ltf_confirm aus signal_check.py), wie bei jeder Reaktion.
5. Kein Trendfilter: Die Richtung des H1-Trends spielt keine Rolle.
6. Stop an der Kante des M5-Blocks, Ziel 1,5 R. R netto nach gemessenem Spread (Spread/Risiko je Trade).
Pro H1-Block hoechstens ein Trade: der erste angetestete und bestaetigte M5-Block.
"""
import math
import os
import random
import sys
import time
from datetime import datetime, timezone

import pandas as pd

# signal_check liest beim Import die Telegram-Variablen. Hier werden sie nicht benutzt.
os.environ.setdefault("TELEGRAM_BOT_TOKEN", "nicht-benutzt")
os.environ.setdefault("TELEGRAM_CHAT_ID", "nicht-benutzt")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import signal_check as sc  # noqa: E402
import break_retest as br  # noqa: E402

OUT = os.path.join(ROOT, "docs", "ltf_ob_test_v3.json")
M5_DAYS = 180
H1_DAYS = 540
RR = sc.LTF_RR   # 1,5, wie beim LTF-Test (Basis)
VARIANTEN = {"Basis": RR, "A": 1.0, "B": 0.5}   # vorab festgelegt, nicht nach Ergebnis gewaehlt
NOTIONAL_EUR = 10000.0   # 500 EUR Einsatz x Hebel 1:20, fest je Trade (so wird real gehandelt)
MAERKTE_TEST = ("gold", "us100", "dax")   # Nutzerwahl: Gold, Nasdaq 100, DAX. EUR/USD und GBP/USD nicht im Test.
KRITERIUM = ("Vorab festgelegt, zwei Auswertungen. R: Gewinnquote ueber Break-even inkl. Spread UND Untergrenze des "
             "R-Werts je Trade ueber 0. EUR (10.000 EUR Position je Trade): EUR je Trade ueber 0 UND Untergrenze des "
             "95-%-Bereichs ueber 0. Auf den vorhandenen 180 Tagen getestet, das ist keine Bestaetigung.")
HINWEIS = ("Test v3: H1-Orderblock, Beruehrung der H1-Zone, erster starker M5-Orderblock, Einstieg nach Antest "
           "und Bestaetigung. Maerkte: Gold, Nasdaq 100, DAX (nach Nutzerwahl, nach Sichtung der Vorergebnisse gewaehlt). "
           "Nur Statistik, kein Alarm, kein Telegram. R netto nach gemessenem Spread. "
           "Varianten nur auf diesen Daten, keine Bestaetigung. Keine Handelsempfehlung.")


def to_df(E):
    """Kerzen aus break_retest.fetch (Arrays) als Tabelle wie im Bot."""
    return pd.DataFrame({
        "time": pd.to_datetime(E["t"], unit="s", utc=True),
        "open": E["o"], "high": E["h"], "low": E["l"], "close": E["c"],
    })


def outcome(m5, j, long_, stop, tgt, rr):
    """Ergebnis ab der Einstiegskerze j. Liegen Stop und Ziel in einer Kerze, zaehlt der Stop (wie im LTF-Test)."""
    ec = m5.iloc[j]
    if (ec["low"] <= stop) if long_ else (ec["high"] >= stop):
        return "stop", -1.0
    for q in range(j + 1, len(m5)):
        c = m5.iloc[q]
        if (c["low"] <= stop) if long_ else (c["high"] >= stop):
            return "stop", -1.0
        if (c["high"] >= tgt) if long_ else (c["low"] <= tgt):
            return "ziel", rr
    return "offen", None


def run_market(h1, m5, spread):
    """Trades und Trichter. Der Trichter zaehlt H1-Bloecke, die bis zu der jeweiligen Stufe kamen.
    Kausal: Kein Blockstatus aus spaeteren Kerzen. Gueltigkeit prueft ltf_confirm nur bis zum Einstieg."""
    fun = {"H1-Block mit Regel": 0, "H1-Zone beruehrt": 0, "M5-Block nach Reaktion": 0,
           "Bestaetigung auf M5": 0, "Trade eroeffnet": 0}
    trades = []
    if len(h1) < 61 or len(m5) < 2:
        return trades, fun
    tr = sc.trend_series_ema(h1)
    h1_t = [int(x.timestamp()) for x in h1.time]
    m5_t = [int(x.timestamp()) for x in m5.time]
    blocks_h1 = sc.find_blocks(h1)
    blocks_m5 = sc.find_blocks(m5, loose=True)   # ohne Statusfilter: "ungueltig" wird aus spaeteren Kerzen bestimmt
    for b in blocks_h1:
        k, i = b["k"], b["i"]
        if k != i - 1 or not b["fvg"] or i + 1 >= len(h1) or i + 1 < 60:
            continue
        long_ = b["kind"] == "long"
        zlo, zhi = float(h1["low"].iloc[k]), float(h1["high"].iloc[k])
        if not zhi - zlo > 0:
            continue
        fun["H1-Block mit Regel"] += 1
        # FVG des H1-Blocks ist erst nach Schluss der Folgekerze i+1 bekannt, also startet die Suche danach
        s = next((q for q, t in enumerate(m5_t) if t >= h1_t[i + 1] + 3600), None)
        if s is None:
            continue
        # Reaktion auf H1: nach dem H1-Block beruehrt der Kurs die H1-Zone (Low bei Long, High bei Short)
        touch = next((q for q in range(s, len(m5))
                      if ((m5["low"].iloc[q] <= zhi) if long_ else (m5["high"].iloc[q] >= zlo))), None)
        if touch is None:
            continue
        fun["H1-Zone beruehrt"] += 1
        # Der erste M5-Block gleicher Richtung nach der Beruehrung, der angetestet und bestaetigt wird.
        # Wird ein Block nicht angetestet oder nicht bestaetigt, wird der naechste geprueft.
        # H1-Block ungueltig, sobald ein M5-Schluss die H1-Zone auf der anderen Seite verlaesst
        inv = next((q for q in range(touch, len(m5))
                    if ((m5["close"].iloc[q] < zlo) if long_ else (m5["close"].iloc[q] > zhi))), None)
        stufe = 0
        for mb in blocks_m5:
            if mb["kind"] != b["kind"] or mb["k"] < touch:
                continue
            if inv is not None and mb["k"] >= inv:
                break   # H1-Block ist schon ungueltig
            mlo, mhi = float(mb["lo"]), float(mb["hi"])
            if stufe < 1:
                fun["M5-Block nach Reaktion"] += 1
                stufe = 1
            j = sc.ltf_confirm(m5, mb["i"] + 1, mlo, mhi, long_)
            if j is None:
                continue
            if inv is not None and j >= inv:
                break   # Bestaetigung erst nach Ungueltigkeit des H1-Blocks: kein Trade
            fun["Bestaetigung auf M5"] += 1
            # Der erste bestaetigte Block entscheidet. Kein Trendfilter.
            price = float(m5["close"].iloc[j])
            stop = mlo if long_ else mhi
            risk = abs(price - stop)
            if risk > 0:
                fun["Trade eroeffnet"] += 1
                kosten = spread / risk   # Spread in Risikoeinheiten, wie in break_retest
                var = {}
                for name, rr in VARIANTEN.items():
                    tg = price + rr * risk if long_ else price - rr * risk
                    rv, rr_r = outcome(m5, j, long_, stop, tg, rr)
                    var[name] = {"res": rv, "r": None if rr_r is None else round(rr_r - kosten, 3)}
                tgt = price + RR * risk if long_ else price - RR * risk
                res, r = var["Basis"]["res"], var["Basis"]["r"]
                trades.append({"t": m5_t[j], "kind": b["kind"], "h1_block_t": int(b["t"]),
                               "m5_block_t": int(mb["t"]), "entry": price, "stop": stop, "tgt": tgt,
                               "kosten_R": round(kosten, 3), "res": res, "r": r, "varianten": var})
            break
    trades.sort(key=lambda x: x["t"], reverse=True)
    return trades, fun


def wilson(k, n, z=1.96):
    """Wilson-Konfidenzintervall (95 %) fuer eine Trefferquote, in Prozent."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def boot_ci(xs, n_boot=2000, seed=1):
    """Bootstrap-Konfidenzintervall (95 %) fuer den mittleren R-Wert je Trade. Fester Seed, damit der Lauf reproduzierbar ist."""
    if len(xs) < 2:
        return None
    rnd = random.Random(seed)
    n = len(xs)
    means = sorted(sum(rnd.choice(xs) for _ in range(n)) / n for _ in range(n_boot))
    return [round(means[int(0.025 * n_boot)], 3), round(means[int(0.975 * n_boot) - 1], 3)]


def agg(trades, rr=RR):
    ziele = sum(1 for t in trades if t["res"] == "ziel")
    stops = sum(1 for t in trades if t["res"] == "stop")
    geschlossen = [t for t in trades if t["r"] is not None]
    rs = [t["r"] for t in geschlossen]
    r_netto = sum(rs)
    kosten = sum(t["kosten_R"] for t in geschlossen)   # Spread in R, nur abgeschlossene Trades
    n = len(geschlossen)
    k_je = kosten / n if n else 0.0                      # mittlerer Spread in R je Trade
    return {
        "trades": len(trades), "ziele": ziele, "stops": stops, "offen": len(trades) - ziele - stops,
        "gewinnquote": round(100 * ziele / (ziele + stops), 1) if ziele + stops else None,
        "gewinnquote_ci95": wilson(ziele, ziele + stops),
        # Trefferquote, ab der der Test mit Spread im Plus liegt: p * (RR + 1) = 1 + Spread je Trade
        "breakeven_gewinnquote": round(100 * (1 + k_je) / (1 + rr), 1) if n else None,
        "R": round(r_netto, 2), "kosten_R": round(kosten, 2), "R_brutto": round(r_netto + kosten, 2),
        "R_je_trade": round(r_netto / n, 3) if n else None,
        "R_je_trade_ci95": boot_ci(rs),
        # Sensitivitaet: zusaetzlicher Abzug je Trade (Slippage), kein neues Ergebnis
        "R_mit_zusatz_0_1": round(r_netto - 0.1 * n, 2),
        "R_mit_zusatz_0_2": round(r_netto - 0.2 * n, 2),
    }


def agg_variante(trades, name):
    """Kennzahlen einer Variante aus denselben Einstiegen, nur mit deren Ziel-Ergebnis."""
    return agg([{"res": t["varianten"][name]["res"], "r": t["varianten"][name]["r"],
                 "kosten_R": t["kosten_R"]} for t in trades], VARIANTEN[name])


def besser(s):
    """Vorab festgelegtes Kriterium: Gewinnquote ueber Break-even inkl. Spread, und Untergrenze des R-Werts je Trade ueber 0."""
    if s["gewinnquote"] is None or s["breakeven_gewinnquote"] is None or not s["R_je_trade_ci95"]:
        return False
    return s["gewinnquote"] > s["breakeven_gewinnquote"] and s["R_je_trade_ci95"][0] > 0


def eur_je_trade(trades, name):
    """Euro-Auswertung bei fester Position: je Trade NOTIONAL_EUR, Stop-Abstand in Prozent bestimmt den Euro-Betrag.
    Euro-Ergebnis = R-Ergebnis (netto nach Spread) x Euro-Risiko des Trades."""
    werte = []
    for t in trades:
        vv = t["varianten"][name]
        if vv["r"] is None:
            continue
        risiko_eur = NOTIONAL_EUR * abs(t["entry"] - t["stop"]) / t["entry"]
        werte.append(vv["r"] * risiko_eur)
    n = len(werte)
    return {"trades": n, "eur_netto": round(sum(werte), 2),
            "eur_je_trade": round(sum(werte) / n, 2) if n else None,
            "eur_je_trade_ci95": boot_ci(werte),
            "risiko_eur_median": round(sorted(NOTIONAL_EUR * abs(t["entry"] - t["stop"]) / t["entry"]
                                              for t in trades)[len(trades) // 2], 2) if trades else None}


def besser_eur(s):
    """Vorab festgelegtes Euro-Kriterium: EUR je Trade ueber 0 und Untergrenze des 95-%-Bereichs ueber 0."""
    if s["eur_je_trade"] is None or not s["eur_je_trade_ci95"]:
        return False
    return s["eur_je_trade"] > 0 and s["eur_je_trade_ci95"][0] > 0


def main():
    h = br.login()
    res = {"updated": datetime.fromtimestamp(time.time(), tz=timezone.utc).isoformat(timespec="minutes"),
           "hinweis": HINWEIS, "zeitraum": {"M5_tage": M5_DAYS, "H1_tage": H1_DAYS},
           "maerkte_getestet": [m[1] for m in sc.MARKETS if m[0] in MAERKTE_TEST],
           "maerkte": {}, "errors": []}
    alle = []
    for key, name, cands, dec, step in sc.MARKETS:
        if key not in MAERKTE_TEST:
            continue
        try:
            epic, _ = br.resolve(h, "CFD", cands)
            if epic is None:
                raise RuntimeError("Markt nicht gefunden")
            spread = br.measure_spread(h, epic)
            if not spread or spread <= 0:
                raise RuntimeError("Spread nicht gemessen")
            H1 = to_df(br.fetch(h, epic, "H1", H1_DAYS))
            M5 = to_df(br.fetch(h, epic, "M5", M5_DAYS))
            trades, fun = run_market(H1, M5, spread)
            for t in trades:
                t["markt"] = name
            alle += trades
            m = {"kerzen": {"H1": len(H1), "M5": len(M5)}, "trichter": fun, "statistik": agg(trades)}
        except Exception as e:
            m = {"fehler": f"{type(e).__name__}: {e}"}
            res["errors"].append({"markt": name, "fehler": m["fehler"]})
        res["maerkte"][name] = m
        time.sleep(2)
    seit = time.time() - 60 * 86400
    res["statistik"] = agg(alle)
    res["statistik_vor_60_tagen"] = agg([t for t in alle if t["t"] < seit])
    res["statistik_letzte_60_tage"] = agg([t for t in alle if t["t"] >= seit])
    res["trades"] = sorted(alle, key=lambda x: x["t"], reverse=True)
    res["varianten"] = {n: {"ziel_R": rr, "statistik": agg_variante(alle, n)} for n, rr in VARIANTEN.items()}
    res["entscheidung"] = {n: besser(v["statistik"]) for n, v in res["varianten"].items()}
    maerkte_namen = [m[1] for m in sc.MARKETS if m[0] in MAERKTE_TEST]
    res["euro"] = {n: {"gesamt": eur_je_trade(alle, n),
                       "maerkte": {mn: eur_je_trade([t for t in alle if t["markt"] == mn], n) for mn in maerkte_namen}}
                   for n in VARIANTEN}
    res["entscheidung_eur"] = {n: besser_eur(v["gesamt"]) for n, v in res["euro"].items()}
    res["kriterium"] = KRITERIUM
    br.write(res, OUT)
    print("Trades:", len(alle), "Fehler:", len(res["errors"]))
    return res


if __name__ == "__main__":
    main()
