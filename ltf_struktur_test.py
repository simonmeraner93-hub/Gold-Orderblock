"""LTF-Strukturtest, nur Gold, Ziel 1:1. Nur Statistik, kein Alarm, kein Telegram.

Regel (vorab festgelegt):
1. H1-Orderblock mit FVG, wie im ersten LTF-Test.
2. Strukturbruch Pflicht: Der Impuls aus dem Block (Kerze k bis k+2) bricht das Hoch der 20 H1-Kerzen
   vor dem Block (Long) bzw. das Tief (Short). Ohne Bruch kein Trade.
3. Beruehrung der H1-Zone, danach der erste starke M5-Block gleicher Richtung, Antest und Bestaetigung.
   Der M5-Block muss NICHT in der H1-Zone liegen. Kein Trendfilter, kein Sweep-Filter.
4. Stop an der Kante des M5-Blocks, Ziel 1:1. R netto nach gemessenem Spread.
5. Nur H1-Bloecke, die innerhalb des M5-Fensters entstanden sind. Das korrigiert einen Fehler
   aus v2/v3: Blocks vor dem Fenster wurden ohne vollstaendige Vorgeschichte bewertet.
"""
import os
import sys
import time
from datetime import datetime, timezone

os.environ.setdefault("TELEGRAM_BOT_TOKEN", "nicht-benutzt")
os.environ.setdefault("TELEGRAM_CHAT_ID", "nicht-benutzt")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import signal_check as sc  # noqa: E402
import break_retest as br  # noqa: E402
from ltf_ob_test_v3 import to_df, outcome, agg, besser, eur_je_trade, besser_eur, NOTIONAL_EUR  # noqa: E402

OUT = os.path.join(ROOT, "docs", "ltf_struktur_test.json")
M5_DAYS = 180
H1_DAYS = 540
RR = 1.0                 # 1:1, wie du traedest
STRUKT_N = 20            # Kerzen vor dem Block, deren Hoch bzw. Tief der Impuls brechen muss
KRITERIUM = ("Vorab festgelegt (Gold, 1:1): Strukturbruch vor dem Block Pflicht, kein Sweep-Filter, "
             "M5-Block nicht in der H1-Zone noetig. R: Gewinnquote ueber Break-even inkl. Spread UND Untergrenze "
             "des R-Werts je Trade ueber 0. EUR (10.000 EUR je Trade): EUR je Trade ueber 0 UND Untergrenze "
             "des 95-%-Bereichs ueber 0. Auf den vorhandenen 180 Tagen getestet, das ist keine Bestaetigung.")
HINWEIS = ("Strukturtest v4: Gold, Ziel 1:1. H1-Orderblock mit FVG, Strukturbruch vor dem Block, Beruehrung der "
           "H1-Zone, erster starker M5-Block, Antest und Bestaetigung. Nur Statistik, kein Alarm, kein Telegram. "
           "Keine Handelsempfehlung.")


def run_market(h1, m5, spread):
    fun = {"H1-Block mit Regel": 0, "H1-Block vor Fenster (ausgeschlossen)": 0, "Strukturbruch": 0,
           "H1-Zone beruehrt": 0, "M5-Block nach Reaktion": 0, "Bestaetigung auf M5": 0, "Trade eroeffnet": 0}
    trades = []
    if len(h1) < 61 or len(m5) < 2:
        return trades, fun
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
        if h1_t[k] < m5_t[0]:
            fun["H1-Block vor Fenster (ausgeschlossen)"] += 1
            continue
        # Strukturbruch: Der Impuls (Kerzen k bis k+2) bricht das Hoch bzw. Tief der 20 Kerzen vor dem Block
        vorher = h1.iloc[k - STRUKT_N:k]
        if long_:
            bruch = h1["high"].iloc[k:i + 2].max() > vorher["high"].max()
        else:
            bruch = h1["low"].iloc[k:i + 2].min() < vorher["low"].min()
        if not bruch:
            continue
        fun["Strukturbruch"] += 1
        s = next((q for q, t in enumerate(m5_t) if t >= h1_t[i + 1] + 3600), None)
        if s is None:
            continue
        touch = next((q for q in range(s, len(m5))
                      if ((m5["low"].iloc[q] <= zhi) if long_ else (m5["high"].iloc[q] >= zlo))), None)
        if touch is None:
            continue
        fun["H1-Zone beruehrt"] += 1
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
                break   # Bestaetigung erst nach Ungueltigkeit: kein Trade
            fun["Bestaetigung auf M5"] += 1
            price = float(m5["close"].iloc[j])
            stop = mlo if long_ else mhi
            risk = abs(price - stop)
            if risk > 0:
                fun["Trade eroeffnet"] += 1
                kosten = spread / risk
                tg = price + RR * risk if long_ else price - RR * risk
                rv, rr_r = outcome(m5, j, long_, stop, tg, RR)
                r = None if rr_r is None else round(rr_r - kosten, 3)
                var = {"A": {"res": rv, "r": r}}   # Name "A" = 1:1, so heissen die Auswertungsfunktionen
                trades.append({"t": m5_t[j], "kind": b["kind"], "h1_block_t": int(b["t"]),
                               "m5_block_t": int(mb["t"]), "entry": price, "stop": stop, "tgt": tg,
                               "kosten_R": round(kosten, 3), "res": rv, "r": r, "varianten": var})
            break
    trades.sort(key=lambda x: x["t"], reverse=True)
    return trades, fun


def main():
    h = br.login()
    res = {"updated": datetime.fromtimestamp(time.time(), tz=timezone.utc).isoformat(timespec="minutes"),
           "hinweis": HINWEIS, "kriterium": KRITERIUM,
           "zeitraum": {"M5_tage": M5_DAYS, "H1_tage": H1_DAYS}, "errors": []}
    alle = []
    m = {}
    try:
        epic, _ = br.resolve(h, "CFD", ["GOLD"])
        if epic is None:
            raise RuntimeError("Gold nicht gefunden")
        spread = br.measure_spread(h, epic)
        if not spread or spread <= 0:
            raise RuntimeError("Spread nicht gemessen")
        H1 = to_df(br.fetch(h, epic, "H1", H1_DAYS))
        M5 = to_df(br.fetch(h, epic, "M5", M5_DAYS))
        alle, fun = run_market(H1, M5, spread)
        for t in alle:
            t["markt"] = "Gold"
        m = {"kerzen": {"H1": len(H1), "M5": len(M5)}, "trichter": fun}
    except Exception as e:
        m = {"fehler": f"{type(e).__name__}: {e}"}
        res["errors"].append({"markt": "Gold", "fehler": m["fehler"]})
    res["maerkte"] = {"Gold": m}
    seit = time.time() - 60 * 86400
    res["trades_pro_woche"] = round(len(alle) / (M5_DAYS / 7), 2)
    res["statistik"] = agg(alle, rr=RR)
    res["statistik_letzte_60_tage"] = agg([t for t in alle if t["t"] >= seit], rr=RR)
    res["entscheidung"] = besser(res["statistik"])
    res["euro"] = eur_je_trade(alle, "A")
    res["entscheidung_eur"] = besser_eur(res["euro"])
    res["trades"] = alle
    br.write(res, OUT)
    print("Trades:", len(alle), "Fehler:", len(res["errors"]))
    return res


if __name__ == "__main__":
    main()
