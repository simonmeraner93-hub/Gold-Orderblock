"""Video-Strategie (Heikin-Ashi-Farbwechsel + 200er EMA, Ziel 2R) - Backtest.

Getrennt von ha_backtest.py. Importiert aus ha_backtest nur Abruf, Heikin-Ashi, ATR, EMA und Wilson.
Schreibt nur video_backtest.json und video_backtest.txt in das Arbeitsverzeichnis.
Committet nichts, aendert keinen Live-Bot.

Abruf wie bisher (Capital.com Demo; Secrets CAPITAL_API_KEY, CAPITAL_IDENTIFIER, CAPITAL_PASSWORD).
Offline-Pruefung ohne Login: --offline PFAD (Format wie docs/data.json).

REGELN (Long; Short spiegelbildlich). Farben wie im Video: gruen = weiss, rot = blau.
  Heikin-Ashi aus echten Kerzen (wie ha_backtest.py).
  Signal Long : Kerze k gruen, Kerze k-1 rot, und Schlusskurs c[k] ueber EMA200[k].
  Signal Short: Kerze k rot, Kerze k-1 gruen, und Schlusskurs c[k] unter EMA200[k].
  EMA200 auf echten Schlusskursen desselben Zeitrahmens. Die ersten 200 Kerzen werden nicht gehandelt.
  Einstieg: Schlusskurs der Signalkerze k (echter Kurs).
  Stop (Long): tiefstes Tief der zusammenhaengenden roten HA-Kerzen direkt vor k (die Gegenbewegung).
               Short: hoechstes Hoch der gruenen HA-Kerzen vor k. Ohne Puffer.
               Gibt es keine Gegenbewegung vor k, wird kein Trade gemacht.
  Ziel:  Einstieg +/- R x Risiko. Im Video R = 2 (2:1). Zusaetzlich getestet: R = 1 (1:1), 1,5 und 3.
         Der Sprecher nennt 1:1,5 und 3:1 als Ideen zum Testen; 1:1 kommt auf Wunsch dazu.
  Ausstieg: erster Treffer von Stop oder Ziel. Trifft eine Kerze beide, zaehlt der Stop (Verlust).
  Zeitlimit: 24 H1-, 96 M15- bzw. 288 M5-Kerzen (je 1 Tag), dann zum Schlusskurs.
  Unser Standardfilter (NICHT im Video): Stop-Abstand hoechstens 3 x ATR(14), sonst kein Trade.
  Ein Trade gleichzeitig je Markt, Zeitrahmen und R.
  Zeitrahmen: H1 (wie im Video), M15 (aus M5 gebildet, nur vollstaendige 3er-Gruppen), M5.
  Nicht enthalten: STC-Indikator (die Regel dazu ist im Video nicht eindeutig gefunden),
                   Breakeven-Stop, Spread und Gebuehren.

ZUFALLSVERGLEICH
  Gleiche Anzahl Kandidaten wie die echten Signale, zufaellige Kerze und Richtung (ohne EMA- und
  Farbbedingung). Gleiche Stop-, Ziel-, Zeit- und Filterregeln. Stop ist die Gegenbewegung vor der Kerze,
  Trades ohne Gegenbewegung entfallen.

AUSWERTUNG
  Trefferquote mit 95%-Bereich (Wilson), Ø R, Entwicklung (erste 2/3) und Kontrolle (letztes Drittel),
  Long/Short, Kosten-Grenze in Preispunkten (Ø R / Mittel von 1/Risiko), Zufallsvergleich
  (Median der Zufalls-Ø-R und Anteil der Laeufe mit Ø R mindestens so gut wie das echte Ergebnis).
"""
import os
import sys
import json
import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ha_backtest as hb  # noqa: E402

RS = (1.0, 1.5, 2.0, 3.0)
ZEITRAHMEN = ("H1", "M15", "M5")
TS = {"H1": 24, "M15": 96, "M5": 288}
EMA_N = 200
WARM = 200
OUT_JSON = "video_backtest.json"
OUT_TXT = "video_backtest.txt"


def m15_aus_m5(F5):
    """M15-Kerzen aus M5-Kerzen. Nur Gruppen mit genau 3 Kerzen, die bei einer Viertelstunde beginnen."""
    t = F5["t"]
    df = pd.DataFrame({"g": t // 900, "t": t, "o": F5["o"], "h": F5["h"], "l": F5["l"], "c": F5["c"]})
    agg = df.groupby("g").agg(t=("t", "first"), o=("o", "first"), h=("h", "max"), l=("l", "min"),
                              c=("c", "last"), n=("t", "size"))
    agg = agg[(agg["n"] == 3) & (agg["t"] % 900 == 0)]
    return {"t": agg["t"].to_numpy(np.int64), "o": agg["o"].to_numpy(float), "h": agg["h"].to_numpy(float),
            "l": agg["l"].to_numpy(float), "c": agg["c"].to_numpy(float)}


def vorbereiten(F):
    o, h, l, c = F["o"], F["h"], F["l"], F["c"]
    ho, hh, hl, hc = hb.heikin_ashi(o, h, l, c)
    return {"h": h, "l": l, "c": c, "ho": ho, "hc": hc,
            "gruen": hc > ho, "rot": hc < ho,
            "at": hb.atr(h, l, c), "ema": hb.ema(c, EMA_N)}


def signale(P):
    n = len(P["c"])
    out = []
    for k in range(WARM, n - 1):
        if P["gruen"][k] and P["rot"][k - 1] and P["c"][k] > P["ema"][k]:
            out.append((k, 1))
        elif P["rot"][k] and P["gruen"][k - 1] and P["c"][k] < P["ema"][k]:
            out.append((k, -1))
    return out


def gegenbewegung(P, k, sign):
    """(erster, letzter) Index der zusammenhaengenden Gegenfarben-Kerzen direkt vor k, oder None."""
    gegen = P["rot"] if sign == 1 else P["gruen"]
    j = k - 1
    while j >= 0 and gegen[j]:
        j -= 1
    if j + 1 > k - 1:
        return None
    return j + 1, k - 1


def trades(P, kand, tf, R):
    """kand: Liste (k, richtung), nach k sortiert. Gibt die ausgefuehrten Trades zurueck."""
    n = len(P["c"])
    ts = TS[tf]
    out = []
    busy = -1
    for k, sign in kand:
        if k <= busy or k >= n - 1:
            continue
        lage = gegenbewegung(P, k, sign)
        if lage is None:
            continue
        a, b = lage
        entry = P["c"][k]
        if sign == 1:
            stop = np.min(P["l"][a:b + 1])
            risiko = entry - stop
        else:
            stop = np.max(P["h"][a:b + 1])
            risiko = stop - entry
        if not (risiko > 0) or not np.isfinite(P["at"][k]) or risiko > hb.MAX_RISK_ATR * P["at"][k]:
            continue
        end = min(n - 1, k + ts)
        fut = slice(k + 1, end + 1)
        tgt = entry + sign * R * risiko
        if sign == 1:
            tr_s = np.nonzero(P["l"][fut] <= stop)[0]
            tr_t = np.nonzero(P["h"][fut] >= tgt)[0]
        else:
            tr_s = np.nonzero(P["h"][fut] >= stop)[0]
            tr_t = np.nonzero(P["l"][fut] <= tgt)[0]
        j_s = k + 1 + int(tr_s[0]) if tr_s.size else None
        j_t = k + 1 + int(tr_t[0]) if tr_t.size else None
        if j_s is not None and (j_t is None or j_s <= j_t):
            j, r = j_s, -1.0
        elif j_t is not None:
            j, r = j_t, float(R)
        else:
            j, r = end, sign * (P["c"][end] - entry) / risiko
        out.append({"k": int(k), "j": int(j), "sign": int(sign), "R": float(r), "risk": float(risiko)})
        busy = j
    return out


def auswerten(tr, cut):
    alle = hb.zusammen(tr)
    entw = hb.zusammen([t for t in tr if t["k"] < cut])
    kontr = hb.zusammen([t for t in tr if t["k"] >= cut])
    lang = hb.zusammen([t for t in tr if t["sign"] == 1])
    kurz = hb.zusammen([t for t in tr if t["sign"] == -1])
    return {"gesamt": alle, "entwicklung": entw, "kontrolle": kontr, "lang": lang, "kurz": kurz}


def zufall(P, anzahl, tf, R, rng):
    """Zufaellige Kandidaten (Kerze, Richtung), gleiche Regeln wie beim echten Test."""
    n = len(P["c"])
    ks = rng.integers(WARM, n - 1, size=anzahl)
    rs = rng.choice([1, -1], size=anzahl)
    kand = sorted(zip(ks.tolist(), rs.tolist()))
    tr = trades(P, kand, tf, R)
    if not tr:
        return None
    return float(np.mean([t["R"] for t in tr]))


def markt_auswerten(F, tf, rng):
    P = vorbereiten(F)
    kand = signale(P)
    n = len(P["c"])
    cut = WARM + int((n - WARM) * 2 / 3)
    ergebnis = {}
    for R in RS:
        tr = trades(P, kand, tf, R)
        echt = auswerten(tr, cut)
        zufalls_r = []
        for _ in range(hb.ZUFALL_RUNS):
            m = zufall(P, len(kand), tf, R, rng)
            if m is not None:
                zufalls_r.append(m)
        zr = np.array(zufalls_r) if zufalls_r else np.array([])
        echt["signale"] = len(kand)
        echt["zufall"] = {
            "runs": int(zr.size),
            "median_avgR": float(np.median(zr)) if zr.size else None,
            "anteil_besser_gleich": float(np.mean(zr >= echt["gesamt"]["avgR"])) if zr.size and echt["gesamt"]["n"] else None,
        }
        ergebnis[f"R{R:g}"] = echt
    return ergebnis


def analyse(daten):
    rng = np.random.default_rng(hb.ZUFALL_SEED)
    out = {}
    for key, name, _ in hb.MARKTE:
        if key not in daten:
            continue
        out[key] = {"name": name, "zeitrahmen": {}}
        for tf in ZEITRAHMEN:
            F = daten[key].get(tf)
            if F is None or len(F["c"]) <= WARM + 10:
                continue
            out[key]["zeitrahmen"][tf] = markt_auswerten(F, tf, rng)
    return out


def de(x, nd=2, vorz=False):
    if x is None:
        return "–"
    s = f"{x:+.{nd}f}" if vorz else f"{x:.{nd}f}"
    return s.replace("-", "−").replace(".", ",")


def pct(x):
    return "–" if x is None else f"{x * 100:.1f} %".replace(".", ",")


def bericht(ergebnis, zeitraum):
    zeilen = ["Video-Strategie: Heikin-Ashi-Farbwechsel + EMA200, Ziel R", ""]
    zeilen.append("Regeln: Einstieg am Schluss der Farbwechsel-Kerze, Richtung nach EMA200, Stop an der Gegenbewegung, Ziel R, Zeitlimit 1 Tag. Filter: Stop hoechstens 3x ATR. Ohne Spread und Gebuehren.")
    if zeitraum:
        zeilen.append(f"Zeitraum: {zeitraum}")
    zeilen.append("")
    if not any(m["zeitrahmen"] for m in ergebnis.values()):
        zeilen.append(f"Zu wenige Kerzen: je Zeitrahmen mindestens {WARM + 11} noetig (EMA200-Vorlauf).")
        zeilen.append("")
    for key, m in ergebnis.items():
        for tf, rs in m["zeitrahmen"].items():
            zeilen.append(f"== {m['name']} · {tf} ==")
            for rk, e in rs.items():
                g = e["gesamt"]
                if g["n"] == 0:
                    zeilen.append(f"  {rk}: keine Trades")
                    continue
                lo, hi = g["ci"]
                z = e["zufall"]
                zeilen.append(
                    f"  {rk}: n={g['n']}, Gewinner {pct(g['trefferquote'])} ({pct(lo)}–{pct(hi)}), "
                    f"Ø R {de(g['avgR'], 2, True)}, Entw {de(e['entwicklung'].get('avgR'), 2, True)}, "
                    f"Kontr {de(e['kontrolle'].get('avgR'), 2, True)}, "
                    f"Long {de(e['lang'].get('avgR'), 2, True)}, Short {de(e['kurz'].get('avgR'), 2, True)}, "
                    f"Kosten-Grenze {de(g['grenze_punkte'])} Punkte"
                )
                zeilen.append(
                    f"      Zufall: Median Ø R {de(z['median_avgR'], 2, True)}, "
                    f"Anteil Laeufe gleich gut oder besser {pct(z['anteil_besser_gleich'])}"
                )
            zeilen.append("")
    zeilen.append("Keine Handelsempfehlung. Ergebnisse sind Regel-Auswertung auf historischen Demo-Daten.")
    return "\n".join(zeilen) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", default=None, help="Pfad zu einer Datei im Format docs/data.json")
    args = ap.parse_args()

    if args.offline:
        daten = hb.load_offline(args.offline)
        for key in daten:
            if "M5" in daten[key] and "M15" not in daten[key]:
                daten[key]["M15"] = m15_aus_m5(daten[key]["M5"])
    else:
        h = hb.login()
        daten = {}
        for key, name, cands in hb.MARKTE:
            epic = hb.resolve(h, cands)
            if epic is None:
                print(f"Markt nicht gefunden: {name}", file=sys.stderr)
                continue
            m5 = hb.fetch(h, epic, "M5", hb.TAGE["M5"])
            h1 = hb.fetch(h, epic, "H1", hb.TAGE["H1"])
            daten[key] = {"H1": h1, "M5": m5, "M15": m15_aus_m5(m5)}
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
        json.dump({"zeitraum": zeitraum, "regeln": {"ema": EMA_N, "rs": list(RS), "zeitlimit": TS,
                                                       "max_risiko_atr": hb.MAX_RISK_ATR},
                   "ergebnis": ergebnis}, f, ensure_ascii=False, indent=1, default=float)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("```\n" + txt + "```\n")


if __name__ == "__main__":
    main()
