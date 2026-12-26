"""Offline-Pruefung fuer fvg_strategie.py (ohne Login, ohne Netz).

Aufruf: python -I fvg_strategie_test.py   (aus dem Projektordner)
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fvg_strategie as F  # noqa: E402

ok_n = 0


def check(cond, name):
    global ok_n
    if not cond:
        raise AssertionError("FEHLER: " + name)
    ok_n += 1
    print("ok  ", name)


def kerzen(rows):
    """rows: Liste (o, h, l, c). Zeitstempel im Stundenraster, Abstand 3600 s."""
    arr = np.array(rows, dtype=float)
    t = np.arange(len(rows), dtype=np.int64) * 3600 + 1_700_000_000 // 3600 * 3600
    return {"t": t, "o": arr[:, 0], "h": arr[:, 1], "l": arr[:, 2], "c": arr[:, 3]}


# Bullische Luecke: Kerze 0 Hoch 10, Kerze 2 Tief 12 -> Luecke 10..12 (bekannt nach Kerze 2).
# Kerze 3 tippt die Luecke an und schliesst darueber -> respektiert, Trend +1 ab Kerze 3.
BASIS = [
    (8, 10, 7, 9),
    (9, 16, 9, 15),
    (15, 18, 12, 17),
    (13, 14, 11, 13.5),
    (13.5, 15, 13, 14.5),
]

H = kerzen(BASIS)
tr = F.trend_gaps(H)
check(list(tr[:3]) == [0, 0, 0], "Trend vor der Reaktion ist neutral")
check(tr[3] == 1 and tr[4] == 1, "respektierte bullische Luecke ergibt Trend +1 ab Schluss der Reaktionskerze")

# Gespiegelt (Short-Sicht): dieselbe Luecke nach unten -> Trend -1
M = {"t": H["t"], "o": -H["o"], "h": -H["l"], "l": -H["h"], "c": -H["c"]}
check(F.trend_gaps(M)[3] == -1, "gespiegelt ergibt Trend -1 (Richtung ist symmetrisch)")

# Luecke, die vorher unter die Unterkante schliesst: nicht respektiert
bruch = BASIS[:3] + [(12, 12.5, 9, 9.5)] + [(9.5, 11, 9, 10.5)]
check(not np.any(F.trend_gaps(kerzen(bruch)) == 1), "gebrochene Luecke (Schluss unter Unterkante) ergibt keinen Trend")

# Keine Luecke
flach = [(10, 10.5, 9.5, 10)] * 8
check(not np.any(F.trend_gaps(kerzen(flach))), "ohne Luecke bleibt der Trend neutral")

# EMA-Vergleich bleibt erreichbar
F.TREND = "ema"
check(len(F.trend_arr(H)) == len(H["c"]), "trend_arr mit TREND=ema liefert Array gleicher Laenge")
F.TREND = "gaps"
check(np.array_equal(F.trend_arr(H), F.trend_gaps(H)), "Standard ist die Luecken-Regel")

# naechstes Hoch: bestaetigt, mindestens 1R ueber dem Einstieg, im Suchfenster
h = np.full(40, 100.0)
h[5], h[10], h[20] = 103.0, 108.0, 112.0
sw = np.array([5, 10, 20])
entry, sl = 100.0, 95.0                      # R = 5, Mindestziel 105
check(F.ziel_hoch(h, sw, 25, entry, sl, 30) == 108.0, "naechstes Hoch: niedrigstes Hoch ueber 1R")
check(F.ziel_hoch(h, sw, 25, entry, sl, 10) == 112.0, "naechstes Hoch: Suchfenster begrenzt die Suche")
check(F.ziel_hoch(h, sw, 11, entry, sl, 30) is None, "naechstes Hoch: Hoch muss bestaetigt sein (q <= k-2)")

# Festes Ziel: Ziel vor Stop, Stop vor Ziel in derselben Kerze, Zeitende
M2 = {"t": np.arange(4, dtype=np.int64),
      "o": np.full(4, 100.0), "h": np.array([100.5, 111, 100.5, 100.5]),
      "l": np.array([99.5, 99, 99.5, 99.5]), "c": np.array([100, 100, 100, 100])}
r, m = F.sim_ziel(M2, 0, 100.0, 95.0, 110.0, ts=4)
check(r == 2.0 and m == 1, "festes Ziel 110 bei R=5 ergibt +2R")
M3 = {"t": M2["t"], "o": M2["o"], "h": np.array([100.5, 111, 100.5, 100.5]),
      "l": np.array([99.5, 94, 99.5, 99.5]), "c": M2["c"]}
r, _ = F.sim_ziel(M3, 0, 100.0, 95.0, 110.0, ts=4)
check(r == -1.0, "Stop und Ziel in derselben Kerze: Verlust")
r, _ = F.sim_ziel(M2, 0, 100.0, 95.0, 120.0, ts=2)
check(r == 0.0, "Zeitende ohne Treffer: Schlusskurs in R (0R)")

# Lauf ohne Netz mit synthetischen Daten, beide Trendvarianten
rng = np.random.default_rng(7)
n5 = 4000
steps = rng.normal(0, 0.6, n5).cumsum() + 3500
o5 = np.concatenate([[steps[0]], steps[:-1]])
spanne = np.abs(rng.normal(0, 0.8, n5)) + 0.2
h5 = np.maximum(o5, steps) + spanne / 2
l5 = np.minimum(o5, steps) - spanne / 2
t5 = 1_764_547_200 + np.arange(n5, dtype=np.int64) * 300        # auf 5-Minuten-Raster
M5 = {"t": t5, "o": o5, "h": h5, "l": l5, "c": steps}
H1 = F.agg(M5, 3600, 12)
n1 = n5 * 5
p1 = rng.normal(0, 0.15, n1).cumsum() + 3500
o1 = np.concatenate([[p1[0]], p1[:-1]])
sp1 = np.abs(rng.normal(0, 0.2, n1)) + 0.05
M1 = {"t": 1_764_547_200 + np.arange(n1, dtype=np.int64) * 60,
      "o": o1, "h": np.maximum(o1, p1) + sp1 / 2, "l": np.minimum(o1, p1) - sp1 / 2, "c": p1}


def als_json(M5, H1, M1):
    def kz(A, tf):
        return {"candles": [{"t": int(A["t"][i]), "o": float(A["o"][i]), "h": float(A["h"][i]),
                             "l": float(A["l"][i]), "c": float(A["c"][i])} for i in range(len(A["t"]))]}
    return {"markets": [{"key": "gold", "name": "Gold", "frames": {
        "M5": kz(M5, "M5"), "H1": kz(H1, "H1"), "M1": kz(M1, "M1")}}]}


with tempfile.TemporaryDirectory() as d:
    pfad = os.path.join(d, "daten.json")
    json.dump(als_json(M5, H1, M1), open(pfad, "w"))
    for trend in ("gaps", "ema"):
        out = os.path.join(d, f"fvg_{trend}.json")
        import subprocess
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fvg_strategie.py"),
                        "--offline", pfad, "--out", out, "--trend", trend], check=True, capture_output=True)
        res = json.load(open(out, encoding="utf-8"))
        check(res["parameter"]["trend"] == trend, f"Lauf mit --trend {trend}: Parameter gespeichert")
        mk = res["maerkte"][0]
        for zone in ("H1", "4H"):
            v = mk["zonen"][zone]["varianten"]
            check(set(v) == {"1", "2", "3", "teil", "hoch"}, f"{zone}: Varianten inkl. 'hoch' ({trend})")
            for k in v:
                check("gesamt" in v[k] and "letztes_drittel" in v[k] and "sitzung" in v[k],
                      f"{zone} {k}: Auswertungsfelder vorhanden ({trend})")
        check(mk["einstieg_1m"] is not None, f"1M-Variante wird berechnet, wenn 1M-Daten da sind ({trend})")
        check("hoch" in mk["einstieg_1m"]["varianten"], f"1M-Variante enthaelt 'hoch' ({trend})")
        check(any(x["ergebnis"]["hoch"] == "kein_ziel" or isinstance(x["ergebnis"]["hoch"], (int, float))
                  for x in mk["zonen"]["H1"]["setups"]) or not mk["zonen"]["H1"]["setups"],
              f"H1-Setups: 'hoch' ist Zahl oder 'kein_ziel' ({trend})")

print(f"\nALLE {ok_n} PRUEFUNGEN BESTANDEN")
