"""Offline-Pruefung fuer video_backtest.py (ohne Netz, ohne API).

Aufruf:  python3 -I video_backtest_test.py     (im selben Ordner wie video_backtest.py)
"""
import os
import sys
import json
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import video_backtest as V  # noqa: E402
import ha_backtest as hb  # noqa: E402

FEHLER = []
ANZAHL = [0]


def check(name, bedingung, info=""):
    ANZAHL[0] += 1
    if not bedingung:
        FEHLER.append(f"{name} {info}")
        print("FEHLER:", name, info)


def nah(a, b, tol=1e-9):
    return abs(a - b) <= tol


def P_leer(n=400, preis=100.0, ema=90.0, at=1.0):
    """Flache Reihe: kein Signal, Stop- und Ziel-Tests setzen einzelne Werte."""
    return {
        "h": np.full(n, preis + 0.5), "l": np.full(n, preis - 0.5), "c": np.full(n, preis),
        "ho": np.full(n, preis), "hc": np.full(n, preis),
        "gruen": np.zeros(n, dtype=bool), "rot": np.zeros(n, dtype=bool),
        "at": np.full(n, at), "ema": np.full(n, ema),
    }


def lang_signal(P, k, sign=1):
    """Setzt Long (sign=1) oder Short (sign=-1) Farbwechsel-Signal an Kerze k, 3 Gegenkerzen davor."""
    if sign == 1:
        P["rot"][k - 3:k] = True
        P["gruen"][k] = True
    else:
        P["gruen"][k - 3:k] = True
        P["rot"][k] = True


# ---------- M15 aus M5 ----------
t0 = 900 * 1000
F5 = {"t": np.arange(t0, t0 + 300 * 9, 300, dtype=np.int64),
      "o": np.arange(9, dtype=float) + 10, "h": np.arange(9, dtype=float) + 11,
      "l": np.arange(9, dtype=float) + 9, "c": np.arange(9, dtype=float) + 10.5}
M15 = V.m15_aus_m5(F5)
check("m15 anzahl", len(M15["t"]) == 3, str(len(M15["t"])))
check("m15 open erste Gruppe", nah(M15["o"][0], 10.0))
check("m15 high erste Gruppe (max aus 3 Kerzen)", nah(M15["h"][0], 13.0))
check("m15 low erste Gruppe (min aus 3 Kerzen)", nah(M15["l"][0], 9.0))
check("m15 close erste Gruppe (letzte Kerze)", nah(M15["c"][0], 12.5))
F5b = {"t": np.array([t0, t0 + 300, t0 + 600, t0 + 900, t0 + 1200], dtype=np.int64),
       "o": np.ones(5), "h": np.ones(5), "l": np.ones(5), "c": np.ones(5)}
check("m15 unvollstaendige Gruppe fehlt", len(V.m15_aus_m5(F5b)["t"]) == 1, str(len(V.m15_aus_m5(F5b)["t"])))
F5c = {"t": np.array([t0 + 300, t0 + 600, t0 + 900], dtype=np.int64),
       "o": np.ones(3), "h": np.ones(3), "l": np.ones(3), "c": np.ones(3)}
check("m15 nicht ausgerichtet fehlt", len(V.m15_aus_m5(F5c)["t"]) == 0)

# ---------- Signal ----------
P = P_leer()
lang_signal(P, 250, 1)
kand = V.signale(P)
check("signal long erkannt", (250, 1) in kand, str(kand))

P = P_leer(ema=110.0)
lang_signal(P, 250, -1)
kand = V.signale(P)
check("signal short erkannt", (250, -1) in kand, str(kand))

P = P_leer()
lang_signal(P, 250, 1)
P["c"][250] = 85.0   # Schluss unter EMA 90
kand = V.signale(P)
check("kein long-Signal unter EMA200", (250, 1) not in kand, str(kand))

P = P_leer()
lang_signal(P, 150, 1)
check("kein Signal vor Warm-up (200)", all(k >= V.WARM for k, _ in V.signale(P)))

P = P_leer()
lang_signal(P, 250, 1)
P["gruen"][249] = True  # Kerze davor ist nicht rot: kein Farbwechsel
P["rot"][249] = False
check("kein Signal ohne Farbwechsel", (250, 1) not in V.signale(P))

# ---------- Gegenbewegung ----------
P = P_leer()
lang_signal(P, 250, 1)
check("gegenbewegung long = rote Serie vor k", V.gegenbewegung(P, 250, 1) == (247, 249))
P["rot"][249] = False
check("keine Gegenbewegung wenn letzte Kerze nicht rot", V.gegenbewegung(P, 250, 1) is None)

# ---------- Trade-Ergebnisse (Long) ----------
P = P_leer()
lang_signal(P, 250, 1)
P["l"][247:250] = [97.0, 98.0, 99.0]   # Tief der Gegenbewegung = 97
P["c"][250] = 100.0                    # Einstieg 100, Risiko 3, Ziel bei R=2 = 106
kand = [(250, 1)]

P["h"][252] = 106.5                    # Ziel erreicht in Kerze 252
tr = V.trades(P, kand, "H1", 2.0)
check("long gewinnt bei 2R", len(tr) == 1 and tr[0]["R"] == 2.0 and tr[0]["j"] == 252, str(tr))
check("stop = tiefstes Tief der Gegenbewegung", len(tr) == 1 and nah(tr[0]["risk"], 3.0))

P2 = P_leer(); lang_signal(P2, 250, 1)
P2["l"][247:250] = [97.0, 98.0, 99.0]; P2["c"][250] = 100.0
P2["h"][252] = 106.5; P2["l"][252] = 96.0   # Stop und Ziel in Kerze 252: Verlust
tr = V.trades(P2, kand, "H1", 2.0)
check("gleiche Kerze Stop und Ziel = Verlust", len(tr) == 1 and tr[0]["R"] == -1.0, str(tr))

P3 = P_leer(); lang_signal(P3, 250, 1)
P3["l"][247:250] = [97.0, 98.0, 99.0]; P3["c"][250] = 100.0
P3["l"][253] = 96.5                      # Stop in Kerze 253
tr = V.trades(P3, kand, "H1", 2.0)
check("stop getroffen = -1R", len(tr) == 1 and tr[0]["R"] == -1.0 and tr[0]["j"] == 253, str(tr))

P4 = P_leer(); lang_signal(P4, 250, 1)
P4["l"][247:250] = [97.0, 98.0, 99.0]; P4["c"][250] = 100.0
end = 250 + V.TS["H1"]
P4["c"][end] = 101.0                     # Zeitlimit: Schluss bei 101, Risiko 3 -> +1/3 R
tr = V.trades(P4, kand, "H1", 2.0)
check("zeitlimit zum Schluss", len(tr) == 1 and nah(tr[0]["R"], 1.0 / 3.0) and tr[0]["j"] == end, str(tr))

P5 = P_leer(); lang_signal(P5, 250, 1)
P5["l"][247:250] = [97.0, 98.0, 99.0]; P5["c"][250] = 100.0
P5["h"][252] = 106.5
tr = V.trades(P5, [(250, 1), (251, 1)], "H1", 2.0)
check("zweites Signal waehrend Trade blockiert", len(tr) == 1, str(tr))

P6 = P_leer(); lang_signal(P6, 250, 1)
P6["l"][247:250] = [97.0, 98.0, 99.0]; P6["c"][250] = 100.0
P6["at"][250] = 0.9                       # Risiko 3 > 3 x ATR 0,9 = 2,7 -> ausgelassen
tr = V.trades(P6, kand, "H1", 2.0)
check("ATR-Filter laesst grossen Stop aus", tr == [], str(tr))

P7 = P_leer(); lang_signal(P7, 250, 1)
P7["rot"][247:250] = False                # keine Gegenbewegung
check("ohne Gegenbewegung kein Trade", V.trades(P7, kand, "H1", 2.0) == [])

P8 = P_leer(); lang_signal(P8, 250, 1)
P8["l"][247:250] = [97.0, 98.0, 99.0]; P8["c"][250] = 100.0
P8["h"][251] = 104.0                      # 1,5R = 104,5 erreicht, 2R nicht
P8["h"][252] = 104.6
tr15 = V.trades(P8, kand, "H1", 1.5)
check("R=1,5 Ziel bei 104,5", len(tr15) == 1 and tr15[0]["R"] == 1.5, str(tr15))

P9 = P_leer(); lang_signal(P9, 250, 1)
P9["l"][247:250] = [97.0, 98.0, 99.0]; P9["c"][250] = 100.0
P9["h"][251] = 103.2                      # 1R = 103 (Risiko 3) erreicht in Kerze 251
tr1 = V.trades(P9, kand, "H1", 1.0)
check("R=1 (1:1) Ziel bei 103", len(tr1) == 1 and tr1[0]["R"] == 1.0 and tr1[0]["j"] == 251, str(tr1))

# ---------- Trade-Ergebnisse (Short, Spiegel) ----------
S = P_leer(ema=110.0)
lang_signal(S, 250, -1)
S["h"][247:250] = [103.0, 102.0, 101.0]  # Hoch der Gegenbewegung = 103
S["c"][250] = 100.0                      # Einstieg 100, Risiko 3, Ziel bei R=2 = 94
S["l"][252] = 93.5
tr = V.trades(S, [(250, -1)], "H1", 2.0)
check("short gewinnt bei 2R (Spiegel)", len(tr) == 1 and tr[0]["R"] == 2.0 and tr[0]["sign"] == -1, str(tr))

# ---------- Zufallsvergleich ----------
rng = np.random.default_rng(1)
P = P_leer(n=600)
for k in range(300, 600, 7):
    P["rot"][k - 3:k] = True
    P["gruen"][k - 3:k] = False
zr = V.zufall(P, 20, "H1", 2.0, rng)
check("zufall liefert Ø R oder None", zr is None or isinstance(zr, float))

# ---------- End-to-End auf synthetischen Daten ----------
rng = np.random.default_rng(7)
def synth(n_m5):
    t = np.arange(1_700_000_000 // 3600 * 3600, 1_700_000_000 // 3600 * 3600 + 300 * n_m5, 300, dtype=np.int64)
    steps = rng.normal(0, 0.6, n_m5).cumsum() + 3000
    c = steps
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) + np.abs(rng.normal(0, 0.4, n_m5))
    l = np.minimum(o, c) - np.abs(rng.normal(0, 0.4, n_m5))
    return {"t": t, "o": o, "h": h, "l": l, "c": c}

M5s = synth(6000)
H1s = {"t": M5s["t"][::12], "o": M5s["o"][::12], "h": np.array([M5s["h"][i:i+12].max() for i in range(0, 6000, 12)]),
       "l": np.array([M5s["l"][i:i+12].min() for i in range(0, 6000, 12)]), "c": M5s["c"][11::12]}
H1s["t"] = H1s["t"][:len(H1s["c"])]
daten = {"gold": {"H1": H1s, "M5": M5s, "M15": V.m15_aus_m5(M5s)}}
erg = V.analyse(daten, "stc", ("H1",))
check("analyse liefert Gold", "gold" in erg)
check("Standard nur H1", set(erg["gold"]["zeitrahmen"].keys()) == {"H1"}, str(erg["gold"]["zeitrahmen"].keys()))
check("R-Stufen vorhanden", set(erg["gold"]["zeitrahmen"]["H1"].keys()) == {"R1", "R1.5", "R2", "R3"},
      str(erg["gold"]["zeitrahmen"]["H1"].keys()))
erg_alle = V.analyse(daten, "ha", V.ZEITRAHMEN_ALLE)
check("alle drei Zeitrahmen (ha)", set(erg_alle["gold"]["zeitrahmen"].keys()) == {"H1", "M15", "M5"},
      str(erg_alle["gold"]["zeitrahmen"].keys()))
txt = V.bericht(erg, "Test", "stc")
check("bericht enthaelt Ergebnis und Signalname", "R2" in txt and "Zufall" in txt and "STC" in txt)
json.dumps(erg, default=float)  # darf nicht scheitern

# ---------- STC-Farbe ----------
st = V.farbzustand(np.array([50.0, 40.0, 30.0, 35.0, 35.0, 35.0, 40.0]))
check("farbzustand Folge: blau, blau, weiss, bleibt weiss bei Stillstand",
      st.tolist() == [0, -1, -1, 1, 1, 1, 1], str(st.tolist()))
st2 = V.farbzustand(np.array([50.0, 50.0, 50.0]))
check("farbzustand ohne Bewegung bleibt 0", st2.tolist() == [0, 0, 0], str(st2.tolist()))
t_ = np.arange(600)
up = 3000 + t_ * 0.5 + np.sin(t_ / 5.0)
dn = 3000 - t_ * 0.5  # ohne Welle: sonst dreht die Welle am Ende
stc_up = V.stc_werte(up)
stc_dn = V.stc_werte(dn)
check("stc liegt zwischen 0 und 100",
      bool(np.all(stc_up >= -1e-9) and np.all(stc_up <= 100 + 1e-9)
           and np.all(stc_dn >= -1e-9) and np.all(stc_dn <= 100 + 1e-9)))
check("stc Aufwaertstrend endet weiss", V.farbzustand(stc_up)[-1] == 1, str(V.farbzustand(stc_up)[-5:]))
check("stc Abwaertstrend endet blau", V.farbzustand(stc_dn)[-1] == -1, str(V.farbzustand(stc_dn)[-5:]))
Fup = {"o": up - 0.2, "h": up + 1.0, "l": up - 1.0, "c": up}
Pup = V.vorbereiten(Fup, "stc")
check("vorbereiten stc: gruen = weiss, rot = blau",
      np.array_equal(Pup["gruen"], V.farbzustand(stc_up) == 1) and np.array_equal(Pup["rot"], V.farbzustand(stc_up) == -1))
try:
    V.vorbereiten(Fup, "unbekannt")
    check("unbekanntes Signal wird abgelehnt", False)
except ValueError:
    check("unbekanntes Signal wird abgelehnt", True)

# ---------- Offline-Datei ----------
with tempfile.TemporaryDirectory() as d:
    pfad = os.path.join(d, "daten.json")
    def kerzen(F):
        return [{"t": int(F["t"][i]), "o": float(F["o"][i]), "h": float(F["h"][i]),
                 "l": float(F["l"][i]), "c": float(F["c"][i])} for i in range(len(F["c"]))]
    doc = {"markets": [{"key": "gold", "frames": {"H1": {"candles": kerzen(H1s)}, "M5": {"candles": kerzen(M5s)}}}]}
    with open(pfad, "w", encoding="utf-8") as f:
        json.dump(doc, f)
    geladen = hb.load_offline(pfad)
    check("offline: Laden liefert H1 und M5", "H1" in geladen["gold"] and "M5" in geladen["gold"])

# ---------- --stc Werte ----------
check("parse_stc Punkt-Schreibweise", V.parse_stc("12/26/50/0.5") == (12, 26, 50, 0.5),
      str(V.parse_stc("12/26/50/0.5")))
check("parse_stc Komma-Schreibweise (Chart-Legende)", V.parse_stc("12/26/50/0,5") == (12, 26, 50, 0.5),
      str(V.parse_stc("12/26/50/0,5")))
for schlecht in ["12/26/50", "12/26/50/0.5/1", "12/26/50/0", "12/26/50/1.5", "0/26/50/0.5", "a/b/c/d", ""]:
    try:
        V.parse_stc(schlecht)
        check(f"parse_stc lehnt '{schlecht}' ab", False)
    except ValueError:
        check(f"parse_stc lehnt '{schlecht}' ab", True)

print(f"{ANZAHL[0]} Pruefungen, {len(FEHLER)} Fehler")
if FEHLER:
    sys.exit(1)
print("ALLE TESTS OK")
