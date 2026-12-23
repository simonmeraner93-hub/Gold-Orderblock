"""Offline-Pruefung fuer ha_backtest.py (ohne Netz, ohne API).

Aufruf:  python3 -I ha_backtest_test.py     (im selben Ordner wie ha_backtest.py)
"""
import os
import sys
import json
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ha_backtest as H  # noqa: E402

FEHLER = []
ANZAHL = [0]


def check(name, bedingung, info=""):
    ANZAHL[0] += 1
    if not bedingung:
        FEHLER.append(f"{name} {info}")
        print("FEHLER:", name, info)


def nah(a, b, tol=1e-9):
    return abs(a - b) <= tol


def flach(n, hoch=100.5, tief=99.5, preis=100.0):
    o = np.full(n, preis)
    c = np.full(n, preis)
    h = np.full(n, hoch)
    l = np.full(n, tief)
    return o, h, l, c


def zufallsdaten(n, seed):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    o = np.concatenate(([close[0]], close[:-1])) + rng.normal(0, 0.1, n)
    c = close
    h = np.maximum(o, c) + np.abs(rng.normal(0, 0.3, n))
    l = np.minimum(o, c) - np.abs(rng.normal(0, 0.3, n))
    return o, h, l, c


# 1. Heikin-Ashi: Zahlenbeispiel von Hand nachgerechnet
o = np.array([10.0, 11.0]); h = np.array([12.0, 13.0])
l = np.array([9.0, 10.0]); c = np.array([11.0, 12.0])
ho, hh, hl, hc = H.heikin_ashi(o, h, l, c)
check("HA hc0", nah(hc[0], 10.5), hc[0])
check("HA ho0", nah(ho[0], 10.5), ho[0])
check("HA hh0", nah(hh[0], 12.0), hh[0])
check("HA hl0", nah(hl[0], 9.0), hl[0])
check("HA hc1", nah(hc[1], 11.5), hc[1])
check("HA ho1", nah(ho[1], 10.5), ho[1])
check("HA hh1", nah(hh[1], 13.0), hh[1])
check("HA hl1", nah(hl[1], 10.0), hl[1])

# 2. Spiegelung: HA gespiegelter Daten = gespiegelte HA-Werte (Hoch und Tief vertauscht)
o, h, l, c = zufallsdaten(400, 1)
ho, hh, hl, hc = H.heikin_ashi(o, h, l, c)
ho2, hh2, hl2, hc2 = H.heikin_ashi(-o, -l, -h, -c)
check("HA Spiegel ho", np.allclose(ho2, -ho))
check("HA Spiegel hc", np.allclose(hc2, -hc))
check("HA Spiegel hh", np.allclose(hh2, -hl))
check("HA Spiegel hl", np.allclose(hl2, -hh))

# 3. Signal: drei gruene Kerzen ohne unteren Docht, nur die erste Kerze der Serie zaehlt
n = 12
ho = np.zeros(n); hc = np.zeros(n)
hc[:] = -1.0; ho[:] = 0.0          # alles rot
hl = np.full(n, -1.0); hh = np.full(n, 0.0)
for i in (2, 3, 4, 5):            # Serie 2..5 gruen ohne unteren Docht
    hc[i] = 1.0; hl[i] = 0.0       # hl == ho -> kein unterer Docht
sig = H.signal_idx(ho, hh, hl, hc, 1)
check("Signal Serie erstes Element", list(sig) == [4], f"{sig}")
hc[8] = 1.0; hl[8] = 0.0; hc[9] = 1.0; hl[9] = 0.0; hc[10] = 1.0; hl[10] = 0.0
sig = H.signal_idx(ho, hh, hl, hc, 1)
check("Signal zwei Serien", list(sig) == [4, 10], f"{sig}")
hl[3] = -0.5                       # unterer Docht in Kerze 3 -> Serie 2..5 unterbrochen
sig = H.signal_idx(ho, hh, hl, hc, 1)
check("Signal mit Docht ungueltig", list(sig) == [10], f"{sig}")

# Short spiegelbildlich: rote Kerzen ohne oberen Docht
ho = np.zeros(8); hc = np.full(8, 1.0); hh = np.full(8, 1.0); hl = np.full(8, -1.0)
for i in (2, 3, 4):
    hc[i] = -1.0; hh[i] = 0.0
sig = H.signal_idx(ho, hh, hl, hc, -1)
check("Short-Signal", list(sig) == [4], f"{sig}")

# 4. Kausalitaet: Werte bis Index K duerfen nur von Daten bis K abhaengen
o, h, l, c = zufallsdaten(900, 2)
K = 500
voll = H.heikin_ashi(o, h, l, c) + (H.atr(h, l, c), H.ema(c, 20))
teil = H.heikin_ashi(o[:K], h[:K], l[:K], c[:K]) + (H.atr(h[:K], l[:K], c[:K]), H.ema(c[:K], 20))
for name, a, b in zip(("ho", "hh", "hl", "hc", "atr", "ema"), voll, teil):
    check(f"Kausal {name}", np.allclose(a[:K], b, equal_nan=True))

# 5. Trade: 1R gewonnen. Entry 100, Stop 99 (Tief der letzten 3), Kerze 4 erreicht 101
n = 10
o, h, l, c = flach(n)
l[2] = 99.0
h[4] = 101.0
at = np.ones(n)
z = np.zeros(n)
tr = H.run_trades([(3, 1)], h, l, c, z, z, at, None, "H1", "R1")
check("R1 Gewinn", len(tr) == 1 and nah(tr[0]["R"], 1.0), f"{tr}")
check("R1 Risiko 1", len(tr) == 1 and nah(tr[0]["risk"], 1.0), f"{tr}")

# 6. Stop und Ziel in derselben Kerze: Verlust (Stop zuerst)
h[4] = 101.0; l[4] = 98.5
tr = H.run_trades([(3, 1)], h, l, c, z, z, at, None, "H1", "R1")
check("Gleiche Kerze Verlust", len(tr) == 1 and nah(tr[0]["R"], -1.0), f"{tr}")

# 7. Zeitlimit H1 (24 Kerzen): Ausstieg zum Schlusskurs der Kerze 27
o, h, l, c = flach(40)
l[2] = 99.0
c[27] = 100.5; h[27] = 100.6; l[27] = 100.4
tr = H.run_trades([(3, 1)], h, l, c, z[:40].copy(), z[:40].copy(), np.ones(40), None, "H1", "R2")
check("Zeitlimit R", len(tr) == 1 and tr[0]["j"] == 27 and nah(tr[0]["R"], 0.5), f"{tr}")

# 8. Gegenfarbe: erste rote HA-Kerze (Index 6), Ausstieg zum Schlusskurs 100,7
o, h, l, c = flach(20)
l[2] = 99.0
c[6] = 100.7
ho_ = np.full(20, 99.0); hc_ = np.full(20, 100.0)
ho_[6] = 100.0; hc_[6] = 99.0
tr = H.run_trades([(3, 1)], h, l, c, ho_, hc_, np.ones(20), None, "H1", "FARBE")
check("Gegenfarbe", len(tr) == 1 and tr[0]["j"] == 6 and nah(tr[0]["R"], 0.7, 1e-6), f"{tr}")

# 9. Ein Trade gleichzeitig: zweites Signal waehrend des offenen Trades wird ausgelassen
o, h, l, c = flach(40)
l[2] = 99.0
tr = H.run_trades([(3, 1), (5, 1)], h, l, c, z[:40].copy(), z[:40].copy(), np.ones(40), None, "H1", "R2")
check("Busy blockiert", len(tr) == 1 and tr[0]["k"] == 3, f"{tr}")
l[29] = 99.0
tr = H.run_trades([(3, 1), (30, 1)], h, l, c, z[:40].copy(), z[:40].copy(), np.ones(40), None, "H1", "R2")
check("Nach Ende wieder frei", len(tr) == 2 and tr[1]["k"] == 30, f"{tr}")

# 10. ATR-Filter: Stop-Abstand 1 bei ATR 0,1 -> mehr als 3x ATR -> kein Trade
tr = H.run_trades([(3, 1)], h, l, c, z[:40].copy(), z[:40].copy(), np.full(40, 0.1), None, "H1", "R2")
check("ATR-Filter", len(tr) == 0, f"{tr}")

# 11. Trendfilter: ohne Erlaubnis kein Trade, mit Erlaubnis ein Trade
erl = {1: np.zeros(40, bool), -1: np.zeros(40, bool)}
tr = H.run_trades([(3, 1)], h, l, c, z[:40].copy(), z[:40].copy(), np.ones(40), erl, "H1", "R2")
check("Trendfilter sperrt", len(tr) == 0)
erl[1][3] = True
tr = H.run_trades([(3, 1)], h, l, c, z[:40].copy(), z[:40].copy(), np.ones(40), erl, "H1", "R2")
check("Trendfilter erlaubt", len(tr) == 1)

# 12. Spiegelung: Long auf Originaldaten = Short auf gespiegelten Daten (gleiche R-Werte)
o, h, l, c = zufallsdaten(1500, 3)
ho, hh, hl, hc = H.heikin_ashi(o, h, l, c)
at = H.atr(h, l, c)
lang = H.signal_idx(ho, hh, hl, hc, 1)
of, hf, lf, cf = -o, -l, -h, -c
hof, hhf, hlf, hcf = H.heikin_ashi(of, hf, lf, cf)
kurz_f = H.signal_idx(hof, hhf, hlf, hcf, -1)
check("Spiegel Signale", list(lang) == list(kurz_f), f"{len(lang)} vs {len(kurz_f)}")
for ex in H.AUSSTIEGE:
    r1 = H.run_trades([(int(k), 1) for k in lang], h, l, c, ho, hc, at, None, "H1", ex)
    r2 = H.run_trades([(int(k), -1) for k in kurz_f], hf, lf, cf, hof, hcf, H.atr(hf, lf, cf), None, "H1", ex)
    check(f"Spiegel R {ex}", len(r1) == len(r2) and np.allclose([t["R"] for t in r1], [t["R"] for t in r2]),
          f"{len(r1)} vs {len(r2)}")

# 13. Wilson-Bereich: 50 von 100 -> etwa 40,4 % bis 59,6 %
lo, hi = H.wilson(50, 100)
check("Wilson", abs(lo - 0.4038) < 0.001 and abs(hi - 0.5962) < 0.001, f"{lo} {hi}")

# 14. Kosten-Grenze: R = 1, 1, -1 bei Risiko 1 -> Ø R = 1/3 -> Grenze 1/3 Punkte
t3 = [{"R": 1.0, "risk": 1.0}, {"R": 1.0, "risk": 1.0}, {"R": -1.0, "risk": 1.0}]
s = H.zusammen(t3)
check("Kosten-Grenze", nah(s["grenze_punkte"], 1 / 3, 1e-9), f"{s}")
check("Trefferquote", nah(s["trefferquote"], 2 / 3, 1e-9))
# Gegenprobe: Kosten = Grenze -> Ø R nach Kosten = 0
c_ = s["grenze_punkte"]
netto = np.mean([t["R"] - c_ / t["risk"] for t in t3])
check("Gegenprobe Kosten", nah(netto, 0.0, 1e-9), f"{netto}")

# 15. Lokaler Datei-Lader (Format docs/data.json)
with tempfile.TemporaryDirectory() as d:
    pfad = os.path.join(d, "test.json")
    kerzen = [{"t": 1700000000 + 300 * i, "o": 1.0 + i, "h": 2.0 + i, "l": 0.5 + i, "c": 1.5 + i} for i in range(5)]
    with open(pfad, "w", encoding="utf-8") as f:
        json.dump({"markets": [{"key": "gold", "frames": {"M5": {"candles": kerzen}}}]}, f)
    geladen = H.load_offline(pfad)
    check("Lader Schluessel", "gold" in geladen and "M5" in geladen["gold"])
    check("Lader Werte", len(geladen["gold"]["M5"]["c"]) == 5 and nah(geladen["gold"]["M5"]["c"][0], 1.5))

# 15a. Zwei-Kerzen-Signal: zwei gruene Kerzen ohne Docht reichen, die erste Kerze der Serie zaehlt
ho = np.zeros(8); hc = np.full(8, -1.0); hl = np.full(8, -1.0); hh = np.full(8, 0.0)
for i in (3, 4):
    hc[i] = 1.0; hl[i] = 0.0
check("Zwei-Kerzen Signal", list(H.signal_idx(ho, hh, hl, hc, 1, H.SIG_ZWEI)) == [4], f"{H.signal_idx(ho, hh, hl, hc, 1, H.SIG_ZWEI)}")
check("Drei-Kerzen ohne Signal", len(H.signal_idx(ho, hh, hl, hc, 1, H.SIG_N)) == 0)

# 15b. Bot-Trend wie get_trend(): steigend -> long, fallend -> short, flach -> neutral
steigend = np.linspace(100, 200, 200)
check("Bot-Trend steigend", H.bot_trend(steigend)[-1] == 1)
check("Bot-Trend fallend", H.bot_trend(steigend[::-1].copy())[-1] == -1)
check("Bot-Trend flach neutral", H.bot_trend(np.full(200, 100.0))[-1] == 0)
zz = zufallsdaten(600, 6)[3]
check("Bot-Trend kausal", np.array_equal(H.bot_trend(zz)[:300], H.bot_trend(zz[:300])))

# 15c. H1 -> M5 Zuordnung (konservativ): H1-Kerze 0 zaehlt ab t=3600, Kerze 1 ab 7200, Kerze 2 ab 10800
t_h1 = np.array([0, 3600, 7200], dtype=np.int64)
tr_h1 = np.array([1, -1, 1])
ziel = np.array([0, 3599, 3600, 7199, 7200, 10800], dtype=np.int64)
er = H.erlaubt_aus_h1(ziel, t_h1, tr_h1)
check("Zuordnung long", list(er[1]) == [False, False, True, True, False, True], f"{list(er[1])}")
check("Zuordnung short", list(er[-1]) == [False, False, False, False, True, False], f"{list(er[-1])}")

# 15d. Zufall in Bot-Trend-Richtung: ohne Trend keine Einstiege, mit Trend Einstiege nur in Trendrichtung
o, h, l, c = zufallsdaten(400, 7)
ho, hh, hl, hc = H.heikin_ashi(o, h, l, c)
at = H.atr(h, l, c)
keiner = H.zufall_bot(400, h, l, c, ho, hc, at, np.zeros(400, dtype=int), 30, "M5", "R2", np.random.default_rng(1))
check("Zufall ohne Trend leer", keiner.size == 0, f"{keiner.size}")
alle_lang = H.zufall_bot(400, h, l, c, ho, hc, at, np.ones(400, dtype=int), 30, "M5", "R2", np.random.default_rng(1))
check("Zufall mit Trend Ergebnisse", alle_lang.size > 0, f"{alle_lang.size}")
check("Trend-Zuordnung Liste", list(H.trend_aus_h1(np.array([0, 3600, 7200], dtype=np.int64),
                                                 np.array([0, 3600], dtype=np.int64),
                                                 np.array([1, -1]))) == [0, 1, -1])

# 16. Durchlauf mit Zufallsdaten: alle Varianten, Ausstiege und Bericht ohne Fehler
H.ZUFALL_RUNS = 5
daten = {"gold": {"H1": dict(zip(("o", "h", "l", "c"), zufallsdaten(900, 4))),
                  "M5": dict(zip(("o", "h", "l", "c"), zufallsdaten(3000, 5)))}}
for F in daten["gold"].values():
    F["t"] = np.arange(len(F["c"]), dtype=np.int64) * 300 + 1700000000
erg = H.analyse(daten)
check("Durchlauf Markt", "gold" in erg)
for tf in ("H1", "M5"):
    t = erg["gold"]["zeitrahmen"][tf]
    check(f"Durchlauf {tf} Varianten", set(t["varianten"].keys()) == set(H.VARIANTEN))
    check(f"Durchlauf {tf} Ausstiege", all(set(t["varianten"][v].keys()) == set(H.AUSSTIEGE) for v in H.VARIANTEN))
txt = H.bericht(erg, "Test")
check("Bericht enthaelt Zeilen", "Basis R2" in txt and "Kosten-Grenze" in txt)
try:
    json.dumps(erg)
    check("JSON ausgebbar", True)
except TypeError as e:
    check("JSON ausgebbar", False, str(e))

print(f"{ANZAHL[0]} Pruefungen, {len(FEHLER)} Fehler")
if FEHLER:
    print("FEHLGESCHLAGEN")
    sys.exit(1)
print("ALLE TESTS OK")
