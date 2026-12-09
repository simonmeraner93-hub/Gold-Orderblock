"""Offline-Tests fuer fvg_strategie.py. Start: python3 -I fvg_test.py (kein Netz, kein Login)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fvg_strategie as F  # noqa: E402


def arr(rows, t0=1_000_000):
    t = np.array([t0 + 300 * i for i in range(len(rows))], dtype=np.int64)
    return {"t": t, "o": np.array([r[0] for r in rows], float), "h": np.array([r[1] for r in rows], float),
            "l": np.array([r[2] for r in rows], float), "c": np.array([r[3] for r in rows], float)}


BASE = [(110, 112, 108, 109)] * 22
SEQ = BASE + [
    (107, 107, 103, 109),   # 22 Sweep: Tief 103 unter 108, schliesst bei 109 darueber, in der Zone (<=105)
    (109, 118, 108.5, 117),  # 23 Displacement: Koerper 8, schliesst ueber 107, bildet FVG mit 22 und 24
    (117, 121, 112, 120),    # 24 dritte Kerze der FVG (Tief 112 ueber Hoch 107)
    (118, 119, 111.5, 115),  # 25 Einstieg: Tief 111,5 erreicht Oberkante 112
    (116, 125, 116, 124),    # 26 erreicht 1R (121)
    (124, 131, 122, 130),    # 27 erreicht 2R (130)
    (130, 140, 128, 139),    # 28 erreicht 3R (139)
]
LO, HI = 100.0, 105.0


def setups_of(rows, lo=LO, hi=HI):
    A = arr(rows)
    M = F.prep_m5(A)
    return F.find_setups(M, lo, hi, int(A["t"][0])), A, M


def check(name, cond):
    print(("OK   " if cond else "FEHLER ") + name)
    if not cond:
        global FEHLER
        FEHLER += 1


FEHLER = 0

# 1 FVG-Erkennung (3-Kerzen-Regel)
h = np.array([10.0, 20.0, 15.0])
l = np.array([5.0, 9.0, 12.0])
t = np.array([0, 3600, 7200], dtype=np.int64)
g = F.find_gaps({"h": h, "l": l, "t": t}, 3600)
check("FVG erkannt: Unterkante 10, Oberkante 12, bekannt ab Schluss der 3. Kerze",
      g == [(10.0, 12.0, 7200 + 3600)])

# 2 Gesamter Ablauf: Sweep, Displacement, Einstieg, Ziele 1R/2R/3R
setups, A, M = setups_of(SEQ)
check("ein Setup gefunden", len(setups) == 1)
if setups:
    su = setups[0]
    check("Sweep 22, Displacement 23, Einstieg 25", (su["s"], su["d"], su["k"]) == (22, 23, 25))
    check("Einstieg 112, Stop 103, Risiko 9", abs(su["entry"] - 112) < 1e-9 and abs(su["sl"] - 103) < 1e-9
          and abs(su["R"] - 9) < 1e-9)
    for kk, want_r, want_m in ((1, 1.0, 26), (2, 2.0, 27), (3, 3.0, 28)):
        r, m = F.sim(M, su["k"], su["entry"], su["sl"], su["R"], kk)
        check(f"Ziel {kk}R: Ergebnis {want_r} in Kerze {want_m}", r == want_r and m == want_m)

# 3 Gap-Status
check("Zone gehalten (Test ohne Schluss unter 100)", F.gap_status(M, LO, HI, int(A["t"][0]), int(A["t"][-1])) == "gehalten")

# 4 Kein Sweep (Schluss 106 statt 109: kein Schluss zurueck ueber 108)
rows = list(SEQ)
rows[22] = (107, 107, 103, 106)
check("ohne Sweep (kein Schluss zurueck) kein Setup", setups_of(rows)[0] == [])

# 5 Schwaches Displacement (Koerper 1): kein Setup
rows = list(SEQ)
rows[23] = (109, 110, 108.5, 110)
check("schwaches Displacement: kein Setup", setups_of(rows)[0] == [])

# 6 Zone schon gebrochen, bevor sie beruehrt wurde
rows = list(SEQ)
rows[10] = (110, 112, 98, 99)
check("Zone vorher gebrochen: kein Setup", setups_of(rows)[0] == [])
A6 = arr(rows)
check("Status 'gebrochen' bei Schluss unter der Unterkante",
      F.gap_status(F.prep_m5(A6), LO, HI, int(A6["t"][0]), int(A6["t"][-1])) == "gebrochen")

# 7 Spiegelung: Short = Long mit gespiegelten Preisen. Gleiche Setups, gespiegelte Preise.
Bear = F.flip(arr(SEQ), -1)
Mb = F.prep_m5(F.flip(Bear, -1))
sb = F.find_setups(Mb, LO, HI, int(Bear["t"][0]))
check("Spiegelung liefert dasselbe Setup", len(sb) == 1 and sb[0]["k"] == 25)

# 7b Teilgewinn-Variante (Video): 1R Haelfte, danach Stop auf Einstieg, Rest bis 3R
ENTRY, SL, RR_ = 112.0, 103.0, 9.0
Mt = F.prep_m5(arr(SEQ))
r, m = F.sim_teil(Mt, 25, ENTRY, SL, RR_)
check("Teil: 1R Haelfte, Rest bis 3R -> +2,0 R in Kerze 28", r == 2.0 and m == 28)

rows = list(SEQ)
rows[27] = (124, 131, 110, 130)          # nach dem Teilgewinn faellt der Preis zurueck auf den Einstieg
r, m = F.sim_teil(F.prep_m5(arr(rows)), 25, ENTRY, SL, RR_)
check("Teil: Break-even-Stop greift -> +0,5 R in Kerze 27", r == 0.5 and m == 27)

rows = list(SEQ)
rows[26] = (116, 125, 100, 124)          # Stop faellt in derselben Kerze wie das 1R-Ziel: Stop zuerst
r, m = F.sim_teil(F.prep_m5(arr(rows)), 25, ENTRY, SL, RR_)
check("Teil: Stop und 1R in derselben Kerze -> -1 R", r == -1.0 and m == 26)

# 8 Zusammensetzen: 3 M5-Kerzen ergeben eine M15-Kerze (Open erste, High max, Low min, Close letzte)
A5 = arr([(100, 102, 99, 101), (101, 105, 100, 104), (104, 104, 98, 99)], t0=900)
M15 = F.agg(A5, 900, 3)
check("M15 aus 3 M5: o 100, h 105, l 98, c 99",
      len(M15["t"]) == 1 and M15["o"][0] == 100 and M15["h"][0] == 105 and M15["l"][0] == 98 and M15["c"][0] == 99)
check("unvollstaendige Kerze faellt weg", len(F.agg(arr([(1, 2, 0, 1)] * 2), 900, 3)["t"]) == 0)

# 9 Variante 1M: Ruecksetzer im Minutenchart innerhalb einer 5M-FVG (Long-Sicht, Schwingpunkte 1 Kerze links/rechts)
def arr1(rows, t0=0):
    t = np.array([t0 + 60 * i for i in range(len(rows))], dtype=np.int64)
    return {"t": t, "o": np.array([r[0] for r in rows], float), "h": np.array([r[1] for r in rows], float),
            "l": np.array([r[2] for r in rows], float), "c": np.array([r[3] for r in rows], float)}


PRE1 = [(104, 107, 101, 105)] * 20          # 20 Kerzen davor: Durchschnittskoerper 1, Bereich 6
SEQ1 = [
    (104, 106, 103, 105),       # r0
    (105, 108, 104.5, 107),     # r1
    (107, 110, 106, 108),       # r2  Schwinghoch S = 110
    (108, 108.5, 104, 105),     # r3
    (105, 105.5, 102.5, 103),   # r4
    (103, 103.5, 101, 102),     # r5  Schwingtief T = 101, innerhalb der FVG 95-110
    (102, 103, 101.5, 102.5),   # r6
    (102.5, 103, 99, 100),      # r7  unterschreitet T
    (100, 100.5, 97, 98),       # r8  tiefster Punkt 97 = Stop
    (98, 110.5, 97.8, 110.5),   # r9  Bruch: Schluss 110,5 ueber 110, Koerper 12,5
    (110.5, 125, 110, 124),     # r10 erreicht 1R (124)
]
LO1, HI1 = 95.0, 110.0


def setups1(rows, lo=LO1, hi=HI1):
    A = arr1(rows)
    P = F.prep_1m(A)
    return F.find_setup_1m(A, P, lo, hi, int(A["t"][20])), A, P


su1, A1, P1 = setups1(PRE1 + SEQ1)
check("1M: Setup gefunden (Tief 101, Bruch ueber 110)", su1 is not None)
if su1:
    check("1M: Einstieg Schluss 110,5, Stop 97, Risiko 13,5",
          abs(su1["entry"] - 110.5) < 1e-9 and abs(su1["sl"] - 97) < 1e-9 and abs(su1["R"] - 13.5) < 1e-9)
    check("1M: Bruchkerze Nr. 29, Einstieg ab Nr. 30", su1["k"] == 29 and su1["k_fill"] == 30)
    r, m = F.sim(A1, su1["k_fill"], su1["entry"], su1["sl"], su1["R"], 1, F.TIME_STOP_1M)
    check("1M: 1R in der ersten Kerze nach dem Einstieg", r == 1.0 and m == 30)

Ab1 = F.flip(arr1(PRE1 + SEQ1), -1)            # dieselben Kerzen als Short (gespiegelte Preise)
Ab1L = F.flip(Ab1, -1)                          # fuer die Short-Auswertung zurueck in die Long-Sicht
sb1 = F.find_setup_1m(Ab1L, F.prep_1m(Ab1L), LO1, HI1, int(Ab1L["t"][20]))
check("1M: Short-Sicht (zweimal gespiegelt) liefert dasselbe Setup", sb1 is not None and sb1["k"] == 29
      and abs(sb1["R"] - 13.5) < 1e-9)

check("1M: ohne Unterschreiten von T kein Setup",
      setups1(PRE1 + SEQ1[:7] + [(102.5, 103, 101.2, 102), (102, 103, 101.5, 102.5),
                                 (102.5, 110.5, 102.4, 110.5)])[0] is None)
check("1M: FVG schliesst vor dem Bruch unter der Unterkante -> kein Setup",
      setups1(PRE1 + SEQ1[:7] + [(102.5, 103, 99, 94), (100, 100.5, 97, 98),
                                 (98, 110.5, 97.8, 110.5)])[0] is None)
check("1M: schwacher Bruch (Koerper 0,6 < 1,5x Durchschnitt) -> kein Setup",
      setups1(PRE1 + SEQ1[:9] + [(109.6, 110.2, 109.4, 110.2)])[0] is None)

# 10 Gehaltene 1H-Zone vor dem Bruch beruehrt; zerstoerte Zone wird nicht gezaehlt
Hz = {"t": np.array([0, 3600, 7200], dtype=np.int64), "h": np.array([10.0, 20.0, 15.0]),
      "l": np.array([5.0, 9.0, 12.0])}
t5 = np.arange(9000, 9000 + 300 * 10, 300, dtype=np.int64)
M5h = {"t": t5, "l": np.full(10, 12.5), "c": np.full(10, 12.5)}
M5h["l"][6], M5h["c"][6] = 11.5, 11.6          # 10800: Beruehrung, kein Schluss unter 10
hz = F.held_zones(Hz, 3600, M5h)
check("1M: Zone gehalten, Beruehrung ab 10800",
      len(hz) == 1 and hz[0][3] == 10800.0 and hz[0][4] == float("inf"))
M5h2 = {"t": t5, "l": M5h["l"].copy(), "c": M5h["c"].copy()}
M5h2["l"][6], M5h2["c"][6] = 9.5, 9.5          # Beruehrung und Schluss unter 10 im selben Schritt
check("1M: Zone vor der Beruehrung gebrochen -> nicht gezaehlt", F.held_zones(Hz, 3600, M5h2) == [])

# 11 Lauf der ganzen Variante auf Zufallsdaten (nur Absturzpruefung und Struktur)
rng = np.random.default_rng(7)
nn = 6000
cl = 100 + np.cumsum(rng.normal(0, 0.4, nn))
op = np.concatenate([[cl[0]], cl[:-1]])
M1r = {"t": np.arange(nn, dtype=np.int64) * 60, "o": op,
       "h": np.maximum(op, cl) + np.abs(rng.normal(0, 0.3, nn)),
       "l": np.minimum(op, cl) - np.abs(rng.normal(0, 0.3, nn)), "c": cl}
r1m = F.analyse_1m(F.agg(M1r, 300, 5), F.agg(M1r, 3600, 60), M1r)
check("1M: Lauf auf Zufallsdaten ohne Fehler, Struktur vollstaendig",
      set(r1m) >= {"container_gesamt", "setups_gesamt", "varianten", "setups"}
      and set(r1m["varianten"]) == {"1", "2", "3", "teil"})

print("ALLE TESTS OK" if FEHLER == 0 else f"{FEHLER} TEST(S) FEHLGESCHLAGEN")
sys.exit(1 if FEHLER else 0)
