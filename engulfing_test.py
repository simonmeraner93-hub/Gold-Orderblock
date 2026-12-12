"""Offline-Tests fuer den Engulfing-Check (nur Anzeige in der Checkliste). Start: python3 -I engulfing_test.py (kein Netz, kein Telegram)."""
import os
import sys

import numpy as np
import pandas as pd

os.environ.setdefault("TELEGRAM_BOT_TOKEN", "test")   # signal_check liest die Variablen beim Import
os.environ.setdefault("TELEGRAM_CHAT_ID", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signal_check as S  # noqa: E402

FEHLER = 0
TF = "M5"
W = S.CONF_WAIT[TF]   # Zeitfenster wie bei der Bestaetigung


def check(name, cond):
    global FEHLER
    print(("OK   " if cond else "FEHLER ") + name)
    if not cond:
        FEHLER += 1


def kerzen(paare):
    """paare: (Eroeffnung, Schluss) je Kerze. Hoch/Tief liegen 0,5 ausserhalb."""
    o = np.array([p[0] for p in paare], dtype=float)
    c = np.array([p[1] for p in paare], dtype=float)
    start = pd.Timestamp("2026-12-01 00:00", tz="UTC")
    return pd.DataFrame({"time": [start + pd.Timedelta(minutes=5 * i) for i in range(len(c))],
                         "open": o, "high": np.maximum(o, c) + 0.5, "low": np.minimum(o, c) - 0.5, "close": c})


def zeiten(n):
    return [1_000_000 + 300 * i for i in range(n)]


def zone(kind, touch_i, lo=100.0, hi=110.0, times=None):
    t = times if times is not None else zeiten(touch_i + 1)
    return {"kind": kind, "lo": lo, "hi": hi, "t": t[0], "status": "angetestet",
            "touch_t": t[touch_i] if touch_i is not None else None, "inv_t": None, "fvg": False,
            "visits": [], "n_visits": 0, "k": 0, "i": 0}


def basis(ende):
    """Long-Zone: Kerzen 0-2 oberhalb, Kerze 3 rote Antest-Kerze, danach ende."""
    return [(115, 112), (112, 108), (108, 105), (105, 101)] + ende


# A: rote Kerze, dann gruene Kerze, deren Koerper sie ganz umschliesst
df = kerzen(basis([(100, 106)]))
t = zeiten(len(df))
check("A bullisch: gruene Kerze umschliesst rote -> Index 4",
      S.engulfing_check(df, t, zone("long", 3, times=t), TF) == 4)

# B: gruene Kerze, aber Koerper nicht ganz umschlossen (Eroeffnung 102 > 101)
df = kerzen(basis([(102, 106)]))
t = zeiten(len(df))
check("B gruene Kerze ohne volle Umschliessung -> None",
      S.engulfing_check(df, t, zone("long", 3, times=t), TF) is None)

# C: falsche Farbe fuer Long (rot auf rot, auch wenn der Koerper umschliesst)
df = kerzen(basis([(106, 100.5)]))
t = zeiten(len(df))
check("C rote Kerze nach roter fuer Long -> None",
      S.engulfing_check(df, t, zone("long", 3, times=t), TF) is None)

# D: Short-Spiegel: gruene Antest-Kerze, dann rote Kerze, die sie umschliesst
df = kerzen([(95, 98), (98, 102), (102, 106), (104, 109), (110, 103)])
t = zeiten(len(df))
check("D baerisch (Short): rote Kerze umschliesst gruene -> Index 4",
      S.engulfing_check(df, t, zone("short", 3, times=t), TF) == 4)

# E: Engulfing VOR dem Antest zaehlt nicht
df = kerzen([(115, 112), (110, 104), (103, 111), (105, 101), (101, 102)])
t = zeiten(len(df))
check("E Engulfing vor dem ersten Antest zaehlt nicht -> None",
      S.engulfing_check(df, t, zone("long", 3, times=t), TF) is None)

# F: Zone wird vor dem Engulfing durchbrochen -> None
df = kerzen(basis([(101, 98), (98, 106)]))
t = zeiten(len(df))
check("F Zone durchbrochen, bevor das Engulfing kommt -> None",
      S.engulfing_check(df, t, zone("long", 3, times=t), TF) is None)

# G: Zeitfenster. Innerhalb von CONF_WAIT ja, eine Kerze spaeter nein.
def fenster_df(e):
    """Antest auf Index 3, Filler gruen (kein Engulfing), Engulfing-Paar rot/gruen auf e-1/e."""
    paare = [(115, 112), (112, 108), (108, 105), (105, 101)]
    while len(paare) < e - 1:
        paare.append((106, 107))
    paare.append((106, 104))    # rote Kerze auf e-1
    paare.append((103, 107))    # gruene Kerze auf e, umschliesst den Koerper von e-1
    return kerzen(paare)

df = fenster_df(3 + W)
t = zeiten(len(df))
check("G1 Engulfing auf der letzten Kerze des Fensters (CONF_WAIT) -> gefunden",
      S.engulfing_check(df, t, zone("long", 3, times=t), TF) == 3 + W)

df = fenster_df(3 + W + 1)
t = zeiten(len(df))
check("G2 Engulfing eine Kerze nach dem Fenster -> None",
      S.engulfing_check(df, t, zone("long", 3, times=t), TF) is None)

# H: noch kein Antest -> None
df = kerzen(basis([(100, 106)]))
t = zeiten(len(df))
check("H ohne Antest (touch_t None) -> None",
      S.engulfing_check(df, t, zone("long", None, times=t), TF) is None)

# I: zone_out reicht das Feld eng_t weiter (Index 4 -> Zeit der Kerze 4)
df = kerzen(basis([(100, 106)]))
t = zeiten(len(df))
z = S.zone_out(zone("long", 3, times=t), df, t, [], "Std.", TF, "neutral", 2)
check("I zone_out setzt eng_t auf die Zeit der Engulfing-Kerze", z.get("eng_t") == t[4])
check("I zone_out: Bestaetigung und Einstieg bleiben unberuehrt (kein neuer Einfluss)",
      "conf_t" in z and "early_t" in z and "ema_t" in z)

print()
if FEHLER:
    print(f"{FEHLER} FEHLER")
    sys.exit(1)
print("ALLE TESTS OK")
