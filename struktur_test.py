"""Offline-Tests fuer die 1H-Struktur in signal_check.py. Start: python3 -I struktur_test.py (kein Netz, kein Telegram)."""
import os
import sys

import numpy as np
import pandas as pd

os.environ.setdefault("TELEGRAM_BOT_TOKEN", "test")   # signal_check liest die Variablen beim Import
os.environ.setdefault("TELEGRAM_CHAT_ID", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signal_check as S  # noqa: E402

FEHLER = 0


def check(name, cond):
    global FEHLER
    print(("OK   " if cond else "FEHLER ") + name)
    if not cond:
        FEHLER += 1


def serie(schluesse, start=pd.Timestamp("2026-12-01 00:00", tz="UTC")):
    """Stundenkerzen aus Schlusskursen. Hoch/Tief liegen 0,5 ausserhalb von Eroeffnung und Schluss."""
    c = np.array(schluesse, dtype=float)
    o = np.concatenate([[c[0]], c[:-1]])
    return pd.DataFrame({"time": [start + pd.Timedelta(hours=i) for i in range(len(c))], "open": o,
                         "high": np.maximum(o, c) + 0.5, "low": np.minimum(o, c) - 0.5, "close": c})


def pfad(punkte, beine=3):
    """Gerade Strecken zwischen Stuetzpunkten, je beine Kerzen lang."""
    x = [i * beine for i in range(len(punkte))]
    return list(np.interp(range(x[-1] + 1), x, punkte))


# Abwaertsbewegung mit Zacken: Hochs 130, 128, ... 92, Tiefs jeweils 6 darunter; letztes Tief 86
punkte = []
for i in range(20):
    punkte += [130 - 2 * i, 130 - 2 * i - 6]
ABWAERTS = pfad(punkte)                              # 118 Kerzen, letzte Kerze bei 86
ERHOLUNG = pfad([86, 93])[1:]                        # schliesst ueber dem letzten Hoch 92 -> Bruch nach oben
D = serie(ABWAERTS + ERHOLUNG)                       # Bruch auf Kerze 120 (Schluss 93)
BRUCH_OBEN = 120
ABSCHWUNG = pfad([93, 80])[1:]                       # schliesst unter dem letzten Tief 86 -> Bruch nach unten
D2 = serie(ABWAERTS + ERHOLUNG + ABSCHWUNG)          # Bruch nach unten auf Kerze 122 (Schluss 85)
BRUCH_UNTEN = 122

# 1 Der Fall aus der Anfrage: EMA-Trend short, Struktur long
check("EMA-Trend ist short", S.get_trend(D) == "short")
r = S.struktur(D)
check("Struktur ist long", r["richtung"] == "long")
check("Bruch-Zeit ist die Kerze mit Schluss 93", r["t"] == int(D.time.iloc[BRUCH_OBEN].timestamp()))
check("Bruch-Preis ist das letzte Swing-Hoch 92,5", abs(r["preis"] - 92.5) < 1e-9)

# 2 Ohne Bruch bleibt die Struktur, wie sie war (hier short aus der Abwaertsbewegung)
vor_bruch = S.struktur(D.iloc[:BRUCH_OBEN])
check("vor dem Bruch nach oben: short", vor_bruch["richtung"] == "short")

# 3 Wechsel zurueck: Bruch unter das letzte Tief
r2 = S.struktur(D2)
check("nach Bruch unter das Tief: short", r2["richtung"] == "short")
check("Bruch-Zeit des Wechsels stimmt", r2["t"] == int(D2.time.iloc[BRUCH_UNTEN].timestamp()))

# 4 Erholung ohne Bruch des Hochs veraendert nichts
ohne_bruch = serie(ABWAERTS + pfad([86, 91.5])[1:])
check("Erholung unter dem Hoch: bleibt short", S.struktur(ohne_bruch)["richtung"] == "short")

# 5 Jedes Level nur einmal: weiter steigen ohne neues Hoch aendert die Bruch-Zeit nicht
weiter = serie(ABWAERTS + ERHOLUNG + [95.0, 96.0, 97.0, 96.5, 97.5])
check("weiterer Anstieg: Bruch-Zeit bleibt die erste Kerze", S.struktur(weiter)["t"] == r["t"])

# 6 Seitwaerts ohne Zacken: neutral
check("flacher Verlauf: neutral", S.struktur(serie([100.0] * 40))["richtung"] == "neutral")

# 7 Zu wenige Kerzen: neutral, kein Fehler
check("zu kurze Reihe: neutral", S.struktur(serie([100.0, 101.0, 99.0]))["richtung"] == "neutral")

# 8 Verlauf je Kerze und Richtungsfilter der Statistik-Variante
V = S.struktur_verlauf(D)
check("Verlauf hat je Kerze einen Eintrag", len(V) == len(D))
check("Verlauf endet im aktuellen Stand", V[-1] == r)
RI = S.struktur_richtung(D)
check("Richtung vor dem Bruch short, ab dem Bruch long", RI[BRUCH_OBEN - 1] == -1 and RI[BRUCH_OBEN] == 1)


def schluss(i):
    """Zeitpunkt, zu dem Kerze i geschlossen ist (Unix-Sekunden)."""
    return int(D.time.iloc[i].timestamp()) + 3600


f = S.struktur_filter(D)
check("Long nach dem Bruch erlaubt", f(schluss(BRUCH_OBEN), True))
check("Long vor dem Bruch nicht erlaubt", not f(schluss(BRUCH_OBEN - 1), True))
check("Short nach dem Bruch nicht erlaubt", not f(schluss(BRUCH_OBEN), False))
flach = serie([100.0] * 40)
check("ohne Struktur (neutral): kein Trade", not S.struktur_filter(flach)(schluss(39), True))

# 9 Statistik mit und ohne Filter laeuft (ohne Zonen: nur das Geruest)
st, tr = S.paper_stats({"H1": (D, D, 60)}, {"H1": []}, tag="struk", filter_fn=f)
check("paper_stats mit Struktur-Filter laeuft", "H1" in st and tr == [])
st2, _ = S.paper_stats({"H1": (D, D, 60)}, {"H1": []})
check("paper_stats ohne Filter (Standard) laeuft", "H1" in st2)

# 10 Trendwechsel: Wechsel zwischen long und short, der erste Bruch aus neutral zaehlt nicht
W1 = S.struktur_wechsel(D)
check("Trendwechsel ohne zweiten Bruch: nur der Wechsel short -> long", len(W1) == 1 and W1[0]["richtung"] == "long")
check("Trendwechsel-Zeit ist die Bruch-Kerze", W1 and W1[0]["t"] == int(D.time.iloc[BRUCH_OBEN].timestamp()))
W2 = S.struktur_wechsel(D2)
check("zwei Wechsel: short -> long -> short", [w["richtung"] for w in W2] == ["long", "short"])
check("ohne Bruch keine Wechsel", S.struktur_wechsel(flach) == [])

print("ALLE TESTS OK" if FEHLER == 0 else f"{FEHLER} TEST(S) FEHLGESCHLAGEN")
sys.exit(1 if FEHLER else 0)
