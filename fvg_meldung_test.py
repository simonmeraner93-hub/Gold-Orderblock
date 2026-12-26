"""Offline-Tests fuer fvg_meldung.py. Start: python3 -I fvg_meldung_test.py (kein Netz, kein Telegram)."""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fvg_strategie as F  # noqa: E402
import fvg_meldung as M  # noqa: E402

T0 = 472222 * 3600          # Stundenraster; zugleich ein Vielfaches von 300 Sekunden
FEHLER = 0


def check(name, cond):
    global FEHLER
    print(("OK   " if cond else "FEHLER ") + name)
    if not cond:
        FEHLER += 1


def kerzen(rows, start, sec):
    a = np.array(rows, dtype=float)
    return {"t": np.array([start + sec * i for i in range(len(rows))], dtype=np.int64),
            "o": a[:, 0], "h": a[:, 1], "l": a[:, 2], "c": a[:, 3]}


# 1H: 57 flache Kerzen, dann eine Zone: Kerze 57 Hoch 129, Kerze 59 Tief 133,2.
# Ergebnis: eine bullische 1H-FVG 129 bis 133,2, bekannt ab Schluss der Kerze 59. Trend danach long.
H1 = kerzen([(128.0, 128.5, 127.5, 128.0)] * 57 + [
    (128.0, 129.0, 127.5, 128.5),   # 57: erste Kerze, Hoch 129
    (128.8, 134.0, 128.5, 133.5),   # 58: Ausbruchskerze
    (133.8, 138.0, 133.2, 137.0),   # 59: dritte Kerze, Tief 133,2
], T0, 3600)
KNOWN = T0 + 60 * 3600
K = f"gold|H1|1|{KNOWN}"

# 5M: 720 flache Kerzen bis zur Bekanntmachung, dann der Verlauf
FLACH = [(128.0, 128.0, 128.0, 128.0)] * 720
OFFEN = [(137, 138, 135, 136)] * 6                                   # Tief 135 ueber 133,2: nicht beruehrt
BERUEHRT = [(137, 138, 135, 136)] * 2 + [(136, 136, 132.5, 134)] + [(134, 135, 133.5, 135)] * 2
GEBROCHEN = BERUEHRT + [(128.5, 129.0, 127.0, 128.5)]                 # Schluss 128,5 unter 129
LANG = OFFEN + [(137, 138, 135, 136)] * 900                           # mehr als 72 Stunden: verfallen


def zonen(pfad):
    return M.zonen_jetzt(kerzen(FLACH + pfad, T0, 300), H1, "gold", "Gold")


def bull_h1(liste):
    return [z for z in liste if z["tf"] == "H1" and z["sign"] == 1 and abs(z["lo"] - 129) < 1e-6]


def status(pfad):
    z = bull_h1(zonen(pfad))
    return z[0]["status"] if len(z) == 1 else None


def lauf(alt, pfad, trend=1):
    return M.ereignisse(alt, zonen(pfad), {"gold": trend, "us100": 0})


alle_texte = []


def sammeln(meldungen):
    alle_texte.extend(meldungen)
    return meldungen


# 1 Vorbereitung
F.TREND = "ema"
check("Vergleich EMA: Trend am letzten H1-Schluss ist long", int(F.trend_arr(H1)[-1]) == 1)
F.TREND = "gaps"
check("Trend nach respektierter H1-Luecke: Ausbruch allein ergibt noch keinen Trend", int(F.trend_arr(H1)[-1]) == 0)
z = bull_h1(zonen(OFFEN))
check("eine bullische 1H-Zone 129 bis 133,2 gefunden", len(z) == 1 and abs(z[0]["hi"] - 133.2) < 1e-6)
check("Schluessel der Zone ist stabil", len(z) == 1 and z[0]["key"] == K)
check("Status offen, wenn nicht beruehrt", status(OFFEN) == "offen")
check("Status gehalten, wenn beruehrt und nicht gebrochen", status(BERUEHRT) == "gehalten")
check("Status gebrochen, wenn 5M-Schluss unter der Unterkante", status(GEBROCHEN) == "gebrochen")
check("nach 72 Stunden keine Zone mehr", status(LANG) is None)

# 2 Ereignisse
m, neu = lauf(None, BERUEHRT)
check("erster Lauf sendet nichts, speichert aber den Stand", sammeln(m) == [] and neu.get(K) == "gehalten")

m, _ = lauf({}, OFFEN)
check("neue Zone wird gemeldet", len(sammeln(m)) == 1 and m[0].startswith("Neue 1H-FVG bullisch (Gold)"))
check("neue Meldung sagt: noch nicht beruehrt", len(m) == 1 and "noch nicht berührt" in m[0])

m, _ = lauf({}, GEBROCHEN)
check("schon gebrochen, nie gesehen: keine Meldung", sammeln(m) == [])

m, _ = lauf({K: "offen"}, BERUEHRT)
check("Beruehrung offen -> gehalten: eine Meldung", len(sammeln(m)) == 1 and "wurde berührt" in m[0])

m, _ = lauf({K: "gehalten"}, GEBROCHEN)
check("Bruch gehalten -> gebrochen: eine Meldung", len(sammeln(m)) == 1 and "ist gebrochen" in m[0])

m, _ = lauf({K: "offen"}, GEBROCHEN)
check("Bruch direkt aus offen: eine Meldung", len(sammeln(m)) == 1 and "ist gebrochen" in m[0])

m, _ = lauf({K: "gehalten"}, BERUEHRT)
check("kein Status-Wechsel, keine Meldung", sammeln(m) == [])

m, neu = lauf({K: "offen"}, BERUEHRT, trend=-1)
check("Trend short: bullische Zone wird nicht gemeldet, Stand aber aktualisiert",
      sammeln(m) == [] and neu.get(K) == "gehalten")

m, _ = lauf({K: "offen"}, BERUEHRT, trend=0)
check("Trend neutral: keine Meldung", sammeln(m) == [])

m, _ = lauf({}, LANG)
check("abgelaufene Zone: keine Meldung", sammeln(m) == [])

# 3 Texte
check("Richtung und Markt im Text", "1H-FVG bullisch (Gold)" in M.text(
    {"tf": "H1", "sign": 1, "markt": "Gold", "lo": 129.0, "hi": 133.2, "known": KNOWN, "status": "gehalten"},
    "beruehrt"))
t_baer = M.text({"tf": "4H", "sign": -1, "markt": "Nasdaq 100", "lo": 20100.0, "hi": 20150.5,
                 "known": KNOWN, "status": "offen"}, "neu")
check("baerische 4H-Zone mit Zone und Status", "4H-FVG bärisch (Nasdaq 100)" in t_baer
      and "Zone: 20100.00 bis 20150.50" in t_baer and "noch nicht berührt" in t_baer)
check("Preisformat: grosse Zahlen zwei Stellen, kleine fuenf", M.preis(4523.456) == "4523.46"
      and M.preis(0.71234) == "0.71234")
VERBOTEN = ("Einstieg", "Stop", "Ziel", "kauf", "verkauf", "suche", "long", "short", "Long", "Short")
check("keine Handlungswoerter in den Meldungen",
      not any(w in t for t in alle_texte for w in VERBOTEN))

# 3b Nur fertige Kerzen: laufende Stunde und unfertige 4H-Bloecke zaehlen nicht
def zonen_zu(jetzt, h1=H1):
    return M.zonen_jetzt(kerzen(FLACH, T0, 300), h1, "gold", "Gold", jetzt=jetzt)


mitten_in_59 = T0 + 59 * 3600 + 1800          # die dritte 1H-Kerze laeuft noch
nach_59 = T0 + 60 * 3600 + 1                  # die dritte 1H-Kerze ist fertig
check("1H-Zone fehlt, solange ihre dritte Kerze noch laeuft", bull_h1(zonen_zu(mitten_in_59)) == [])
check("1H-Zone erscheint, sobald ihre dritte Kerze fertig ist", len(bull_h1(zonen_zu(nach_59))) == 1)

# 4H: drei Bloecke zu je vier 1H-Kerzen. Block 2 liefert die Gegenkante (Tief 124 ueber Hoch 101).
S4 = 472224 * 3600                             # Anfang eines 4H-Blocks
H4 = kerzen([(100, 101, 99.5, 100.5)] * 4 + [(110, 120, 109, 119)] * 4 + [(125, 130, 124, 129)] * 4, S4, 3600)
M5_4 = kerzen([(128.0, 128.0, 128.0, 128.0)] * 144, S4, 300)


def zone_4h(jetzt):
    return [z for z in M.zonen_jetzt(M5_4, H4, "gold", "Gold", jetzt=jetzt)
            if z["tf"] == "4H" and z["sign"] == 1 and abs(z["lo"] - 101) < 1e-6]


mitte_block3 = S4 + 11 * 3600 + 1800           # im letzten 4H-Block fehlt noch eine Stunde
nach_block3 = S4 + 12 * 3600 + 1               # der letzte 4H-Block ist vollstaendig
check("4H-Zone fehlt, solange der letzte 4H-Block unvollstaendig ist", zone_4h(mitte_block3) == [])
check("4H-Zone erscheint, sobald der 4H-Block vollstaendig ist", len(zone_4h(nach_block3)) == 1)

# 4 Stand-Datei: ohne Zeitstempel, damit nur echte Aenderungen committet werden
with tempfile.TemporaryDirectory() as d:
    pfad = os.path.join(d, "stand.json")
    M.stand_speichern({K: "offen"}, pfad)
    with open(pfad, encoding="utf-8") as f:
        inhalt = json.load(f)
    check("Stand-Datei enthaelt nur die Zonen", inhalt == {"zonen": {K: "offen"}})

# 5 FVG-SETUP (1H-Regel). 5M-Kerzen nach den 720 flachen: Beruehrung der Zone (Tief 132,5), Sweep (Tief 127,5,
# Schluss 133), Displacement (Schluss 139,5, neue FVG 133,5 bis 134), Einstieg als Limit bei 134 gefuellt.
SETUP_PFAD = [
    (137, 138, 135, 136), (137, 138, 135, 136),      # Zone wird noch nicht beruehrt
    (136, 136, 132.5, 134), (134, 135, 133.5, 135),  # Beruehrung
    (133, 133.5, 127.5, 133),                        # Sweep
    (133.5, 140, 133.2, 139.5),                      # Displacement
    (139.5, 145, 134, 144),                          # Kerze mit Gap nach oben
    (144, 145, 133.8, 134.5),                        # Fuellung des Limits bei 134
]
M5S = kerzen(FLACH + SETUP_PFAD, T0, 300)
FILL = int(M5S["t"][727])                            # Zeit der Fuellungskerze


def setups(M5x, trend, jetzt):
    return M.setups_jetzt(M5x, H1, "gold", "Gold", trend, jetzt=jetzt)


S = setups(M5S, 1, FILL + 301)
check("ein FVG-Setup gefunden", len(S) == 1)
check("Setup: Einstieg 134, Stop 127,5, Ziel 1R 140,5",
      len(S) == 1 and abs(S[0]["entry"] - 134) < 1e-6 and abs(S[0]["stop"] - 127.5) < 1e-6
      and abs(S[0]["ziel"] - 140.5) < 1e-6)
check("Setup: Zeit ist die Fuellungskerze", len(S) == 1 and S[0]["t_fill"] == FILL)
check("Setup nur bei Trend long, nicht bei neutral oder short",
      setups(M5S, 0, FILL + 301) == [] and setups(M5S, -1, FILL + 301) == [])
check("kein Setup, solange der Einstieg nicht gefuellt ist", setups(M5S, 1, FILL + 299) == [])
S_kurz = M.setups_jetzt(F.flip(M5S, -1), F.flip(H1, -1), "gold", "Gold", -1, jetzt=FILL + 301)
check("gespiegelt (Short): Einstieg -134, Stop -127,5, Ziel -140,5",
      len(S_kurz) == 1 and abs(S_kurz[0]["entry"] + 134) < 1e-6 and abs(S_kurz[0]["stop"] + 127.5) < 1e-6
      and abs(S_kurz[0]["ziel"] + 140.5) < 1e-6)

m0, neu0 = M.setup_meldungen(None, S, jetzt=FILL + 301)
check("erster Lauf sendet keine Setups, speichert aber den Stand", m0 == [] and len(neu0) == 1)
m1, _ = M.setup_meldungen({}, S, jetzt=FILL + 301)
check("neues Setup: genau eine Meldung", len(m1) == 1)
check("Setup-Meldung ist klar als FVG-SETUP erkennbar, ohne OB-Kennzeichen",
      len(m1) == 1 and m1[0].startswith("🔷 FVG-SETUP 1H") and "Kein Orderblock" in m1[0]
      and "EINSTIEG" not in m1[0] and "🚨" not in m1[0] and "🟢" not in m1[0] and "🔴" not in m1[0])
check("Setup-Meldung nennt Einstieg, Stop und Ziel 1R",
      len(m1) == 1 and "Einstieg: 134.00" in m1[0] and "Stop: 127.50" in m1[0] and "Ziel 1R: 140.50" in m1[0])
m2, _ = M.setup_meldungen({S[0]["key"]: FILL}, S, jetzt=FILL + 301)
check("dasselbe Setup wird nicht noch einmal gemeldet", m2 == [])
m3, _ = M.setup_meldungen({}, S, jetzt=FILL + 3 * 3600)
check("Setup, dessen Einstieg mehr als 2 Stunden zurueckliegt: keine Meldung", m3 == [])

print("ALLE TESTS OK" if FEHLER == 0 else f"{FEHLER} TEST(S) FEHLGESCHLAGEN")
sys.exit(1 if FEHLER else 0)
