"""FVG-Meldungen per Telegram. Zwei Arten, klar getrennt:

1. FVG-Zonen (wie bisher): neue, beruehrte und gebrochene 1H- und 4H-FVGs in Richtung des H1-Trends.
   Nur Zonen-Ereignisse: keine Einstiege, keine Stops, keine Ziele.
2. FVG-SETUP (neu): die 1H-Regel wie im Backtest. Gemeldet wird, wenn der Einstieg gefuellt ist
   (Limit an der Oberkante der 5M-FVG). Jede Setup-Meldung beginnt mit "🔷 FVG-SETUP 1H" und sagt
   "Kein Orderblock". Die Orderblock-Meldungen des Bots (signal_check.py) beginnen mit "🚨 EINSTIEG"
   bzw. mit 🟢 oder 🔴. Beide Arten erkennt man so auf den ersten Blick.

Gemeldet werden 1H- und 4H-FVGs in Richtung des H1-Trends (Trend long: bullische, Trend short: baerische):
  - neue FVG (noch nicht beruehrt)
  - Beruehrung: offen -> gehalten
  - Bruch: offen oder gehalten -> gebrochen
Verfallen (72 Stunden) wird nicht gemeldet.
Nur fertige Kerzen zaehlen: eine laufende 1H-Kerze oder ein 4H-Block mit fehlender Stunde wird noch nicht
beruecksichtigt, weil sich die Zone dann noch aendern kann.

Lauf: Workflow fvg-meldung.yml, alle 15 Minuten. Stand in docs/fvg_meldungen.json (Zonen) und
docs/fvg_setups.json (Setups). Der erste Lauf (noch keine Stand-Datei) speichert nur den Stand und sendet nichts.
Probelauf ohne Telegram: python fvg_meldung.py --trocken
Offline-Test ohne Netz und ohne Telegram: python3 -I fvg_meldung_test.py
"""
import os
import sys
import json
import argparse
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fvg_strategie as F  # noqa: E402

STAND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "fvg_meldungen.json")
STAND_SETUPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "fvg_setups.json")
NUR_MARKTE = ("gold", "us100")
TAGE_M5 = (30, 14)     # Tage Historie, wie viel die Zonen-Pruefung braucht (72 Stunden plus Warmlauf)
TAGE_H1 = (60, 30)
ZONEN_TF = {"H1": 3600, "4H": 14400}
RICHTUNG = {1: "bullisch", -1: "bärisch"}
ZEITRAHMEN_NAME = {"H1": "1H", "4H": "4H"}
SETUP_MAX_ALTER = 2 * 3600   # ein Setup wird nur gemeldet, wenn der Einstieg hoechstens 2 Stunden zurueckliegt


def preis(p):
    return f"{p:.2f}" if p >= 10 else f"{p:.5f}"


def abgeschlossen(A, sec, jetzt):
    """Nur Kerzen, deren Zeitspanne bei 'jetzt' schon vorbei ist. Eine laufende Kerze kann sich noch aendern."""
    fertig = (A["t"] + sec) <= jetzt
    return {k: v[fertig] for k, v in A.items()}


def zonen_jetzt(M5, H1, markt_key, markt_name, jetzt=None):
    """Alle gueltigen FVGs auf 1H und 4H mit Status. Pruefung wie im Backtest:
    auf 5M bei 1H-Zonen, auf 15M bei 4H-Zonen. Status: offen, gehalten, gebrochen.
    Nur fertige Kerzen bei 'jetzt' (Standard: jetzt): 5M, 15M, 1H und 4H."""
    jetzt = time.time() if jetzt is None else jetzt
    M5 = abgeschlossen(M5, 300, jetzt)
    H1 = abgeschlossen(H1, 3600, jetzt)
    if len(M5["t"]) == 0 or len(H1["t"]) == 0:
        return []
    t_end = int(M5["t"][-1])
    t0 = int(M5["t"][0])
    basis = {"H1": M5, "4H": abgeschlossen(F.agg(M5, 900, 3), 900, jetzt)}
    zeitrahmen = {"H1": H1, "4H": abgeschlossen(F.agg(H1, 14400, 3), 14400, jetzt)}
    out = []
    for tf in ("H1", "4H"):
        for sign in (1, -1):
            Mf = F.prep_m5(F.flip(basis[tf], sign))
            for lo, hi, known in F.find_gaps(F.flip(zeitrahmen[tf], sign), ZONEN_TF[tf]):
                if known < t0 or known + F.ZONE_AGE <= t_end:
                    continue                      # Status unbekannt oder schon verfallen
                status = F.gap_status(Mf, lo, hi, known, t_end)
                zlo, zhi = (lo, hi) if sign == 1 else (-hi, -lo)
                out.append({"key": f"{markt_key}|{tf}|{sign}|{known}", "markt": markt_name,
                            "markt_key": markt_key, "tf": tf, "sign": sign,
                            "lo": zlo, "hi": zhi, "known": known, "status": status})
    return out


def setups_jetzt(M5, H1, markt_key, markt_name, trend_wert, jetzt=None):
    """FVG-Setups nach der 1H-Regel (wie in fvg_strategie.py): nur 1H-Zonen in Trendrichtung, nur fertige Kerzen.
    Ein Setup gilt, sobald der Einstieg (Limit an der Oberkante der 5M-FVG) gefuellt ist.
    Preise wieder in echter Richtung: Einstieg, Stop (Extrem des Sweeps), Ziel bei 1R."""
    jetzt = time.time() if jetzt is None else jetzt
    M5 = abgeschlossen(M5, 300, jetzt)
    H1 = abgeschlossen(H1, 3600, jetzt)
    if len(M5["t"]) == 0 or len(H1["t"]) == 0 or trend_wert == 0:
        return []
    t_end = int(M5["t"][-1])
    t0 = int(M5["t"][0])
    out = []
    for sign in (1, -1):
        if sign != trend_wert:
            continue
        Mf = F.prep_m5(F.flip(M5, sign))
        for lo, hi, known in F.find_gaps(F.flip(H1, sign), 3600):
            if known < t0 or known + F.ZONE_AGE <= t_end:
                continue
            zlo, zhi = (lo, hi) if sign == 1 else (-hi, -lo)
            for s in F.find_setups(Mf, lo, hi, known):
                e = sign * s["entry"]
                out.append({
                    "key": f"{markt_key}|SETUP|{sign}|{known}|{int(M5['t'][s['s']])}",
                    "markt": markt_name, "markt_key": markt_key, "sign": sign,
                    "lo": zlo, "hi": zhi, "known": known,
                    "t_fill": int(M5["t"][s["k"]]),
                    "entry": e, "stop": sign * s["sl"], "R": s["R"], "ziel": e + sign * s["R"],
                })
    return out


def text(z, art):
    kopf = f"{ZEITRAHMEN_NAME[z['tf']]}-FVG {RICHTUNG[z['sign']]} ({z['markt']})"
    zone = f"Zone: {preis(z['lo'])} bis {preis(z['hi'])}"
    if art == "neu":
        stand = "noch nicht berührt" if z["status"] == "offen" else "berührt, noch nicht gebrochen"
        return f"Neue {kopf}\n{zone}\nBekannt seit: {F.fmt(z['known'])} (Rom)\nStatus: {stand}"
    if art == "beruehrt":
        return f"{kopf} wurde berührt\n{zone}\nNoch nicht gebrochen."
    return f"{kopf} ist gebrochen\n{zone}"


def text_setup(s):
    richtung = "Long" if s["sign"] == 1 else "Short"
    return (f"🔷 FVG-SETUP 1H · {s['markt']} · {richtung}\n"
            f"Kein Orderblock. Regel-Auswertung, keine Empfehlung.\n"
            f"Einstieg (Limit) gefüllt um {F.fmt(s['t_fill'])} (Rom)\n"
            f"Einstieg: {preis(s['entry'])}\n"
            f"Stop: {preis(s['stop'])} (Extrem des Sweeps)\n"
            f"Ziel 1R: {preis(s['ziel'])} (Risiko 1R: {preis(s['R'])})\n"
            f"1H-Zone: {preis(s['lo'])} bis {preis(s['hi'])}")


def ereignisse(alt, zonen, trend):
    """alt: Stand des letzten Laufs {key: status}, None beim ersten Lauf.
    trend: {markt_key: 1, -1 oder 0}. Meldungen nur fuer Zonen in Trendrichtung.
    Gibt (Meldungen, neuer Stand) zurueck. Der Stand enthaelt alle Zonen, auch die ohne Meldung."""
    neu = {z["key"]: z["status"] for z in zonen}
    if alt is None:
        return [], neu
    meldungen = []
    for z in zonen:
        if z["sign"] != trend.get(z["markt_key"], 0):
            continue
        vorher, jetzt = alt.get(z["key"]), z["status"]
        if vorher == jetzt:
            continue
        if vorher is None:
            if jetzt != "gebrochen":              # schon gebrochen, bevor wir sie gesehen haben: still
                meldungen.append(text(z, "neu"))
        elif vorher == "offen" and jetzt == "gehalten":
            meldungen.append(text(z, "beruehrt"))
        elif vorher in ("offen", "gehalten") and jetzt == "gebrochen":
            meldungen.append(text(z, "gebrochen"))
    return meldungen, neu


def setup_meldungen(alt, setups, jetzt=None):
    """alt: Stand des letzten Laufs {key: Zeit der Einstiegsfuellung}, None beim ersten Lauf (dann nur speichern).
    Jedes Setup wird nur einmal gemeldet, und nur wenn der Einstieg hoechstens SETUP_MAX_ALTER zurueckliegt.
    Gibt (Meldungen, neuer Stand) zurueck."""
    jetzt = time.time() if jetzt is None else jetzt
    neu = {s["key"]: s["t_fill"] for s in setups}
    if alt is None:
        return [], neu
    meldungen = [text_setup(s) for s in setups
                 if s["key"] not in alt and s["t_fill"] >= jetzt - SETUP_MAX_ALTER]
    return meldungen, neu


def stand_laden(pfad=STAND):
    if not os.path.exists(pfad):
        return None
    with open(pfad, encoding="utf-8") as f:
        return json.load(f).get("zonen", {})


def stand_speichern(zonen, pfad=STAND):
    """Speichert {"zonen": ...} (auch fuer die Setups, im selben Format)."""
    os.makedirs(os.path.dirname(pfad), exist_ok=True)
    with open(pfad + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"zonen": zonen}, f, ensure_ascii=False, indent=1, sort_keys=True)
    os.replace(pfad + ".tmp", pfad)


def senden(nachricht, token, chat):
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      json={"chat_id": chat, "text": nachricht}, timeout=20)
    r.raise_for_status()


def holen(h, ep, tf, tage_liste):
    """Historie in der laengsten Form holen, die die API liefert."""
    for tage in tage_liste:
        try:
            return F.fetch(h, ep, tf, tage)
        except Exception as e:
            print(f"{tf} {tage} Tage: {e}", flush=True)
    raise RuntimeError(f"{tf}: keine Daten")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trocken", action="store_true", help="nur anzeigen: nichts senden, nichts speichern")
    a = ap.parse_args()

    alt = stand_laden()
    alt_setups = stand_laden(STAND_SETUPS)
    h = F.login()
    alle, trend, setups = [], {}, []
    for key, name, cands in F.MARKTE:
        if key not in NUR_MARKTE:
            continue
        ep = F.resolve(h, cands)
        if not ep:
            sys.exit(f"{name}: kein Epic gefunden, nichts gesendet")
        M5 = holen(h, ep, "M5", TAGE_M5)
        H1 = holen(h, ep, "H1", TAGE_H1)
        trend[key] = int(F.trend_arr(H1)[-1])
        alle.extend(zonen_jetzt(M5, H1, key, name))
        setups.extend(setups_jetzt(M5, H1, key, name, trend[key]))

    meldungen, neu = ereignisse(alt, alle, trend)
    setup_m, neu_setups = setup_meldungen(alt_setups, setups)
    print(f"Trend: {trend}, gültige Zonen: {len(neu)}, Meldungen: {len(meldungen)}, "
          f"FVG-Setups neu: {len(setup_m)}", flush=True)

    if a.trocken:
        for m in meldungen + setup_m:
            print(m + "\n---", flush=True)
        return

    token, chat = os.environ["TELEGRAM_BOT_TOKEN"], os.environ["TELEGRAM_CHAT_ID"]
    for m in meldungen + setup_m:
        senden(m, token, chat)
    stand_speichern(neu)
    stand_speichern(neu_setups, STAND_SETUPS)
    print("Stand gespeichert", flush=True)


if __name__ == "__main__":
    main()
