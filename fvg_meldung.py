"""FVG-Meldungen per Telegram. Nur Zonen-Ereignisse: keine Einstiege, keine Stops, keine Ziele.

Gemeldet werden 1H- und 4H-FVGs in Richtung des H1-Trends (Trend long: bullische, Trend short: baerische):
  - neue FVG (noch nicht beruehrt)
  - Beruehrung: offen -> gehalten
  - Bruch: offen oder gehalten -> gebrochen
Verfallen (72 Stunden) wird nicht gemeldet.
Nur fertige Kerzen zaehlen: eine laufende 1H-Kerze oder ein 4H-Block mit fehlender Stunde wird noch nicht
beruecksichtigt, weil sich die Zone dann noch aendern kann.

Lauf: Workflow fvg-meldung.yml, alle 15 Minuten. Stand in docs/fvg_meldungen.json.
Der erste Lauf (noch keine Stand-Datei) speichert nur den Stand und sendet nichts.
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
NUR_MARKTE = ("gold", "us100")
TAGE_M5 = (30, 14)     # Tage Historie, wie viel die Zonen-Pruefung braucht (72 Stunden plus Warmlauf)
TAGE_H1 = (60, 30)
ZONEN_TF = {"H1": 3600, "4H": 14400}
RICHTUNG = {1: "bullisch", -1: "bärisch"}
ZEITRAHMEN_NAME = {"H1": "1H", "4H": "4H"}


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


def text(z, art):
    kopf = f"{ZEITRAHMEN_NAME[z['tf']]}-FVG {RICHTUNG[z['sign']]} ({z['markt']})"
    zone = f"Zone: {preis(z['lo'])} bis {preis(z['hi'])}"
    if art == "neu":
        stand = "noch nicht berührt" if z["status"] == "offen" else "berührt, noch nicht gebrochen"
        return f"Neue {kopf}\n{zone}\nBekannt seit: {F.fmt(z['known'])} (Rom)\nStatus: {stand}"
    if art == "beruehrt":
        return f"{kopf} wurde berührt\n{zone}\nNoch nicht gebrochen."
    return f"{kopf} ist gebrochen\n{zone}"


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


def stand_laden():
    if not os.path.exists(STAND):
        return None
    with open(STAND, encoding="utf-8") as f:
        return json.load(f).get("zonen", {})


def stand_speichern(zonen, pfad=STAND):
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
    h = F.login()
    alle, trend = [], {}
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

    meldungen, neu = ereignisse(alt, alle, trend)
    print(f"Trend: {trend}, gültige Zonen: {len(neu)}, Meldungen: {len(meldungen)}", flush=True)

    if a.trocken:
        for m in meldungen:
            print(m + "\n---", flush=True)
        return

    token, chat = os.environ["TELEGRAM_BOT_TOKEN"], os.environ["TELEGRAM_CHAT_ID"]
    for m in meldungen:
        senden(m, token, chat)
    stand_speichern(neu)
    print("Stand gespeichert", flush=True)


if __name__ == "__main__":
    main()
