"""STC-Farbwechsel + EMA200 auf 1H - Telegram-Alarm fuer Gold und Nasdaq 100 (Capital.com Demo).

Eigenes Skript, getrennt vom Orderblock-Bot (signal_check.py) und von den Backtests.
Liest nur Kurse, schickt hoechstens eine Telegram-Nachricht pro Markt und Lauf, aendert keinen
Live-Bot und committet nichts. Die Meldungen beginnen mit "STC-TEST (Demo)", damit sie sich von
den Orderblock-Meldungen im selben Chat unterscheiden.

Secrets nur als Umgebungsvariablen (GitHub-Secrets). Sie werden nie ausgegeben, auch nicht in Fehlermeldungen:
  CAPITAL_API_KEY, CAPITAL_IDENTIFIER, CAPITAL_PASSWORD, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

REGEL (Long; Short spiegelbildlich), dieselbe wie in video_backtest.py:
  Kerze k ist die letzte abgeschlossene 1H-Kerze. Sie ist weiss (STC steigt), Kerze k-1 ist blau,
  und der Schlusskurs liegt ueber EMA200. Short: k blau, k-1 weiss, Schlusskurs unter EMA200.
  Regel-Einstieg: Schlusskurs von k (Mittelkurs, ohne Spread).
  Stop: Tief der blauen Kerzen direkt vor k (Short: Hoch der weissen). Ziel: 2R.
  ATR-Filter (Stop hoechstens 3 x ATR14) wird nur angezeigt, ist keine Bedingung der Meldung.
  Eine Meldung kommt nur, wenn die Kerze hoechstens --fenster Minuten geschlossen hat.

AUFRUF
  python stc_alarm.py                                  Capital.com abrufen, Telegram bei frischem Signal
  python stc_alarm.py --trocken                        nur ausgeben, nichts senden
  python stc_alarm.py --offline PFAD --jetzt EPOCHE    Pruefung mit Datei im Format docs/data.json
Schalter:
  --stc       Zyklus/schnell/langsam/Glaettung, Standard 12/26/50/0.5 (Chart des Nutzers).
              Die Reihenfolge der Legende ist angenommen, nicht bestaetigt.
  --fenster   Minuten, Standard 75. Bei stuendlichem Lauf kommt jede Kerze genau einmal durch.
"""
import os
import sys
import argparse
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import video_backtest as V  # noqa: E402
import ha_backtest as hb  # noqa: E402

ROM = ZoneInfo("Europe/Rome")
STC_STANDARD = "12/26/50/0.5"
FENSTER_STANDARD = 75
TAGE_ABRUF = 90            # genug fuer EMA200 und STC-Einlaufphase
KERZE_SEK = 3600
R_ZIEL = 2.0
KOPF = "STC-TEST (Demo)"
HINWEIS = "Kein Orderblock. Regel-Auswertung, keine Empfehlung."


def setze_stc(text):
    """Setzt die STC-Werte im Modul video_backtest (wie video_backtest.py --stc)."""
    V.STC_ZYKLUS, V.STC_SCHNELL, V.STC_LANGSAM, V.STC_GLAETTUNG = V.parse_stc(text)
    return V.STC_ZYKLUS, V.STC_SCHNELL, V.STC_LANGSAM, V.STC_GLAETTUNG


def fmt(x):
    """Preis mit deutschem Format: 3566.4 -> '3.566,40'."""
    return f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def signal_bei(P, k):
    """+1 Long, -1 Short, 0 kein Signal an Kerze k. Dieselben Bedingungen wie video_backtest.signale."""
    if k < V.WARM or k < 1:
        return 0
    if P["gruen"][k] and P["rot"][k - 1] and P["c"][k] > P["ema"][k]:
        return 1
    if P["rot"][k] and P["gruen"][k - 1] and P["c"][k] < P["ema"][k]:
        return -1
    return 0


def letzte_kerze(P):
    """Index der letzten abgeschlossenen Kerze."""
    return len(P["c"]) - 1


def plan(P, k, sign):
    """Regel-Einstieg, Stop, Ziel und ATR-Filter an Kerze k. None, wenn kein Stop bestimmbar ist."""
    lage = V.gegenbewegung(P, k, sign)
    if lage is None:
        return None
    a, b = lage
    entry = float(P["c"][k])
    if sign == 1:
        stop = float(np.min(P["l"][a:b + 1]))
        risiko = entry - stop
    else:
        stop = float(np.max(P["h"][a:b + 1]))
        risiko = stop - entry
    if not risiko > 0:
        return None
    at = float(P["at"][k])
    return {
        "entry": entry,
        "stop": stop,
        "risiko": risiko,
        "ziel": entry + sign * R_ZIEL * risiko,
        "atr_ok": bool(np.isfinite(at) and risiko <= hb.MAX_RISK_ATR * at),
    }


def frisch(t_start, jetzt, fenster_min):
    """True, wenn die Kerze mit Start t_start hoechstens fenster_min Minuten vor jetzt geschlossen hat."""
    alter = jetzt - (t_start + KERZE_SEK)
    return 0 <= alter <= fenster_min * 60


def kerzen_text(t_start):
    """'24.12.2026 14:00-15:00' in Rom-Zeit."""
    a = datetime.fromtimestamp(t_start, tz=ROM)
    e = datetime.fromtimestamp(t_start + KERZE_SEK, tz=ROM)
    return f"{a:%d.%m.%Y %H:%M}–{e:%H:%M}"


def nachricht(name, sign, t_start, pl, ema_wert):
    richtung = "LONG" if sign == 1 else "SHORT"
    farbe = "blau → weiß, Kurs über EMA200" if sign == 1 else "weiß → blau, Kurs unter EMA200"
    zeilen = [
        f"{KOPF} · {name} · 1H",
        f"{richtung}: STC {farbe}",
        f"Kerze {kerzen_text(t_start)} (Rom)",
        f"EMA200 an der Kerze: {fmt(ema_wert)}",
    ]
    if pl is None:
        zeilen.append("Kein Stop bestimmbar (keine Gegenbewegung vor der Kerze). Im Test kein Trade.")
    else:
        zeilen += [
            f"Regel-Einstieg (Schluss, Mittelkurs): {fmt(pl['entry'])}",
            f"Stop (Gegenbewegung): {fmt(pl['stop'])} · Abstand {fmt(pl['risiko'])}",
            f"Ziel 2R: {fmt(pl['ziel'])}",
            "Zeitlimit: 24 Kerzen (1 Tag)",
            f"ATR-Filter (Stop ≤ 3 × ATR): {'ja' if pl['atr_ok'] else 'nein'}",
        ]
    zeilen.append("Preise ohne Spread.")
    zeilen.append(HINWEIS)
    return "\n".join(zeilen)


def sende(text):
    """Schickt eine Nachricht. Fehler ohne Token: die URL enthaelt den Token und wird nie ausgegeben."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat:
        raise RuntimeError("TELEGRAM_BOT_TOKEN oder TELEGRAM_CHAT_ID fehlt (GitHub-Secret)")
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat, "text": text}, timeout=20)
    except requests.RequestException as e:
        raise RuntimeError(f"Telegram nicht erreichbar ({type(e).__name__})") from None
    if r.status_code != 200:
        raise RuntimeError(f"Telegram antwortete mit HTTP {r.status_code}")
    return True


def laufe(daten, jetzt, fenster_min, trocken):
    """Prueft je Markt die letzte abgeschlossene 1H-Kerze. Gibt die Meldungen zurueck."""
    namen = {k: n for k, n, _ in hb.MARKTE}
    meldungen = []
    for key, F_alle in daten.items():
        if "H1" not in F_alle:
            continue
        name = namen.get(key, key)
        F = F_alle["H1"]
        P = V.vorbereiten(F, "stc")
        k = letzte_kerze(P)
        farbe = "weiß" if P["gruen"][k] else ("blau" if P["rot"][k] else "ohne Richtung")
        t = int(F["t"][k])
        print(f"{name}: letzte abgeschlossene Kerze {kerzen_text(t)} (Rom), STC {farbe}, "
              f"Schluss {fmt(P['c'][k])}, EMA200 {fmt(P['ema'][k])}")
        s = signal_bei(P, k)
        if s == 0:
            continue
        if not frisch(t, jetzt, fenster_min):
            print(f"  Signal, aber nicht frisch (Fenster {fenster_min} Min.): keine Meldung")
            continue
        text = nachricht(name, s, t, plan(P, k, s), float(P["ema"][k]))
        if trocken:
            print(text)
        else:
            sende(text)
        meldungen.append(text)
    return meldungen


def main(argv=None):
    ap = argparse.ArgumentParser(description="STC-Farbwechsel + EMA200, 1H, Telegram-Alarm (Demo)")
    ap.add_argument("--stc", default=STC_STANDARD, help="Zyklus/schnell/langsam/Glaettung, Standard 12/26/50/0.5")
    ap.add_argument("--fenster", type=int, default=FENSTER_STANDARD, help="Frisch-Fenster in Minuten")
    ap.add_argument("--trocken", action="store_true", help="nur ausgeben, nichts senden")
    ap.add_argument("--offline", default=None, help="Datei im Format docs/data.json statt Abruf")
    ap.add_argument("--jetzt", type=float, default=None, help="Zeitpunkt als Unix-Sekunden (Standard: jetzt)")
    args = ap.parse_args(argv)
    try:
        setze_stc(args.stc)
    except ValueError as e:
        ap.error(str(e))
    if args.fenster < 1:
        ap.error("--fenster muss mindestens 1 sein")
    jetzt = args.jetzt if args.jetzt is not None else time.time()

    if args.offline:
        alle = hb.load_offline(args.offline)
        daten = {k: {"H1": v["H1"]} for k, v in alle.items() if "H1" in v}
    else:
        h = hb.login()
        daten = {}
        for key, name, cands in hb.MARKTE:
            epic = hb.resolve(h, cands)
            if epic is None:
                print(f"{name}: Markt nicht gefunden", file=sys.stderr)
                continue
            daten[key] = {"H1": hb.fetch(h, epic, "H1", TAGE_ABRUF)}

    meldungen = laufe(daten, jetzt, args.fenster, args.trocken)
    if not args.trocken:
        print(f"{len(meldungen)} Meldung(en) gesendet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
