"""Offline-Pruefung fuer stc_alarm.py (ohne Netz, ohne Telegram, ohne Capital.com).

Aufruf:  python3 -I stc_alarm_test.py     (im selben Ordner wie stc_alarm.py, video_backtest.py, ha_backtest.py)
Telegram und Capital.com werden hier nur vorgetaeuscht. Echte Secrets werden nicht gelesen.
"""
import os
import sys
import json
import tempfile

import numpy as np
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import video_backtest as V  # noqa: E402
import ha_backtest as hb  # noqa: E402
import stc_alarm as A  # noqa: E402

FEHLER = []
ANZAHL = [0]
FAKE_TOKEN = "TEST-TOKEN-NICHT-ECHT-12345"


def check(name, bedingung, info=""):
    ANZAHL[0] += 1
    if not bedingung:
        FEHLER.append(f"{name} {info}")
        print("FEHLER:", name, info)


def zufalls_serie(n, seed, start=3500.0, vol=3.0):
    rng = np.random.default_rng(seed)
    p = start + np.cumsum(rng.normal(0, vol, n))
    o = np.concatenate(([p[0]], p[:-1]))
    h = np.maximum(o, p) + np.abs(rng.normal(0, vol * 0.5, n))
    l = np.minimum(o, p) - np.abs(rng.normal(0, vol * 0.5, n))
    return {"o": o, "h": h, "l": l, "c": p}


def stueck(F, a, b):
    return {k: v[a:b] for k, v in F.items()}


def tests_stc_standard():
    A.setze_stc("12/26/50/0.5")
    check("setze_stc setzt die Chart-Werte", (V.STC_ZYKLUS, V.STC_SCHNELL, V.STC_LANGSAM, V.STC_GLAETTUNG) == (12, 26, 50, 0.5))
    A.setze_stc("12/26/50/0,5")
    check("setze_stc akzeptiert Komma", V.STC_GLAETTUNG == 0.5)
    try:
        A.setze_stc("12/26/50")
        check("setze_stc lehnt drei Werte ab", False)
    except ValueError:
        check("setze_stc lehnt drei Werte ab", True)
    A.setze_stc("12/26/50/0.5")


def tests_signal_gleich_backtest():
    tests_stc_standard()
    F = zufalls_serie(900, seed=3)
    P = V.vorbereiten(F, "stc")
    n = len(P["c"])
    alle_bt = {(k, s) for k, s in V.signale(P)}
    alle_alarm = set()
    for k in range(V.WARM, n):
        s = A.signal_bei(P, k)
        if s != 0:
            alle_alarm.add((k, s))
    # Der Backtest prueft nur k < n-1 (er braucht die naechste Kerze); der Alarm prueft alle Kerzen.
    alle_alarm_ohne_letzte = {(k, s) for k, s in alle_alarm if k < n - 1}
    check("Signal-Bedingungen gleich wie im Backtest", alle_bt == alle_alarm_ohne_letzte,
          f"bt={len(alle_bt)} alarm={len(alle_alarm_ohne_letzte)}")
    check("Testdaten enthalten Signale", len(alle_bt) > 0, str(len(alle_bt)))
    return F, P, alle_bt


def tests_letzte_kerze_abgeschnitten():
    F, P, alle_bt = tests_signal_gleich_backtest()
    n = len(P["c"])
    ok = True
    geprueft = 0
    for k, s in sorted(alle_bt)[:6]:
        # Abschneiden bei k: dann ist k die letzte abgeschlossene Kerze. STC und EMA sind kausal,
        # die Werte bis k muessen unveraendert bleiben.
        F2 = stueck(F, 0, k + 1)
        P2 = V.vorbereiten(F2, "stc")
        same = np.array_equal(P2["stc"][:k + 1], P["stc"][:k + 1]) and np.allclose(P2["ema"][:k + 1], P["ema"][:k + 1])
        ok = ok and same and A.letzte_kerze(P2) == k and A.signal_bei(P2, k) == s
        geprueft += 1
    check("Abschneiden bei k: gleiche Werte und gleiches Signal", ok and geprueft > 0, f"geprueft={geprueft}")


def tests_plan():
    # Long: Gegenbewegung = blaue Kerzen 2 und 3, Signal an 4.
    n = 6
    P = {
        "c": np.array([100, 101, 100, 99, 110, 111], float),
        "h": np.array([101, 102, 101, 100, 111, 112], float),
        "l": np.array([99, 100, 100, 98, 109, 110], float),
        "ema": np.full(n, 90.0),
        "at": np.full(n, 10.0),
        "gruen": np.array([0, 1, 0, 0, 1, 1], bool),
        "rot": np.array([0, 0, 1, 1, 0, 0], bool),
    }
    pl = A.plan(P, 4, 1)
    check("Long-Stop = Tief der blauen Kerzen", pl is not None and pl["stop"] == 98.0, str(pl))
    check("Long-Ziel = Einstieg + 2R", pl is not None and pl["ziel"] == 110 + 2 * 12, str(pl))
    check("Long-ATR-Filter ok (12 <= 30)", pl is not None and pl["atr_ok"] is True)

    # Short: Gegenbewegung = weisse Kerzen 2 und 3, Signal an 4 (blau), Stop = Hoch 120.
    P2 = {
        "c": np.array([125, 124, 122, 121, 100, 99], float),
        "h": np.array([126, 125, 120, 118, 101, 100], float),
        "l": np.array([124, 123, 121, 117, 99, 98], float),
        "ema": np.full(n, 130.0),
        "at": np.full(n, 5.0),
        "gruen": np.array([0, 0, 1, 1, 0, 0], bool),
        "rot": np.array([0, 1, 0, 0, 1, 1], bool),
    }
    ps = A.plan(P2, 4, -1)
    check("Short-Stop = Hoch der weissen Kerzen", ps is not None and ps["stop"] == 120.0, str(ps))
    check("Short-Ziel = Einstieg - 2R (100 - 40)", ps is not None and ps["ziel"] == 60.0, str(ps))
    check("Short-ATR-Filter nein (Risiko 20 > 3 x 5)", ps is not None and ps["atr_ok"] is False, str(ps))


def tests_frisch():
    t = 1_000_000
    close = t + 3600
    check("frisch: direkt nach Schluss", A.frisch(t, close + 60, 75))
    check("frisch: am Fensterrand", A.frisch(t, close + 75 * 60, 75))
    check("nicht frisch: 1 Sekunde nach Fenster", not A.frisch(t, close + 75 * 60 + 1, 75))
    check("nicht frisch: Kerze noch nicht geschlossen", not A.frisch(t, close - 1, 75))


def tests_fmt_und_nachricht():
    check("fmt deutsches Format", A.fmt(3566.4) == "3.566,40", A.fmt(3566.4))
    check("fmt ohne Tausender", A.fmt(12.5) == "12,50", A.fmt(12.5))
    pl = {"entry": 3566.4, "stop": 3558.1, "risiko": 8.3, "ziel": 3583.0, "atr_ok": True}
    text = A.nachricht("Gold", 1, 1_767_157_200, pl, 3560.1)
    check("Nachricht: Kopf STC-TEST (Demo)", text.startswith("STC-TEST (Demo) · Gold · 1H"))
    check("Nachricht: Richtung LONG", "LONG: STC blau → weiß" in text)
    check("Nachricht: Hinweis ohne Empfehlung", "Kein Orderblock. Regel-Auswertung, keine Empfehlung." in text)
    check("Nachricht: Ziel 2R im Format", "Ziel 2R: 3.583,00" in text)
    check("Nachricht: ohne Token", FAKE_TOKEN not in text)
    kurz = A.nachricht("Nasdaq 100", -1, 1_767_157_200, None, 20000.0)
    check("Nachricht ohne Stop: kein Trade-Text", "Im Test kein Trade" in kurz and "SHORT" in kurz)


def tests_telegram():
    alte_env = {k: os.environ.get(k) for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")}
    original_post = requests.post
    gesendet = []

    class Antwort:
        def __init__(self, code):
            self.status_code = code

    try:
        os.environ["TELEGRAM_BOT_TOKEN"] = FAKE_TOKEN
        os.environ["TELEGRAM_CHAT_ID"] = "42"

        def ok_post(url, json=None, timeout=None):
            gesendet.append((url, json))
            return Antwort(200)
        requests.post = ok_post
        check("sende: Erfolg gibt True", A.sende("Test") is True)
        check("sende: Token nur in der URL, Chat-ID im Body",
              gesendet and FAKE_TOKEN in gesendet[0][0] and gesendet[0][1]["chat_id"] == "42")

        def fehler_post(url, json=None, timeout=None):
            return Antwort(401)
        requests.post = fehler_post
        try:
            A.sende("Test")
            check("sende: HTTP-Fehler wirft", False)
        except RuntimeError as e:
            check("sende: HTTP-Fehler ohne Token in der Meldung", FAKE_TOKEN not in str(e) and "401" in str(e), str(e))

        def netz_fehler(url, json=None, timeout=None):
            raise requests.ConnectionError(f"Verbindung zu {url} fehlgeschlagen")
        requests.post = netz_fehler
        try:
            A.sende("Test")
            check("sende: Netzfehler wirft", False)
        except RuntimeError as e:
            check("sende: Netzfehler ohne Token in der Meldung", FAKE_TOKEN not in str(e), str(e))

        del os.environ["TELEGRAM_BOT_TOKEN"]
        try:
            A.sende("Test")
            check("sende: fehlendes Secret wirft", False)
        except RuntimeError as e:
            check("sende: fehlendes Secret nennt nur den Namen", "TELEGRAM_BOT_TOKEN" in str(e) and FAKE_TOKEN not in str(e))
    finally:
        requests.post = original_post
        for k, v in alte_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def tests_laufe_end_to_end():
    A.setze_stc("12/26/50/0.5")
    F, P, alle_bt = tests_signal_gleich_backtest()
    if not alle_bt:
        return
    k, s = sorted(alle_bt)[-1]
    F2 = stueck(F, 0, k + 1)  # k ist die letzte abgeschlossene Kerze
    daten = {"gold": {"H1": F2}}
    close = int(F2["t"][k]) + 3600 if "t" in F2 else None
    if close is None:
        F2["t"] = np.arange(k + 1, dtype=np.int64) * 3600 + 1_700_000_000
        close = int(F2["t"][k]) + 3600
    # Frisch: 10 Minuten nach Schluss
    msgs = A.laufe(daten, close + 600, 75, trocken=True)
    check("laufe: frische Kerze gibt genau eine Meldung", len(msgs) == 1, str(len(msgs)))
    if msgs:
        erwartet = "LONG" if s == 1 else "SHORT"
        check("laufe: Richtung stimmt", erwartet in msgs[0].splitlines()[1])
    # Zu alt: 3 Stunden nach Schluss
    msgs_alt = A.laufe(daten, close + 3 * 3600, 75, trocken=True)
    check("laufe: alte Kerze gibt keine Meldung", len(msgs_alt) == 0)
    # Nicht trocken: Versand wird aufgerufen, nur einmal
    gesendet = []
    original = A.sende
    try:
        A.sende = lambda t: gesendet.append(t) or True
        A.laufe(daten, close + 600, 75, trocken=False)
    finally:
        A.sende = original
    check("laufe: Versand genau einmal", len(gesendet) == 1, str(len(gesendet)))


def tests_offline_datei():
    A.setze_stc("12/26/50/0.5")
    F = zufalls_serie(500, seed=11)
    with tempfile.TemporaryDirectory() as d:
        pfad = os.path.join(d, "daten.json")
        t0 = 1_700_000_000
        def kerzen(F):
            return [{"t": t0 + i * 3600, "o": float(F["o"][i]), "h": float(F["h"][i]),
                     "l": float(F["l"][i]), "c": float(F["c"][i])} for i in range(len(F["c"]))]
        doc = {"markets": [{"key": "gold", "frames": {"H1": {"candles": kerzen(F)}}}]}
        with open(pfad, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        rc = A.main(["--offline", pfad, "--trocken", "--jetzt", str(t0 + 500 * 3600)])
        check("main --offline --trocken läuft durch", rc == 0)


def main():
    tests_letzte_kerze_abgeschnitten()
    tests_plan()
    tests_frisch()
    tests_fmt_und_nachricht()
    tests_telegram()
    tests_laufe_end_to_end()
    tests_offline_datei()
    print(f"{ANZAHL[0]} Pruefungen, {len(FEHLER)} Fehler")
    if FEHLER:
        sys.exit(1)
    print("ALLE TESTS OK")


if __name__ == "__main__":
    main()
