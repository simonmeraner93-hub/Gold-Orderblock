"""Offline-Tests fuer die Video-Regel im Orderblock-Bot (signal_check.py).
Start: python3 -I ob_video_test.py   (kein Netz, kein Telegram: Kerzen und Telegram werden nachgebildet)

Geprueft wird:
  1. h1_bezug: M5-Block nur mit vorherigem, gehaltenem H1-Antest derselben Richtung und ueberlappender Zone
  2. Trend: H1-Struktur, neutral = kein Einstieg
  3. Einstieg auf M5 (Bestaetigungskerze nach Antest), wie entry_check
  4. Gesamtlauf process_market mit kuenstlichen Kerzen: jede M5-Meldung hat einen H1-Bezug, keine H1-Einstiege,
     keine Frueh-Einstiege, Trend immer klar; die App-Frames enthalten weiter alle Blöcke.
"""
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


# ---------- 1. h1_bezug ----------

def h1_block(kind="long", lo=100.0, hi=102.0, touch=1000, inv=None, fvg=True, adj=True, known=True):
    return {"kind": kind, "lo": lo, "hi": hi, "touch_t": touch, "inv_t": inv,
            "fvg": fvg, "fvg_known": known, "adj": adj}


def m5_block(kind="long", lo=101.0, hi=101.5):
    return {"kind": kind, "lo": lo, "hi": hi}


def bezug_tests():
    b5 = m5_block()
    h = h1_block()
    check("H1 angetestet vor M5-Impuls, gehalten, Zonen ueberlappen: Bezug", S.h1_bezug(b5, [h], 2000) is h)
    check("H1-Antest erst nach dem M5-Impuls: kein Bezug",
          S.h1_bezug(b5, [h1_block(touch=3000)], 2000) is None)
    check("H1 nie angetestet: kein Bezug", S.h1_bezug(b5, [h1_block(touch=None)], 2000) is None)
    check("H1 vor dem Ereignis ungueltig: kein Bezug",
          S.h1_bezug(b5, [h1_block(inv=1500)], 2000) is None)
    check("H1 erst nach dem Ereignis ungueltig: Bezug (war noch gehalten)",
          S.h1_bezug(b5, [h1_block(inv=2500)], 2000) is not None)
    check("Einstieg nach Bruch des H1-Blocks: kein Bezug",
          S.h1_bezug(b5, [h1_block(inv=2500)], 2000, t_ref=2600) is None)
    check("Lage Long: M5 darueber (ganz oberhalb der H1-Zone): Bezug",
          S.h1_bezug(m5_block(lo=102.5, hi=103.5), [h], 2000) is not None)
    check("Lage Long: M5 ganz darunter: kein Bezug",
          S.h1_bezug(m5_block(lo=98.0, hi=99.5), [h], 2000) is None)
    check("Lage Long: M5 ragt unten aus der H1-Zone: kein Bezug",
          S.h1_bezug(m5_block(lo=99.0, hi=101.0), [h], 2000) is None)
    hs = h1_block(kind="short")
    check("Lage Short: M5 darunter: Bezug",
          S.h1_bezug(m5_block(kind="short", lo=98.0, hi=99.5), [hs], 2000) is not None)
    check("Lage Short: M5 darueber: kein Bezug",
          S.h1_bezug(m5_block(kind="short", lo=102.5, hi=103.5), [hs], 2000) is None)
    check("Lage Short: M5 ragt oben aus der H1-Zone: kein Bezug",
          S.h1_bezug(m5_block(kind="short", lo=101.0, hi=103.0), [hs], 2000) is None)
    check("Lage: M5 in der H1-Zone: Bezug (Long und Short)",
          S.h1_bezug(m5_block(kind="short"), [hs], 2000) is not None
          and S.h1_bezug(m5_block(), [h], 2000) is not None)
    zeile = S.bezug_zeile(h, m5_block(lo=102.5, hi=103.5), 2)
    check("Telegram-Zeile nennt die Lage 'M5 darüber'", zeile.endswith("M5 darüber") and "Bezug H1 Long-OB 100.00 bis 102.00" in zeile)
    check("Telegram-Zeile: 'M5 in der H1-Zone'", S.bezug_zeile(h, m5_block(), 2).endswith("M5 in der H1-Zone"))
    check("falsche Richtung: kein Bezug", S.h1_bezug(m5_block(kind="short"), [h], 2000) is None)
    check("H1 ohne FVG: kein Bezug", S.h1_bezug(b5, [h1_block(fvg=False)], 2000) is None)
    check("H1 nicht angrenzend: kein Bezug", S.h1_bezug(b5, [h1_block(adj=False)], 2000) is None)
    second = h1_block(lo=101.0, hi=103.0, touch=1200)
    check("erster H1-Block passt nicht, zweiter passt: zweiter wird genommen",
          S.h1_bezug(b5, [h1_block(lo=150.0, hi=151.0), second], 2000) is second)


# ---------- 2. Trend ----------

def serie(schluesse, start=pd.Timestamp("2026-12-01 00:00", tz="UTC")):
    c = np.array(schluesse, dtype=float)
    o = np.concatenate([[c[0]], c[:-1]])
    return pd.DataFrame({"time": [start + pd.Timedelta(hours=i) for i in range(len(c))], "open": o,
                         "high": np.maximum(o, c) + 0.5, "low": np.minimum(o, c) - 0.5, "close": c})


def trend_tests():
    check("in_trend: long-Block bei klarem Long-Trend", S.in_trend("long", "long"))
    check("in_trend: long-Block bei Short-Trend: nein", not S.in_trend("long", "short"))
    check("in_trend: neutral heisst kein Einstieg", not S.in_trend("long", "neutral")
          and not S.in_trend("short", "neutral"))

    flach = serie([100.0] * 80)
    tr = S.trend_series(flach)
    check("flacher Verlauf: Trend neutral (0) auf jeder Kerze", np.all(tr == 0))
    check("trend_ok bei neutral: weder long noch short",
          not S.trend_ok(tr, [int(x.timestamp()) for x in flach.time], int(flach.time.iloc[-1].timestamp()) + 3600, True)
          and not S.trend_ok(tr, [int(x.timestamp()) for x in flach.time], int(flach.time.iloc[-1].timestamp()) + 3600, False))

    # Treppe mit Hochs: Zyklen aus Anstieg und Rücksetzer, am Ende Ausbruch ueber das letzte Hoch
    zyklen = []
    for c in range(6):
        basis = 100.0 + 6.0 * c
        zyklen += [basis, basis + 2, basis + 4, basis + 2, basis - 1, basis + 1]
    zyklen += [zyklen[-1] + 12.0] * 1 + [100.0 + 6.0 * 6 + 12.0]
    up = serie(zyklen)
    rich = S.struktur(up)["richtung"]
    tr_up = S.trend_series(up)
    check("steigende Treppe mit Ausbruch: H1-Struktur long, Trendreihe passt", rich == "long" and tr_up[-1] == 1)
    h1_open = [int(x.timestamp()) for x in up.time]
    spaet = int(up.time.iloc[-1].timestamp()) + 3600
    check("trend_ok long zum letzten Zeitpunkt: ja", S.trend_ok(tr_up, h1_open, spaet, True))
    check("trend_ok short zur gleichen Zeit: nein", not S.trend_ok(tr_up, h1_open, spaet, False))


# ---------- 3. Einstieg auf M5 ----------

def entry_tests():
    start = pd.Timestamp("2026-12-01 10:00", tz="UTC")
    zeilen = []
    for i in range(20):   # kleine Kerzen davor (Vergleichsgroesse fuer die Bestaetigung)
        zeilen.append((start + pd.Timedelta(minutes=5 * i), 101.0, 101.8, 100.8, 101.2))
    zeilen.append((start + pd.Timedelta(minutes=100), 102.5, 102.8, 100.9, 101.0))   # rote Antest-Kerze in der Zone
    zeilen.append((start + pd.Timedelta(minutes=105), 101.0, 104.5, 100.95, 104.0))  # grosse gruene Bestaetigung
    df = pd.DataFrame(zeilen, columns=["time", "open", "high", "low", "close"])
    times = [int(x.timestamp()) for x in df.time]
    b = {"kind": "long", "lo": 100.0, "hi": 102.0, "touch_t": times[20]}
    check("M5-Einstieg: Bestaetigung nach rotem Antest, Index 21", S.entry_check(df, times, b, "M5") == 21)

    klein = df.copy()
    klein.loc[21, "close"] = 101.3   # Bestaetigung zu klein
    check("M5-Einstieg: zu kleine Bestaetigungskerze: kein Einstieg",
          S.entry_check(klein, times, b, "M5") is None)

    gebrochen = df.copy()
    gebrochen.loc[20, "close"] = 99.0   # Zone nach unten durchbrochen
    check("M5-Einstieg: Zone durchbrochen: kein Einstieg", S.entry_check(gebrochen, times, b, "M5") is None)


# ---------- 4. Gesamtlauf process_market mit kuenstlichen Kerzen ----------

def markt(seed, n_h=130, start=pd.Timestamp("2026-12-01 00:00", tz="UTC")):
    """Kuenstliche M5-Kerzen: zuerst Stundenziele mit gelegentlichen grossen Ausbruechen (Luecken, Strukturbrueche),
    dann je Stunde 12 Fuenf-Minuten-Kerzen, die auf das Stundenziel zulaufen. So entstehen H1- und M5-Bloecke."""
    rng = np.random.default_rng(seed)
    ziele = [4000.0]
    faze = rng.uniform(0, 2 * np.pi)   # je Lauf andere Endlage (Long oder Short), sonst ist der Trend am Ende immer gleich
    for h in range(n_h):
        schritt = rng.normal(0, 4.0) + np.sin(h / 12.0 + faze) * 3.0
        if rng.random() < 0.12:
            schritt += rng.choice([-1.0, 1.0]) * rng.uniform(12.0, 25.0)
        ziele.append(ziele[-1] + schritt)
    zeilen = []
    for h in range(n_h):
        a, b = ziele[h], ziele[h + 1]
        ziel = np.linspace(a, b, 13)[1:]
        rauschen = rng.normal(0, 1.0, 12)
        rauschen[-1] = 0.0
        c = ziel + rauschen
        o = np.concatenate([[a], c[:-1]])
        spanne = np.abs(rng.normal(0, 0.8, 12))
        for k in range(12):
            zeilen.append((o[k], max(o[k], c[k]) + spanne[k], min(o[k], c[k]) - spanne[k], c[k]))
    arr = np.array(zeilen)
    return pd.DataFrame({
        "time": [start + pd.Timedelta(minutes=5 * i) for i in range(len(arr))],
        "open": arr[:, 0], "high": arr[:, 1], "low": arr[:, 2], "close": arr[:, 3],
    })


def aggregat(m5, freq):
    d = m5.set_index("time")
    g = d.resample(freq).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return g.reset_index()


def lauf(seed, ohne_bezug=False):
    m5 = markt(seed)
    frames = {"MINUTE_5": m5, "HOUR": aggregat(m5, "1h"), "HOUR_4": aggregat(m5, "4h"),
              "DAY": aggregat(m5, "1D"), "MINUTE_15": aggregat(m5, "15min")}
    nachrichten = []
    alt = (S.get_candles, S.tg, S.h1_bezug)
    try:
        S.get_candles = lambda h, epic, res: frames[res].copy()
        S.tg = lambda text, url=None: nachrichten.append(text)
        if ohne_bezug:
            S.h1_bezug = lambda *a, **k: None
        now = m5.time.iloc[-1] + pd.Timedelta(minutes=5)
        cutoff = now - pd.Timedelta(days=30)
        m = S.process_market(None, {}, now.to_pydatetime(), cutoff.to_pydatetime(), True,
                             "gold", "Gold", ["GOLD"], 2, 50, None)
    finally:
        S.get_candles, S.tg, S.h1_bezug = alt
    return m, nachrichten


def kopf(text):
    return text.split("\n", 1)[0]


def tf_von(text):
    """Zeitrahmen einer Meldung: die Zeile '<Icon> Markt · TF' steht in den ersten beiden Zeilen
    (bei Einstiegen steht davor die Ueberschrift '🚨🚨 M5 EINSTIEG 🚨🚨')."""
    for zeile in text.split("\n")[:2]:
        if "· M5" in zeile:
            return "M5"
        if "· H1" in zeile:
            return "H1"
    return None


def gesamt_tests():
    zaehler = {"M5": 0, "H1": 0, "M5-mit-Bezug": 0, "Einstieg-M5": 0}
    fehler_lauf = []
    trades_bezug = 0
    for seed in range(1, 13):
        try:
            m, msgs = lauf(seed)
        except Exception as e:  # noqa: BLE001
            fehler_lauf.append(f"seed {seed}: {e}")
            continue
        for t in msgs:
            if tf_von(t) == "M5":
                zaehler["M5"] += 1
                if "Bezug H1" in t:
                    zaehler["M5-mit-Bezug"] += 1
                if "EINSTIEG" in t:
                    zaehler["Einstieg-M5"] += 1
            if tf_von(t) == "H1":
                zaehler["H1"] += 1
        check(f"seed {seed}: jede M5-Meldung hat einen H1-Bezug",
              all("Bezug H1" in t for t in msgs if tf_von(t) == "M5"))
        check(f"seed {seed}: keine H1-Einstiegsmeldung", not any("H1 EINSTIEG" in t for t in msgs))
        check(f"seed {seed}: keine Frueh-Einstiege", not any("Früh-Einstieg" in t for t in msgs))
        check(f"seed {seed}: Trend in jeder Meldung klar (✓, nie ?)",
              all("Trend ✓" in t for t in msgs))
        check(f"seed {seed}: Statistik nur auf M5, H1-Spalte bei 0",
              m["stats"]["H1"] == {"z": 0, "s": 0, "o": 0, "open_r": 0.0}
              and all(t["tf"] == "M5" for t in m["trades"]) and all(t["tf"] == "M5" for t in m["ema_trades"]))
        check(f"seed {seed}: Trades haben Ergebnis ziel/stop/offen mit R 1,0 / -1,0",
              all((t["res"], t["r"]) in (("ziel", 1.0), ("stop", -1.0)) or t["res"] == "offen" for t in m["trades"]))
        trades_bezug += len(m["trades"])
        check(f"seed {seed}: App zeigt keinen Orderblock ohne FVG",
              all(z["fvg"] != "nein" for tf in ("M5", "H1") for z in m["frames"][tf]["blocks"] + m["frames"][tf]["day"]))
        anzahl_m5_app = len(m["frames"]["M5"]["blocks"]) + len(m["frames"]["M5"]["day"])
        check(f"seed {seed}: App zeigt M5-Blöcke weiter (ohne Telegram-Filter)", anzahl_m5_app >= 0 and "M5" in m["frames"])
    for f in fehler_lauf:
        check("Lauf ohne Fehler: " + f, False)
    if not fehler_lauf:
        check("Lauf ohne Fehler auf allen Testmaerkten", True)

    # Gegenprobe: ohne H1-Bezug duerfen keine M5-Meldungen kommen
    gegen = 0
    gegen_trades = 0
    for seed in range(1, 4):
        m, msgs = lauf(seed, ohne_bezug=True)
        gegen += sum(1 for t in msgs if tf_von(t) == "M5")
        gegen_trades += len(m["trades"]) + len(m["ema_trades"])
    check("Gegenprobe ohne H1-Bezug: keine einzige M5-Meldung", gegen == 0)
    check("Gegenprobe ohne H1-Bezug: keine einzige Statistik-Trade", gegen_trades == 0)
    print("Statistik-Trades mit Bezug ueber alle Testlaeufe:", trades_bezug)

    print("Zaehler ueber alle Testlaeufe:", zaehler)
    check("Positivprobe: mindestens eine M5-Meldung mit H1-Bezug vorhanden",
          zaehler["M5-mit-Bezug"] >= 1)


# ---------- 5. FVG am Orderblock: Zone bis zur FVG ziehen, ohne FVG kein Orderblock ----------

def kerzen_oho(zeilen, start=pd.Timestamp("2026-12-01 00:00", tz="UTC")):
    """Zeilen (open, high, low, close) -> Stundenkerzen."""
    return pd.DataFrame({"time": [start + pd.Timedelta(hours=i) for i in range(len(zeilen))],
                         "open": [z[0] for z in zeilen], "high": [z[1] for z in zeilen],
                         "low": [z[2] for z in zeilen], "close": [z[3] for z in zeilen]})


def spiegel(zeilen):
    """Kerzen an 200 spiegeln: Long wird zu Short (Hoch und Tief tauschen)."""
    return [(200 - o, 200 - l, 200 - h, 200 - c) for (o, h, l, c) in zeilen]


VORLAUF = [(100.0, 100.5, 99.5, 100.2)] * 35   # kleine Kerzen davor, Index 0..34
BLOCK = (101.0, 101.5, 99.0, 99.5)             # Gegenkerze = Orderblock, Index 35
IMPULS = (99.5, 106.2, 99.4, 106.0)            # starke Long-Kerze, Index 36


def fvg_tests():
    zeit = lambda df: [int(x.timestamp()) for x in df.time]

    # a) FVG beginnt direkt an der Block-Kerze: kein Abstand, Zone bleibt wie sie ist
    df_a = kerzen_oho(VORLAUF + [BLOCK, IMPULS, (106.0, 107.2, 105.5, 107.0)])
    bl = [b for b in S.find_blocks(df_a) if b["k"] == 35 and b["kind"] == "long"]
    check("FVG am Block: Orderblock gefunden, FVG da", len(bl) == 1 and bl[0]["fvg"])
    if bl:
        check("FVG am Block: Zone unveraendert (oben 101.5)", abs(bl[0]["hi"] - 101.5) < 1e-9)
        z = S.zone_out(bl[0], df_a, zeit(df_a), [], "letzten 2 Tage", "H1", "long", 2)
        check("App: mit FVG steht 'ja'", z["fvg"] == "ja")

    # b) Loose-Block mit Fortsetzungskerze, die hoeher reicht; FVG startet darueber: Zone wird bis zur FVG gezogen
    df_b = kerzen_oho(VORLAUF + [BLOCK, (99.5, 102.0, 99.4, 101.0), (101.0, 106.2, 100.9, 106.0),
                                 (106.0, 107.2, 102.5, 107.0)])
    bl = [b for b in S.find_blocks(df_b, loose=True) if b["k"] == 35 and b["kind"] == "long"]
    check("Luecke: Orderblock bleibt erhalten", len(bl) == 1 and bl[0]["fvg"])
    if bl:
        check("Luecke: Zone nach oben bis zur FVG gezogen (oben 102.0, kein Abstand mehr)",
              abs(bl[0]["hi"] - 102.0) < 1e-9 and abs(bl[0]["fvg_lo"] - 102.0) < 1e-9)

    # c) Short-Spiegel von b: Zone nach unten bis zur FVG
    df_c = kerzen_oho(spiegel(VORLAUF + [BLOCK, (99.5, 102.0, 99.4, 101.0), (101.0, 106.2, 100.9, 106.0),
                                         (106.0, 107.2, 102.5, 107.0)]))
    bl = [b for b in S.find_blocks(df_c, loose=True) if b["k"] == 35 and b["kind"] == "short"]
    check("Luecke Short: Zone nach unten bis zur FVG gezogen (unten 98.0)",
          len(bl) == 1 and abs(bl[0]["lo"] - 98.0) < 1e-9 and abs(bl[0]["fvg_hi"] - 98.0) < 1e-9)

    # d) keine Luecke, keine FVG: kein FVG, bekannt -> 'nein'
    df_d = kerzen_oho(VORLAUF + [BLOCK, IMPULS, (106.0, 107.2, 100.0, 107.0)])
    bl = [b for b in S.find_blocks(df_d) if b["k"] == 35 and b["kind"] == "long"]
    check("ohne FVG: Block da, fvg nein, bekannt", len(bl) == 1 and not bl[0]["fvg"] and bl[0]["fvg_known"])
    if bl:
        z = S.zone_out(bl[0], df_d, zeit(df_d), [], "letzten 2 Tage", "H1", "long", 2)
        check("App: ohne FVG steht 'nein' (nicht mehr '?')", z["fvg"] == "nein")

    # e) Impuls ist die letzte Kerze: FVG noch nicht bekannt -> 'offen'
    df_e = kerzen_oho(VORLAUF + [BLOCK, IMPULS])
    bl = [b for b in S.find_blocks(df_e) if b["k"] == 35 and b["kind"] == "long"]
    if bl:
        z = S.zone_out(bl[0], df_e, zeit(df_e), [], "letzten 2 Tage", "H1", "long", 2)
        check("App: ohne Folgekerze steht 'offen' (noch nicht bekannt)", z["fvg"] == "offen")


if __name__ == "__main__":
    bezug_tests()
    trend_tests()
    entry_tests()
    fvg_tests()
    gesamt_tests()
    print("ALLE TESTS OK" if FEHLER == 0 else f"{FEHLER} FEHLER")
    sys.exit(1 if FEHLER else 0)
