"""Orderblock-Radar fuer mehrere Maerkte.

Telegram bei Orderblöcken (M5 und H1), die ein Fair Value Gap haben (ist es noch nicht
bekannt: Meldung mit Fragezeichen, ist es bekannt und nicht vorhanden: keine Meldung),
nur in Richtung des H1-Trends (bei neutralem Trend in beide Richtungen):
 1. beim neuen Orderblock
 2. wenn der Kurs den Orderblock zum ersten Mal antestet
Schreibt ausserdem docs/data.json fuer die App.
"""
import os
import json
import bisect
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import requests
import numpy as np
import pandas as pd

BASE = "https://demo-api-capital.backend-capital.com/api/v1"
REF_PRICE = 4160.0
GAP_BASE = {"M5": 1.0, "H1": 4.0}
STRONG = 1.5
FVG_MIN = 0.0     # Fair Value Gap: Mindestgroesse entfaellt, eine FVG muss nur vorhanden sein (Lücke > 0). Probe, zurueckstellbar
GROUP_MAX = 2     # so viele kleine Fortsetzungskerzen duerfen zwischen Block und Impuls liegen
ZONE_GANZE_GRUPPE = True    # True: alte Regel, Zone = ganze Gruppe (Standard, bleibt so bis du entscheidest). False: Zone = nur die Block-Kerze (kleinere Zonen)
ADJACENT = True   # Orderblock muss die Kerze direkt vor dem Impuls sein (dann hängt das FVG am Block)
CONF_WAIT = {"M5": 12, "H1": 6, "M15": 12}   # M15 nur Anzeige. Kerzen nach dem ersten Antest, in denen die Bestaetigung kommen darf (nie auf der Antest-Kerze selbst)
SWING = 10
SHOW = 150
HIST_TAGE = 3   # Nur Anzeige: gueltige und angetestete Blöcke so viele Tage vor heute stehen in der App (keine Meldung, keine Statistik)
WINDOW_MIN = 30
STATS_RULE = "h1-struktur"   # Version der Statistikregel (Richtung aus der 1H-Struktur, Video-Regel). Aendert sie sich, baut sich die Statistik neu auf
LOG_KEEP_DAYS = 14   # so lange bleiben einzelne Testtrades in data.json, danach nur noch als Zaehler im Archiv
STATE_FILE = "sent.json"
LONG_FILE = "docs/stats_long.json"   # Langzeit-Statistik, erzeugt von stats_long.py (eigener taeglicher Lauf)
ENTRY_ALERT_TF = {"M5"}   # Einstieg-Meldungen nur auf M5 und nur mit H1-Bezug (Video: H1 ist die Karte, M5 das Signal)
FRUEH_ALERT_TF = set()    # Frueh-Einstieg steht nicht im Video. Aus.
LTF_RR = 1.5              # Ziel des LTF-Statistiktests (bestes Ergebnis im Backtest)
LTF_BARS = 48 * 12        # M5-Kerzen, in denen die LTF-Bestaetigung nach dem H1-Impuls kommen darf (48 Std.)
SESSIONS = [("Asien", 0, 7), ("London", 7, 13), ("New York", 13, 21)]

# key, Name, moegliche Epics, Nachkommastellen, Abstand der runden Marken
MARKETS = [
    ("gold", "Gold", ["GOLD"], 2, 50),
    ("us100", "Nasdaq 100", ["US100"], 2, 500),
    ("eurusd", "EUR/USD", ["EURUSD"], 5, 0.01),
    ("gbpusd", "GBP/USD", ["GBPUSD"], 5, 0.01),
    ("dax", "DAX", ["DE40", "GER40", "DAX40"], 2, 500),
]

# Maerkte ohne Telegram-Meldungen (Daten und Statistik laufen weiter)
STUMM_MARKTE = {"eurusd", "gbpusd"}

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
CHAT = os.environ["TELEGRAM_CHAT_ID"]
APP_URL = "https://simonmeraner93-hub.github.io/Gold-Orderblock/"


def _privater_chat():
    """Mini-App-Knoepfe (web_app) gibt es nur in privaten Chats mit dem Bot. Privater Chat = positive Chat-ID."""
    try:
        return int(CHAT) > 0
    except ValueError:
        return False


def tg(text, url=None):
    data = {"chat_id": CHAT, "text": text}
    if url:
        # Knopf unter der Meldung: oeffnet den Chart direkt bei dieser Zone.
        # Im privaten Chat als Mini-App (oeffnet in Telegram ohne Rueckfrage), sonst als normaler Link.
        if _privater_chat():
            knopf = {"text": "📊 Chart öffnen", "web_app": {"url": url}}
        else:
            knopf = {"text": "📊 Chart öffnen", "url": url}
        data["reply_markup"] = json.dumps({"inline_keyboard": [[knopf]]})
    requests.post(
        f"https://api.telegram.org/bot{TOKEN}/sendMessage",
        data=data,
        timeout=15,
    )


def chart_link(key, tf, b):
    """Link zum Chart der Zone: die App springt direkt zu Markt, Zeitfenster und Zone."""
    return f"{APP_URL}?m={key}&tf={tf}&z={b['kind']}-{b['t']}"


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(s):
    cut = datetime.now(timezone.utc).timestamp() - 3 * 86400
    s = {k: v for k, v in s.items() if v >= cut}
    with open(STATE_FILE, "w") as f:
        json.dump(s, f)


def load_long():
    """Langzeit-Statistik aus docs/stats_long.json. None, wenn die Datei fehlt oder zu einer anderen Statistikregel gehoert."""
    try:
        with open(LONG_FILE) as f:
            d = json.load(f)
    except Exception:
        return None
    return d if d.get("stats_rule") == STATS_RULE else None


def login():
    r = requests.post(
        f"{BASE}/session",
        headers={"X-CAP-API-KEY": os.environ["CAPITAL_API_KEY"]},
        json={
            "identifier": os.environ["CAPITAL_IDENTIFIER"],
            "password": os.environ["CAPITAL_PASSWORD"],
        },
        timeout=15,
    )
    r.raise_for_status()
    return {
        "CST": r.headers["CST"],
        "X-SECURITY-TOKEN": r.headers["X-SECURITY-TOKEN"],
    }


def get_candles(h, epic, resolution):
    r = requests.get(
        f"{BASE}/prices/{epic}",
        headers=h,
        params={"resolution": resolution, "max": 300},
        timeout=15,
    )
    r.raise_for_status()
    rows = []
    for p in r.json()["prices"]:
        mid = lambda k: (p[k]["bid"] + p[k]["ask"]) / 2
        rows.append({
            "time": pd.to_datetime(p["snapshotTimeUTC"]).tz_localize("UTC"),
            "open": mid("openPrice"),
            "high": mid("highPrice"),
            "low": mid("lowPrice"),
            "close": mid("closePrice"),
        })
    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)


def get_trend(h1):
    c = h1["close"]
    e20 = c.ewm(span=20, adjust=False).mean().iloc[-1]
    e50 = c.ewm(span=50, adjust=False).mean().iloc[-1]
    last = c.iloc[-1]
    if e20 > e50 and last > e50:
        return "long"
    if e20 < e50 and last < e50:
        return "short"
    return "neutral"


STRUKTUR_N = 2   # Swing-Punkt: Hoch bzw. Tief mit 2 Kerzen links und rechts, bestaetigt nach 2 Kerzen. Nur Anzeige


def struktur_verlauf(df, n=STRUKTUR_N):
    """1H-Marktstruktur nach jeder abgeschlossenen Kerze: Liste gleicher Laenge wie df, vor dem ersten Bruch neutral.
    Nur Anzeige und Statistik (kein Alarm, keine Order).
    Swing-Hoch: Hoch, das die n Kerzen davor und danach nicht ueberragt. Swing-Tief analog.
    Bruch nach oben: Schluss ueber dem letzten Swing-Hoch -> long. Bruch nach unten: Schluss unter dem
    letzten Swing-Tief -> short. Gilt bis zum naechsten Bruch in die andere Richtung.
    Jedes Swing-Level wird nur einmal gebrochen. df: Kerzen mit time, high, low, close."""
    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    zeit = df["time"]
    swing_hoch = swing_tief = None
    res = {"richtung": "neutral", "t": None, "preis": None}
    verlauf = []
    for j in range(len(df)):
        if j >= 2 * n:
            k = j - n                   # Kandidat, bestaetigt durch die n Kerzen bis j
            if hi[k] > hi[k - n:k].max() and hi[k] >= hi[k + 1:j + 1].max():
                swing_hoch = hi[k]
            if lo[k] < lo[k - n:k].min() and lo[k] <= lo[k + 1:j + 1].min():
                swing_tief = lo[k]
            if swing_hoch is not None and cl[j] > swing_hoch:
                res = {"richtung": "long", "t": int(zeit.iloc[j].timestamp()), "preis": float(swing_hoch)}
                swing_hoch = None
            elif swing_tief is not None and cl[j] < swing_tief:
                res = {"richtung": "short", "t": int(zeit.iloc[j].timestamp()), "preis": float(swing_tief)}
                swing_tief = None
        verlauf.append(res)
    return verlauf


def struktur(df, n=STRUKTUR_N):
    """Aktueller Stand der 1H-Struktur (letzter Bruch), siehe struktur_verlauf."""
    v = struktur_verlauf(df, n)
    return v[-1] if v else {"richtung": "neutral", "t": None, "preis": None}


def struktur_richtung(df, n=STRUKTUR_N):
    """Richtung je Kerze als Zahl wie trend_series: 1 long, -1 short, 0 neutral."""
    return np.array([{"long": 1, "short": -1}.get(r["richtung"], 0) for r in struktur_verlauf(df, n)], dtype=int)


def struktur_wechsel(df, n=STRUKTUR_N, max_n=5):
    """Trendwechsel auf 1H: jeder Wechsel von long nach short oder umgekehrt. Der erste Bruch aus neutral zaehlt nicht.
    Liste der letzten max_n Wechsel mit Zeit und neuer Richtung. Nur Anzeige in der Checkliste."""
    out = []
    alt = None
    for r in struktur_verlauf(df, n):
        if r["richtung"] in ("long", "short"):
            if alt is not None and r["richtung"] != alt:
                out.append({"t": r["t"], "richtung": r["richtung"]})
            alt = r["richtung"]
    return out[-max_n:]


def struktur_filter(h1):
    """Testvariante: Trade nur in Richtung der 1H-Struktur zum Einstiegszeitpunkt (letzte abgeschlossene H1-Kerze).
    Solange noch kein Bruch da ist (neutral), gibt es keinen Trade."""
    rich = struktur_richtung(h1)
    h1_open = [int(x.timestamp()) for x in h1.time]

    def ok(t_close, long_):
        q = bisect.bisect_right(h1_open, t_close - 3600) - 1
        return q >= 0 and int(rich[q]) == (1 if long_ else -1)
    return ok


def calc_levels(h1, last, step, dec):
    df = h1.copy()
    df["date"] = df.time.dt.date
    df["hour"] = df.time.dt.hour
    today = df.date.iloc[-1]
    levels = []
    prev = [d for d in df.date.unique() if d < today]
    if prev:
        p = df[df.date == prev[-1]]
        levels.append({"n": "PDH", "p": float(p.high.max()), "k": "pd"})
        levels.append({"n": "PDL", "p": float(p.low.min()), "k": "pd"})
    t = df[df.date == today]
    levels.append({"n": "Tageshoch", "p": float(t.high.max()), "k": "day"})
    levels.append({"n": "Tagestief", "p": float(t.low.min()), "k": "day"})
    for name, s, e in SESSIONS:
        sel = df[(df.hour >= s) & (df.hour < e)]
        if sel.empty:
            continue
        d = sel.date.iloc[-1]
        w = sel[sel.date == d]
        levels.append({"n": f"{name} Hoch", "p": float(w.high.max()), "k": "sess"})
        levels.append({"n": f"{name} Tief", "p": float(w.low.min()), "k": "sess"})
    base = (last // step) * step
    for k in range(-2, 4):
        p = base + step * k
        if abs(p - last) <= 2 * step:
            levels.append({"n": f"Marke {round(p, dec)}", "p": float(p), "k": "round"})
    for l in levels:
        l["p"] = round(l["p"], dec)
    return levels


def _fvg_size(df, i, kind):
    """Groesse der Luecke zwischen Kerze i-1 und Kerze i+1 (0, wenn keine Luecke oder die Folgekerze fehlt)."""
    if i + 1 >= len(df):
        return 0.0
    if kind == "long":
        return max(0.0, float(df.iloc[i + 1].low - df.iloc[i - 1].high))
    return max(0.0, float(df.iloc[i - 1].low - df.iloc[i + 1].high))


def _fvg_find(df, k, i, kind, min_size):
    """FVG (Luecke zwischen der Kerze davor und der Kerze danach) um die Impulskerze i
    oder um eine Kerze zwischen Block k und Impuls i (z.B. 1. und 3. gruene Kerze, Mitte = 2.).
    Zuerst die Impulskerze, dann rueckwaerts bis zur Kerze direkt nach dem Block.
    Gibt (Mitte, Groesse) zurueck oder None."""
    for j in [i] + list(range(i - 1, k, -1)):
        if j - 1 < 0 or j + 1 >= len(df):
            continue
        if kind == "long":
            size = float(df.iloc[j + 1].low - df.iloc[j - 1].high)
        else:
            size = float(df.iloc[j - 1].low - df.iloc[j + 1].high)
        if size > 0 and size >= min_size:
            return j, size
    return None


def find_blocks(df, loose=False, strong=None, neutral_k=False, swing=None):
    """Orderblöcke: starke Impulskerze + letzte Gegenkerze davor.
    loose=True (nur M5, nur Anzeige): eine starke Zwischenkerze zwischen Block und Impuls ist erlaubt, wenn ein FVG da ist.
    strong / neutral_k (nur H1-Anzeige): schwächerer Impuls, und ein Doji direkt vor dem Impuls zählt als Block."""
    body = (df["close"] - df["open"]).abs()
    found = {}
    st = STRONG if strong is None else strong
    sw = SWING if swing is None else swing
    for i in range(SWING + 20, len(df)):
        avg = body.iloc[i - 20:i].mean()
        c = df.iloc[i]
        prev = df.iloc[i - sw:i]
        if body.iloc[i] < st * avg:
            continue
        kind = None
        if c.close > c.open and c.close > prev.high.max():
            kind = "long"
        elif c.close < c.open and c.close < prev.low.min():
            kind = "short"
        if kind is None:
            continue
        if neutral_k and abs(df.iloc[i - 1].close - df.iloc[i - 1].open) < 0.25 * avg:
            found.setdefault(i - 1, (kind, i))   # Doji direkt vor dem Impuls zaehlt als Block
            continue
        for k in range(i - 1, max(i - 6, 0), -1):
            o = df.iloc[k]
            ok = (kind == "long" and o.close < o.open) or (
                kind == "short" and o.close > o.open
            )
            if ok:
                if k not in found:
                    found[k] = (kind, i)
                break

    result = []
    for k, (kind, i) in found.items():
        lo = float(df.iloc[k].low)
        hi = float(df.iloc[k].high)
        adj = k == i - 1
        # kleine Fortsetzungskerzen zwischen Block und Impuls (max. 2) gehoeren zur Zone
        grp_loose = False
        if not adj and i - k - 1 <= GROUP_MAX:
            avg_g = float(body.iloc[max(0, i - 20):i].mean())
            same = True
            strong_mid = False
            for j in range(k + 1, i):
                cj = df.iloc[j]
                dir_ok = (cj.close > cj.open) if kind == "long" else (cj.close < cj.open)
                if not dir_ok:
                    same = False
                    break
                if abs(cj.close - cj.open) >= STRONG * avg_g:
                    strong_mid = True
            if strong_mid:
                # starke Zwischenkerze: nur im Loose-Modus (M5), dann nur mit FVG zwischen Kerze i-1 und i+1
                same = same and loose and _fvg_find(df, k, i, kind, 0.0) is not None
                grp_loose = bool(same)
            if same:
                adj = True
                if not grp_loose and ZONE_GANZE_GRUPPE:
                    # alte Regel: Zone = ganze Gruppe (Block plus kleine Fortsetzungskerzen). Ergab zu grosse Boxen, z.B. DAX 08:20 mit 42 Punkten
                    lo = float(df.iloc[k:i].low.min())
                    hi = float(df.iloc[k:i].high.max())
        status = "frisch"
        touch_j = None
        inv_t = None   # Zeit der Kerze, die die Zone ungültig gemacht hat (Ende der Zone im Chart)
        visits = []    # jeder neue Kontakt mit der Zone (nach Verlassen): Zeit und ob der Schluss in der Zone lag
        prev_touch = False
        verlassen = False   # erst eine Kerze ohne Kontakt verlaesst die Zone; davor zaehlt kein Antest
        # Toleranz: ungültig erst bei zwei Schlüssen hintereinander über dem Rand
        # oder einem Schluss, der mehr als eine halbe Zonenhöhe darüber liegt.
        consec = 0
        zone_h = hi - lo
        for j in range(i + 1, len(df)):
            c = df.iloc[j]
            if kind == "long":
                beyond = c.close < lo
                depth = lo - c.close
                touch = c.low <= hi
            else:
                beyond = c.close > hi
                depth = c.close - hi
                touch = c.high >= lo
            if beyond:
                consec += 1
                if consec >= 2 or depth > 0.5 * zone_h:
                    status = "ungueltig"
                    inv_t = int(c.time.timestamp())
                    break
            else:
                consec = 0
            if not touch:
                verlassen = True
            if touch and (verlassen or adj):   # benachbarte Blöcke wie bisher; nicht benachbarte (gestrichelt) erst nach dem Verlassen
                status = "angetestet"
                if touch_j is None:
                    touch_j = j
                if not prev_touch:
                    visits.append({"t": int(c.time.timestamp()), "in": bool(lo <= c.close <= hi)})
            prev_touch = touch
        known = i + 1 < len(df)          # Folgekerze schon geschlossen?
        fvg = False
        fj = None                        # Mitte der FVG: Impulskerze i oder eine Kerze zwischen Block und Impuls
        if known:
            avg_b = float(body.iloc[max(0, i - 20):i].mean())
            # Zwischenkerzen nur bei Gruppen direkt am Block (adj); sonst nur die Impulskerze selbst
            found = _fvg_find(df, k if adj else i - 1, i, kind, FVG_MIN * avg_b)
            if found:
                fj = found[0]
                fvg = True
        fl = fh = ft = None
        filled = False
        if known and fvg:
            if kind == "long":
                fl, fh = float(df.iloc[fj - 1].high), float(df.iloc[fj + 1].low)
            else:
                fl, fh = float(df.iloc[fj + 1].high), float(df.iloc[fj - 1].low)
            ft = int(df.iloc[fj - 1].time.timestamp())
            for j in range(fj + 2, len(df)):
                if (kind == "long" and df.iloc[j].low <= fl) or (kind == "short" and df.iloc[j].high >= fh):
                    filled = True
                    break
        result.append({
            "kind": kind, "k": k, "i": i, "lo": lo, "hi": hi, "loose": grp_loose,
            "t": int(df.iloc[k].time.timestamp()), "status": status,
            "touch_t": int(df.iloc[touch_j].time.timestamp()) if touch_j is not None else None,
            "fvg": fvg, "fvg_known": known, "adj": adj,
            # BOS (Strukturbruch): die Impulskerze hat das Hoch (Tief) der letzten sw Kerzen geschlossen. Nur Anzeige in der Checkliste
            "bos_t": int(df.iloc[i].time.timestamp()),
            "fvg_lo": fl, "fvg_hi": fh, "fvg_t": ft, "fvg_filled": filled, "inv_t": inv_t,
            "visits": visits, "n_visits": len(visits),
        })
    return result


def merge(blocks, gap):
    result = []
    for kind in ("long", "short"):
        grp = sorted(
            [b for b in blocks if b["kind"] == kind and b["status"] != "ungueltig"],
            key=lambda b: b["lo"],
        )
        cur = None
        for b in grp:
            if cur is not None and b["lo"] <= cur["hi"] + gap:
                cur["hi"] = max(cur["hi"], b["hi"])
                cur["lo"] = min(cur["lo"], b["lo"])
                cur["t"] = min(cur["t"], b["t"])
                cur["n"] += 1
                cur["fvg"] = cur["fvg"] or b["fvg"]
                if b["status"] == "angetestet":
                    cur["status"] = "angetestet"
            else:
                if cur is not None:
                    result.append(cur)
                cur = dict(b)
                cur["n"] = 1
        if cur is not None:
            result.append(cur)
    return result


def sweep_info(df, b, levels, unit2):
    """Liquiditaets-Sweep vor/waehrend der Zonenbildung."""
    k, i = b["k"], b["i"]
    if k < 2 or i >= len(df):
        return None
    is_long = b["kind"] == "long"
    win = df.iloc[max(k - 1, 0):i + 1]
    close_i = float(df.iloc[i].close)
    cands = []
    for n_bars, label in ((20, "letzten 20 Kerzen"), (48, unit2)):
        prior = df.iloc[max(0, k - 1 - n_bars):max(k - 1, 0)]
        if len(prior) < 10:
            continue
        if is_long:
            lvl = float(prior.low.min())
            if float(win.low.min()) < lvl < close_i:
                cands.append((lvl, "Tief der " + label))
        else:
            lvl = float(prior.high.max())
            if float(win.high.max()) > lvl > close_i:
                cands.append((lvl, "Hoch der " + label))
    for l in levels:
        if l["n"] == ("PDL" if is_long else "PDH"):
            if is_long and float(win.low.min()) < l["p"] < close_i:
                cands.append((l["p"], "Vortagstief"))
            if (not is_long) and float(win.high.max()) > l["p"] > close_i:
                cands.append((l["p"], "Vortageshoch"))
    if not cands:
        return None
    return (max(cands) if is_long else min(cands))[1]


TRTXT = {"long": "Long (aufwärts)", "short": "Short (abwärts)", "neutral": "Neutral"}


def rel_txt(trend, kind):
    if trend == "neutral":
        return "kein klarer Trend"
    return "mit dem Trend ✓" if kind == trend else "GEGEN den Trend ⚠"


def alert_msg(name, tf, icon, status, dec, b, trend, sweep, extra=(), headline=None):
    """Kurze Telegram-Nachricht in fester Form: Kopf, Status, OB-Zone, Trend, FVG, Liquidity-Sweep.
    headline: optionale Zeile ganz oben (fuer die auffaelligen H1-Einstiege)."""
    if trend == "neutral":
        tr = "?"  # kein Trend: weder mit noch gegen
    else:
        tr = "✓" if b["kind"] == trend else "✗"
    lines = [f"{icon} {name} · {tf}", status, *extra,
             f"OB Zone {b['lo']:.{dec}f} bis {b['hi']:.{dec}f}",
             f"Trend {tr}",
             f"FVG {'✓' if b['fvg'] else '?'}",
             f"Liquidity-Sweep {'✓' if sweep else '✗'}"]
    if headline:
        lines.insert(0, headline)
    return "\n".join(lines)


def entry_check(df, times, b, tf):
    """Index der Bestaetigungskerze oder None. Bestaetigung fruehestens auf der Kerze NACH dem ersten Antest."""
    j0 = next((j for j, t in enumerate(times) if t >= b["touch_t"]), None)
    if j0 is None:
        return None
    long_ = b["kind"] == "long"
    body = (df.close - df.open).abs()
    armed = None  # letzte rote Antest-Kerze; jeder Antest zaehlt
    for j in range(j0, len(df)):
        c = df.iloc[j]
        if (long_ and c.close < b["lo"]) or (not long_ and c.close > b["hi"]):
            return None  # Zone durchbrochen
        touched = c.low <= b["hi"] if long_ else c.high >= b["lo"]
        red = c.close < c.open if long_ else c.close > c.open
        if touched and red:
            armed = j
            continue
        if armed is None or j - armed > CONF_WAIT[tf]:
            continue
        p = df.iloc[j - 1]
        avg_b = body.iloc[max(0, j - 20):j].mean()
        if abs(c.close - c.open) < STRONG * avg_b:
            continue  # Bestaetigungskerze muss gross sein (wie der Impuls)
        if long_ and c.close > c.open and c.close > p.high:
            return j
        if not long_ and c.close < c.open and c.close < p.low:
            return j
    return None


def early_check(df, times, b, tf):
    """Frueh-Signal: Kerze in Gegenrichtung beruehrt den Block, die direkt danach folgende Kerze ist gross und
    dreht zurueck (Short: gruen rein, dann gross rot; Long spiegelbildlich). Gibt deren Index oder None."""
    j0 = next((j for j, t in enumerate(times) if t >= b["touch_t"]), None)
    if j0 is None:
        return None
    long_ = b["kind"] == "long"
    body = (df.close - df.open).abs()
    for j in range(max(j0 + 1, 1), len(df)):
        c = df.iloc[j]
        p = df.iloc[j - 1]
        if (long_ and c.close < b["lo"]) or (not long_ and c.close > b["hi"]):
            return None  # Zone durchbrochen
        if long_:
            p_ok = p.low <= b["hi"] and p.close < p.open   # rote Kerze laeuft von oben in den Block
            c_ok = c.close > c.open                         # gruene grosse Kerze
        else:
            p_ok = p.high >= b["lo"] and p.close > p.open  # gruene Kerze laeuft von unten in den Block
            c_ok = c.close < c.open                         # rote grosse Kerze
        if not (p_ok and c_ok):
            continue
        avg_b = body.iloc[max(0, j - 20):j].mean()
        if abs(c.close - c.open) >= STRONG * avg_b:
            return j
    return None


def ema_entry(df, times, b, tf):
    """Test-Variante EMA 13 (nur Statistik, kein Alarm): erste Kerze nach dem ersten Antest, die ueber (Long)
    bzw. unter (Short) dem EMA 13 schliesst. Gleiches Zeitfenster wie die Bestaetigung, damit die Zahlen vergleichbar sind."""
    if b["touch_t"] is None:
        return None
    j0 = next((j for j, t in enumerate(times) if t >= b["touch_t"]), None)
    if j0 is None:
        return None
    long_ = b["kind"] == "long"
    ema = df.close.ewm(span=13, adjust=False).mean()
    for j in range(j0 + 1, min(len(df), j0 + 1 + CONF_WAIT[tf])):
        c = df.iloc[j]
        if (long_ and c.close < b["lo"]) or (not long_ and c.close > b["hi"]):
            return None  # Zone durchbrochen
        if (long_ and c.close > ema.iloc[j]) or (not long_ and c.close < ema.iloc[j]):
            return j
    return None


def engulfing_check(df, times, b, tf):
    """Nur Anzeige in der Checkliste (kein Alarm, keine Statistik, kein Einstieg).
    Engulfing = zwei Kerzen, deren Koerper die Vorgaenger-Kerze ganz umschliesst (nur Koerper, Dochte zaehlen nicht).
    Long-Zone: rote Kerze, dann gruene Kerze, die deren Koerper umschliesst (bullisch).
    Short-Zone: gruene Kerze, dann rote Kerze, die deren Koerper umschliesst (baerisch).
    Die zweite Kerze muss nach dem ersten Antest kommen (die Antest-Kerze selbst kann die erste sein).
    Gleiches Zeitfenster wie die Bestaetigung. Gibt den Index der zweiten Kerze oder None."""
    if b["touch_t"] is None:
        return None
    j0 = next((j for j, t in enumerate(times) if t >= b["touch_t"]), None)
    if j0 is None:
        return None
    long_ = b["kind"] == "long"
    for j in range(j0 + 1, min(len(df), j0 + 1 + CONF_WAIT[tf])):
        c = df.iloc[j]
        p = df.iloc[j - 1]
        if (long_ and c.close < b["lo"]) or (not long_ and c.close > b["hi"]):
            return None  # Zone durchbrochen
        if long_:
            farbe_ok = p.close < p.open and c.close > c.open    # rot, dann gruen
        else:
            farbe_ok = p.close > p.open and c.close < c.open    # gruen, dann rot
        if not farbe_ok:
            continue
        p_lo, p_hi = min(p.open, p.close), max(p.open, p.close)
        c_lo, c_hi = min(c.open, c.close), max(c.open, c.close)
        if c_lo <= p_lo and c_hi >= p_hi:
            return j
    return None


def trend_series(h1):
    """Trend je H1-Kerze nach der 1H-Struktur (siehe struktur_verlauf). 1 long, -1 short, 0 neutral.
    Video-Regel: Der Trend ist die H1-Struktur, nicht mehr EMA 20/50."""
    return struktur_richtung(h1)


def trend_series_ema(h1):
    """Alter Trend (EMA 20/50 und Schlusskurs), nur fuer die aelteren Backtests ltf_ob_test*.py. Nicht im Bot."""
    c = h1["close"]
    e20 = c.ewm(span=20, adjust=False).mean()
    e50 = c.ewm(span=50, adjust=False).mean()
    t = np.zeros(len(h1), dtype=int)
    t[((e20 > e50) & (c > e50)).values] = 1
    t[((e20 < e50) & (c < e50)).values] = -1
    return t


def trend_ok_ema(tr, h1_open, t_close, long_):
    """Alte Regel (neutral erlaubt beide Richtungen), nur fuer ltf_ob_test*.py. Nicht im Bot."""
    q = bisect.bisect_right(h1_open, t_close - 3600) - 1
    if q < 0:
        return False
    v = int(tr[q])
    return v == 0 or v == (1 if long_ else -1)


def in_trend(kind, trend):
    """Video-Regel (Pflicht): Einstieg nur in Richtung eines klaren H1-Trends. Neutral heisst kein Einstieg."""
    return kind == trend


def trend_ok(tr, h1_open, t_close, long_):
    """Wie in_trend, aber zum Zeitpunkt t_close (Unix-Sekunden) der Einstiegskerze. Massgeblich ist die zuletzt
    abgeschlossene H1-Kerze, damit nichts aus der Zukunft einfliesst. tr: trend_series, h1_open: H1-Startzeiten.
    Neutral (0) erlaubt keinen Trade."""
    q = bisect.bisect_right(h1_open, t_close - 3600) - 1
    if q < 0:
        return False
    return int(tr[q]) == (1 if long_ else -1)


def h1_bezug(b5, blocks_h1, t_imp, t_ref=None):
    """Video-Regel: Ein M5-Orderblock zaehlt nur, wenn vorher ein H1-Orderblock gleicher Richtung angetestet wurde
    und gehalten hat, und der M5-Block sich darauf bezieht.
    t_imp: Startzeit der Impulskerze des M5-Blocks (Unix-Sekunden). Der H1-Antest muss davor liegen, und die
    Zonen muessen sich ueberlappen. t_ref: Zeit des Ereignisses (Block, Antest oder Einstieg). Der H1-Block darf
    bis dahin nicht ungueltig geworden sein. Gibt den H1-Block zurueck oder None."""
    if t_ref is None:
        t_ref = t_imp
    for hb in blocks_h1:
        if hb["kind"] != b5["kind"] or not hb["adj"]:
            continue
        if not (hb["fvg_known"] and hb["fvg"]):
            continue
        if hb["touch_t"] is None or hb["touch_t"] > t_imp:
            continue   # H1 muss vorher angetestet sein
        if hb["inv_t"] is not None and hb["inv_t"] <= t_ref:
            continue   # H1 ist bis zum Ereignis nicht gehalten worden
        if not (b5["lo"] <= hb["hi"] and b5["hi"] >= hb["lo"]):
            continue   # M5-Block liegt nicht in der H1-Zone: keine Beziehung
        return hb
    return None


def bezug_zeile(hb, dec):
    """Zeile in der Telegram-Nachricht eines M5-Signals: auf welchen H1-Block es sich bezieht."""
    art = "Long" if hb["kind"] == "long" else "Short"
    return f"Bezug H1 {art}-OB {hb['lo']:.{dec}f} bis {hb['hi']:.{dec}f}: angetestet, gehalten"


def ltf_confirm(m5, start, zlo, zhi, long_):
    """Antest und Bestaetigung auf M5-Kerzen, genau wie backtest_entry.py. Gibt den Index oder None."""
    o, hi, lo, c = m5["open"].values, m5["high"].values, m5["low"].values, m5["close"].values
    body = np.abs(c - o)
    n = len(c)
    armed = None
    for j in range(max(start, 1), min(start + LTF_BARS + 1, n)):
        if (long_ and c[j] < zlo) or (not long_ and c[j] > zhi):
            return None                                   # Zone durchbrochen
        hit = lo[j] <= zhi if long_ else hi[j] >= zlo
        red = c[j] < o[j] if long_ else c[j] > o[j]
        if hit and red:
            armed = j                                     # jeder Antest mit Gegenkerze zaehlt
            continue
        if armed is None or j - armed > CONF_WAIT["M5"]:
            continue
        if body[j] < STRONG * body[max(0, j - 20):j].mean():
            continue                                      # Bestaetigungskerze muss gross sein
        if long_ and c[j] > o[j] and c[j] > hi[j - 1]:
            return j
        if not long_ and c[j] < o[j] and c[j] < lo[j - 1]:
            return j
    return None


def ltf_trades(h1, m5, m5_full, blocks_h1):
    """LTF-Statistiktest (nur Statistik, kein Alarm): H1-Zone, angrenzend, mit FVG, im Trend.
    Antest und Bestaetigung auf M5, Stop an der Zonenkante, Ziel LTF_RR. Regeln wie backtest_entry.py."""
    trades = []
    if len(h1) < 61 or len(m5) < 2:
        return trades
    tr = trend_series(h1)
    h1_t = [int(x.timestamp()) for x in h1.time]
    m5_t = [int(x.timestamp()) for x in m5.time]
    for b in blocks_h1:
        k, i = b["k"], b["i"]
        if k != i - 1 or not b["fvg"] or i + 1 >= len(h1) or i + 1 < 60:
            continue
        long_ = b["kind"] == "long"
        zlo, zhi = float(h1["low"].iloc[k]), float(h1["high"].iloc[k])
        if not zhi - zlo > 0:
            continue
        s = next((q for q, t in enumerate(m5_t) if t >= h1_t[i] + 3600), None)
        if s is None:
            continue
        j = ltf_confirm(m5, s, zlo, zhi, long_)
        if j is None:
            continue
        if not trend_ok(tr, h1_t, m5_t[j] + 300, long_):
            continue   # Einstieg nur in Trendrichtung (H1-Trend zum Einstiegszeitpunkt)
        price = float(m5["close"].iloc[j])
        stop = zlo if long_ else zhi
        risk = abs(price - stop)
        if not risk > 0:
            continue
        tgt = price + LTF_RR * risk if long_ else price - LTF_RR * risk
        ec = m5.iloc[j]
        res = "offen"
        if (ec["low"] <= stop) if long_ else (ec["high"] >= stop):
            res = "stop"
        else:
            for q in range(j + 1, len(m5_full)):
                c_ = m5_full.iloc[q]
                if (c_["low"] <= stop) if long_ else (c_["high"] >= stop):
                    res = "stop"
                    break
                if (c_["high"] >= tgt) if long_ else (c_["low"] <= tgt):
                    res = "ziel"
                    break
        if res == "ziel":
            r = LTF_RR
        elif res == "stop":
            r = -1.0
        else:
            last = float(m5_full["close"].iloc[-1])
            r = ((last - price) if long_ else (price - last)) / risk
        trades.append({"id": f"H1-{b['kind']}-{b['t']}-ltf", "tf": "H1", "kind": b["kind"],
                       "t": m5_t[j], "res": res, "r": round(r, 2)})
    trades.sort(key=lambda x: x["t"], reverse=True)
    return trades


def paper_stats(dfs, blocks_all, entry_fn=entry_check, tag="", filter_fn=None):
    """Testtrades 1:1 ueber alle Zonen der geladenen Kerzen - auch ueber Zonen, die danach
    durchbrochen wurden (sonst wuerden gerade die Stops fehlen). Regeln wie beim Einstiegsalarm.
    entry_fn bestimmt den Einstieg (Standard: Bestaetigungskerze; Variante: EMA 13).
    filter_fn(t_close, long_) bestimmt die erlaubte Richtung (Standard: H1-Trend; Variante: 1H-Struktur)."""
    stats, trades = {}, []
    h1df = dfs["H1"][0]
    tr_h1 = trend_series(h1df)
    h1_open = [int(x.timestamp()) for x in h1df.time]
    if filter_fn is None:
        filter_fn = lambda t_close, long_: trend_ok(tr_h1, h1_open, t_close, long_)
    for tf, (df, full, mins) in dfs.items():
        times = [int(x.timestamp()) for x in df.time]
        z = sl = o = 0
        open_r = 0.0
        for b in blocks_all[tf]:
            if b["touch_t"] is None:
                continue
            if ADJACENT and not b["adj"]:
                continue
            if b["fvg_known"] and not b["fvg"]:
                continue
            j = entry_fn(df, times, b, tf)
            if j is None:
                continue
            long_ = b["kind"] == "long"
            if not filter_fn(times[j] + mins * 60, long_):
                continue   # Statistik nur in der erlaubten Richtung (Trend bzw. Struktur)
            price = float(df.iloc[j].close)
            stop = b["lo"] if long_ else b["hi"]
            risk = abs(price - stop)
            if not risk > 0:
                continue
            tgt = price + risk if long_ else price - risk
            ec = df.iloc[j]
            res = "offen"
            if (long_ and ec.low <= stop) or (not long_ and ec.high >= stop):
                res = "stop"
            else:
                for k in range(j + 1, len(full)):
                    c = full.iloc[k]
                    hit_stop = c.low <= stop if long_ else c.high >= stop
                    hit_tgt = c.high >= tgt if long_ else c.low <= tgt
                    if hit_stop:
                        res = "stop"
                        break
                    if hit_tgt:
                        res = "ziel"
                        break
            if res == "ziel":
                z += 1
                r = 1.0
            elif res == "stop":
                sl += 1
                r = -1.0
            else:
                o += 1
                last = float(full.iloc[-1].close)
                r = ((last - price) if long_ else (price - last)) / risk
                open_r += r
            trades.append({"id": f"{tf}-{b['kind']}-{b['t']}" + (f"-{tag}" if tag else ""), "tf": tf, "kind": b["kind"],
                           "t": times[j], "res": res, "r": round(r, 2)})
        stats[tf] = {"z": z, "s": sl, "o": o, "open_r": round(open_r, 2)}
    trades.sort(key=lambda x: x["t"], reverse=True)
    return stats, trades


def merge_log(prev, markets, now):
    """Sammelt die Testtrades dauerhaft: Ein abgeschlossener Trade (Ziel/Stop) wird nie mehr veraendert
    und faellt auch nicht heraus, wenn seine Zone aus dem Kerzenfenster rutscht. Aeltere Trades werden
    nach LOG_KEEP_DAYS nur noch als Zaehler im Archiv geführt."""
    log = {x["id"]: x for x in prev.get("log", []) if "id" in x and "key" in x}
    archive = prev.get("archive", {})
    since = prev.get("log_since") or now.isoformat()
    cutoff = now.timestamp() - LOG_KEEP_DAYS * 86400
    for m in markets:
        if m.get("stale") or not isinstance(m.get("trades"), list):
            continue
        seen = set()
        for t in m["trades"]:
            tid = m["key"] + "-" + t["id"]
            seen.add(tid)
            if t["t"] < cutoff:
                continue                      # schon im Archiv oder zu alt
            old = log.get(tid)
            if old is None or old["res"] == "offen":
                log[tid] = {"id": tid, "key": m["key"], "tf": t["tf"], "kind": t["kind"],
                            "t": t["t"], "res": t["res"], "r": t["r"]}
        for tid, t in log.items():            # offen, aber nicht mehr berechenbar -> nicht zaehlen
            if t["key"] == m["key"] and t["res"] == "offen" and tid not in seen:
                t["res"] = "unklar"
    for tid in list(log):                     # alte, abgeschlossene Trades ins Archiv
        t = log[tid]
        if t["t"] < cutoff and t["res"] != "offen":
            if t["res"] in ("ziel", "stop"):
                a = archive.setdefault(t["key"], {}).setdefault(t["tf"], {"z": 0, "s": 0})
                a["z" if t["res"] == "ziel" else "s"] += 1
            del log[tid]
    for m in markets:
        st = {}
        for tf in ("M5", "H1"):
            a = archive.get(m["key"], {}).get(tf, {"z": 0, "s": 0})
            z, sl, o, orr = a["z"], a["s"], 0, 0.0
            for t in log.values():
                if t["key"] != m["key"] or t["tf"] != tf:
                    continue
                if t["res"] == "ziel":
                    z += 1
                elif t["res"] == "stop":
                    sl += 1
                elif t["res"] == "offen":
                    o += 1
                    orr += t["r"]
            st[tf] = {"z": z, "s": sl, "o": o, "open_r": round(orr, 2)}
        m["stats"] = st
        m["trades"] = sorted((t for t in log.values() if t["key"] == m["key"] and t["res"] != "unklar"),
                             key=lambda x: x["t"], reverse=True)[:30]
    return list(log.values()), archive, since


def zone_out(b, df, times, levels, unit2, tf, trend, dec):
    """Zone für die App: Felder, Checkliste und Verlauf (Berührungen, Bestätigung, Ungültig)."""
    z = {
        "kind": b["kind"], "lo": round(b["lo"], dec), "hi": round(b["hi"], dec),
        "t": b["t"], "status": b["status"], "touch_t": b["touch_t"], "inv_t": b["inv_t"],
        "bos_t": b.get("bos_t"),
        "fvg": "ja" if b["fvg"] else "offen",
        "with": trend == "neutral" or b["kind"] == trend,
        "visits": [{"t": v["t"], "in": v["in"]} for v in b["visits"][:10]],
        "n_visits": b["n_visits"],
        "nur_anzeige": bool(b.get("nur_anzeige")),
    }
    # Checkliste fuer die App: dieselben Regeln wie Telegram und Testtrades
    z["sweep"] = sweep_info(df, b, levels, unit2)
    if b["touch_t"] is not None and tf != "D":   # D nur Anzeige: keine Bestaetigungs-Zeiten
        jc = entry_check(df, times, b, tf)
        je = early_check(df, times, b, tf)
        jm = ema_entry(df, times, b, tf)
        jg = engulfing_check(df, times, b, tf)   # nur Anzeige in der Checkliste
        z["conf_t"] = times[jc] if jc is not None else None
        z["early_t"] = times[je] if je is not None else None
        z["ema_t"] = times[jm] if jm is not None else None
        z["eng_t"] = times[jg] if jg is not None else None
    if b["fvg"] and not b["fvg_filled"]:
        z["f_lo"] = round(b["fvg_lo"], dec)
        z["f_hi"] = round(b["fvg_hi"], dec)
        z["f_t"] = b["fvg_t"]
    return z


def anzeige_out(b, dec, trend):
    """Nur Anzeige im Chart (wie TraderJe): Orderblock mit Kerzen zwischen Block und Impuls.
    Kein Einstieg, keine Meldung, keine Statistik. ADJACENT (die Live-Regel) bleibt unveraendert."""
    return {
        "kind": b["kind"], "lo": round(b["lo"], dec), "hi": round(b["hi"], dec),
        "t": b["t"], "status": b["status"], "with": trend == "neutral" or b["kind"] == trend,
        "nur_anzeige": True,
    }


def impuls_blocks(df, regulaer):
    """Nur Anzeige (M5): Impuls OHNE Strukturbruch. Starke Kerze (Koerper >= STRONG x Durchschnitt der letzten 20),
    die das Hoch/Tief der letzten SWING Kerzen NICHT bricht. Block = letzte Gegenkerze in den 5 Kerzen davor.
    Keine Meldung, kein Einstieg, keine Statistik. Entfaellt, wenn eine regulaere Zone gleicher Richtung sie zu mehr als der Haelfte ueberdeckt."""
    body = (df["close"] - df["open"]).abs()
    out, seen = [], set()
    for i in range(SWING + 20, len(df)):
        avg = float(body.iloc[i - 20:i].mean())
        if not avg > 0 or body.iloc[i] < STRONG * avg:
            continue
        c = df.iloc[i]
        prev = df.iloc[i - SWING:i]
        if c.close > c.open and not c.close > prev.high.max():
            kind = "long"
        elif c.close < c.open and not c.close < prev.low.min():
            kind = "short"
        else:
            continue
        blk = None
        for k in range(i - 1, max(i - 6, 0), -1):
            o = df.iloc[k]
            if (kind == "long" and o.close < o.open) or (kind == "short" and o.close > o.open):
                blk = k
                break
        if blk is None or (kind, blk) in seen:
            continue
        seen.add((kind, blk))
        lo, hi = float(df.iloc[blk].low), float(df.iloc[blk].high)
        if not hi > lo:
            continue
        if any(r["kind"] == kind and min(r["hi"], hi) - max(r["lo"], lo) > 0.5 * (hi - lo) for r in regulaer):
            continue
        # Status wie bei den Zonen: angetestet, oder ungueltig (zwei Schluesse hintereinander auf der falschen Seite oder tief darueber)
        status, consec, zh = "frisch", 0, hi - lo
        beruehrt = False    # Beruehrung, bevor die Kerzen die Zone je verlassen haben (Zone wird direkt wieder erreicht) -> nicht zeigen
        verlassen = False   # Impuls-Zonen sind nicht benachbart: Antest erst nach dem Verlassen der Zone
        for j in range(i + 1, len(df)):
            cj = df.iloc[j]
            if kind == "long":
                beyond, depth, touch = cj.close < lo, lo - cj.close, cj.low <= hi
            else:
                beyond, depth, touch = cj.close > hi, cj.close - hi, cj.high >= lo
            if beyond:
                consec += 1
                if consec >= 2 or depth > 0.5 * zh:
                    status = "ungueltig"
                    break
            else:
                consec = 0
            if touch and not verlassen:
                beruehrt = True   # noch nicht verlassen und schon wieder drin: keine gueltige Zone fuer die Anzeige
            if not touch:
                verlassen = True
            if touch and verlassen:
                status = "angetestet"
        if beruehrt:
            continue   # nur Anzeige: die naechste Kerze liegt schon im Block (ohne vorherigen Ausbruch) -> nicht zeigen
        out.append({"kind": kind, "lo": lo, "hi": hi, "t": int(df.iloc[blk].time.timestamp()),
                    "status": status, "i": i, "k": blk})
    return out


DUP_OVERLAP = 0.5   # "Neuer"-Meldung entfaellt, wenn eine aeltere gueltige Zone gleicher Richtung
                    # mehr als diesen Anteil der neuen Zonenhoehe ueberdeckt (dieselbe Zone, andere Kerze)


def _meldbar(b):
    """Zone, die ueberhaupt als Alarm in Frage kommt (gleiche Filter wie bei den Meldungen)."""
    if b["status"] == "ungueltig":
        return False
    if ADJACENT and not b["adj"]:
        return False
    if b["fvg_known"] and not b["fvg"]:
        return False
    return True


def _dublette(b, zonen):
    """True, wenn eine aeltere, noch gueltige und meldbare Zone gleicher Richtung die Zone b
    zu mehr als DUP_OVERLAP ihrer Hoehe ueberdeckt."""
    hoehe = b["hi"] - b["lo"]
    if not hoehe > 0:
        return False
    for o in zonen:
        if o["kind"] != b["kind"] or o["t"] >= b["t"] or not _meldbar(o):
            continue
        ueberlappung = min(b["hi"], o["hi"]) - max(b["lo"], o["lo"])
        if ueberlappung > DUP_OVERLAP * hoehe:
            return True
    return False


def hist_blocks(blocks, day_start, tf):
    """Blöcke aus den HIST_TAGE Tagen vor heute, die noch nicht ungültig sind, mit denselben Filtern wie für heute.
    Nur für die Anzeige: Telegram kann sich auf solche Blöcke beziehen (z. B. Antest heute eines Blocks von gestern)."""
    lo = day_start - HIST_TAGE * 86400
    return [b for b in blocks if lo <= b["t"] < day_start and b["status"] != "ungueltig"
            and (b["adj"] or not ADJACENT) and (b["fvg"] or not b["fvg_known"] or tf == "H1")]


def m15_frame(h, epic, levels, trend, dec, now, day_start):
    """M15 nur zur Anzeige: Orderblöcke mit der lockeren Erkennung wie auf M5. Keine Meldung, keine Statistik,
    keine Order. Der Frame wird nicht in dfs aufgenommen, damit Alarme und Statistik ihn nicht sehen."""
    m15_full = get_candles(h, epic, "MINUTE_15")
    df = m15_full.iloc[:-1].reset_index(drop=True)
    if len(df) < 60:
        return None
    tf, unit2 = "M15", "letzten 12 Std."
    blocks = find_blocks(df, loose=True)
    first_t = int(m15_full.iloc[-SHOW:].iloc[0].time.timestamp())
    times = [int(x.timestamp()) for x in df.time]
    gueltig = [b for b in blocks if (b["adj"] or not ADJACENT) and (b["fvg"] or not b["fvg_known"])]
    vis = [b for b in gueltig if b["t"] >= first_t and b["status"] != "ungueltig"]
    day = [b for b in gueltig if b["t"] >= day_start]
    src = m15_full[m15_full.time >= pd.Timestamp(min(day_start, first_t), unit="s", tz="UTC")]
    candles = [{
        "t": int(r.time.timestamp()),
        "o": round(float(r.open), dec), "h": round(float(r.high), dec),
        "l": round(float(r.low), dec), "c": round(float(r.close), dec),
    } for r in src.itertuples()]
    return {"candles": candles,
            "blocks": [zone_out(b, df, times, levels, unit2, tf, trend, dec) for b in vis],
            "day": [zone_out(b, df, times, levels, unit2, tf, trend, dec) for b in day],
            "day_start": day_start,
            "anzeige": [anzeige_out(b, dec, trend) for b in blocks
                        if not b["adj"] and b["status"] != "ungueltig" and b["t"] >= first_t]}


def d1_frame(d1_full, levels, trend, dec):
    """D (Tageschart): Orderblöcke aus den Tageskerzen, nur zur Anzeige wie der H1-Reiter.
    Keine Meldung, keine Statistik, keine Order. 'mit/gegen Trend' bezieht sich hier auf den Tagestrend (D1)."""
    if d1_full is None:
        return None
    df = d1_full.iloc[:-1].reset_index(drop=True)   # die laufende Tageskerze zaehlt noch nicht
    if len(df) < 30:
        return None
    tf, unit2 = "D", "letzte 20 Tage"
    src = d1_full.iloc[-60:]                          # 60 Tageskerzen im Chart
    first_t = int(src.iloc[0].time.timestamp())
    blocks = find_blocks(df, strong=1.0, swing=5, neutral_k=True)
    times = [int(x.timestamp()) for x in df.time]
    # gueltige und ungueltige Zonen im Fenster; im Chart zeigt die App nur die gueltigen, ungueltige stehen unter "Abgeschlossen"
    win = [b for b in blocks if b["t"] >= first_t and (b["adj"] or not ADJACENT)]
    candles = [{
        "t": int(r.time.timestamp()),
        "o": round(float(r.open), dec), "h": round(float(r.high), dec),
        "l": round(float(r.low), dec), "c": round(float(r.close), dec),
    } for r in src.itertuples()]
    return {"candles": candles,
            "blocks": [zone_out(b, df, times, levels, unit2, tf, trend, dec) for b in win],
            "day": [], "day_start": first_t, "anzeige": []}


def process_market(h, state, now, cutoff, notify_ok, key, name, cands, dec, step, prev_epic):
    notify_ok = notify_ok and key not in STUMM_MARKTE   # stumme Maerkte: keine Telegram-Meldungen
    order =([prev_epic] if prev_epic else []) + [c for c in cands if c != prev_epic]
    epic, h1_full, m5_full, err = None, None, None, None
    for ep in order:
        try:
            h1_full = get_candles(h, ep, "HOUR")
            m5_full = get_candles(h, ep, "MINUTE_5")
            epic = ep
            break
        except Exception as e:
            err = e
    if epic is None:
        raise RuntimeError(f"kein Epic gefunden ({cands}): {err}")

    h1c = h1_full.iloc[:-1].reset_index(drop=True)
    m5c = m5_full.iloc[:-1].reset_index(drop=True)
    if len(h1c) < 60 or len(m5c) < 60:
        raise RuntimeError("zu wenige Kerzen")
    # Video-Regel: der H1-Trend ist die 1H-Struktur (letzter Swing-Bruch). Neutral = kein Einstieg.
    trend = struktur(h1c)["richtung"]
    # Trend auf 4H und 1D nur zur Anzeige (EMA-Trend wie bisher)
    trends = {"H1": trend}
    d1_full = None   # Tageskerzen fuer den D-Reiter (werden hier schon fuer den Trend geholt)
    for tfn, res in (("H4", "HOUR_4"), ("D1", "DAY")):
        try:
            cc = get_candles(h, epic, res)
            if tfn == "D1":
                d1_full = cc
            trends[tfn] = get_trend(cc.iloc[:-1].reset_index(drop=True))
        except Exception as e:
            print(name, tfn, "Trend-Fehler:", e)
            trends[tfn] = None
    last = float(m5c.close.iloc[-1])
    levels = calc_levels(h1_full, last, step, dec)
    scale = last / REF_PRICE

    dfs = {"M5": (m5c, m5_full, 5), "H1": (h1c, h1_full, 60)}
    blocks = {tf: find_blocks(dfs[tf][0], loose=(tf == "M5")) for tf in dfs}
    # H1-Anzeige wie TraderJe (nur Chart): schwaecherer Impuls, kuerzerer Strukturbezug, Doji zaehlt als Block.
    # Keine Meldung und keine Statistik: die bleiben bei blocks["H1"] (wie bisher).
    strict_h1 = {(b["kind"], b["t"]) for b in blocks["H1"]}
    show_h1 = find_blocks(dfs["H1"][0], strong=1.0, swing=5, neutral_k=True)
    shown_keys = {(b["kind"], b["t"]) for b in show_h1}
    h1_show = show_h1 + [b for b in blocks["H1"] if (b["kind"], b["t"]) not in shown_keys]
    for b in h1_show:
        b["nur_anzeige"] = (b["kind"], b["t"]) not in strict_h1
    show_blocks = {"M5": blocks["M5"], "H1": [b for b in h1_show if b["adj"]]}
    valid_h1 = [b for b in blocks["H1"] if b["status"] != "ungueltig"]
    impuls = impuls_blocks(dfs["M5"][0], blocks["M5"])   # nur Anzeige, keine Meldung und keine Statistik

    # Antest durch die noch laufende Kerze sofort erkennen (nicht erst nach Kerzenschluss)
    for tf, (df, full, mins) in dfs.items():
        run = full.iloc[-1]
        run_t = int(run.time.timestamp())
        for b in blocks[tf]:
            if b["status"] != "frisch":
                continue
            hit = (float(run.low) <= b["hi"]) if b["kind"] == "long" else (float(run.high) >= b["lo"])
            if hit and run_t > b["t"]:
                b["status"] = "angetestet"
                b["touch_t"] = run_t

    # ---- Telegram ----
    name_disp = name.upper() if key == "gold" else name
    if notify_ok:
        for tf, (df, _, mins) in dfs.items():
            for b in blocks[tf]:
                if b["status"] == "ungueltig":
                    continue
                if ADJACENT and not b["adj"]:
                    continue
                if not (b["fvg_known"] and b["fvg"]):   # Meldung nur, wenn die FVG feststeht und vorhanden ist
                    continue
                close_t = df.iloc[b["i"]].time + timedelta(minutes=mins)
                if close_t < cutoff:
                    continue
                if not in_trend(b["kind"], trend):
                    continue   # Gegen-Trend-Blöcke werden nicht gemeldet
                bez = None
                if tf == "M5":
                    # Video-Regel: M5-Meldungen nur, wenn sich der Block auf einen angetesteten, gehaltenen H1-Block bezieht
                    bez = h1_bezug(b, blocks["H1"], int(df.iloc[b["i"]].time.timestamp()))
                    if bez is None:
                        continue
                if _dublette(b, blocks[tf]):
                    continue
                skey = f"{epic}-{tf}-{b['kind']}-{b['t']}"
                if key == "gold" and tf == "M5":
                    skey = f"{b['kind']}-{b['t']}-new"
                if skey in state:
                    continue
                long_ = b["kind"] == "long"
                icon = "🟢" if long_ else "🔴"
                sw = sweep_info(df, b, levels, "letzten 4 Std." if tf == "M5" else "letzten 2 Tage")
                tg(alert_msg(name_disp, tf, icon, f"🆕 Neuer {'Long' if long_ else 'Short'}-Orderblock",
                             dec, b, trend, sw, extra=[bezug_zeile(bez, dec)] if bez else ()),
                   chart_link(key, tf, b))
                state[skey] = now.timestamp()

        # ---- Entstehungsmeldung nur fuer Anzeige-Zonen (M5, Kerzen zwischen Block und Impuls) ----
        # Nur "Neu", kein Antest, kein Einstieg, keine Statistik. Gleiche Filter wie bei normalen Zonen.
        for b in blocks["M5"]:
            if b["adj"] or b["status"] == "ungueltig":
                continue
            if not (b["fvg_known"] and b["fvg"]):
                continue
            df_m5, _, mins_m5 = dfs["M5"]
            close_t = df_m5.iloc[b["i"]].time + timedelta(minutes=mins_m5)
            if close_t < cutoff:
                continue
            if not in_trend(b["kind"], trend):
                continue
            bez = h1_bezug(b, blocks["H1"], int(df_m5.iloc[b["i"]].time.timestamp()))
            if bez is None:
                continue   # Video-Regel: M5-Meldungen nur mit H1-Bezug
            if _dublette(b, blocks["M5"]):
                continue
            skey = f"{epic}-M5-{b['kind']}-{b['t']}-anzeige"
            if skey in state:
                continue
            long_ = b["kind"] == "long"
            icon = "🟢" if long_ else "🔴"
            sw = sweep_info(df_m5, b, levels, "letzten 4 Std.")
            tg(alert_msg(name_disp, "M5", icon,
                         f"🆕 Neuer {'Long' if long_ else 'Short'}-Orderblock (nur Anzeige)",
                         dec, b, trend, sw, extra=[bezug_zeile(bez, dec)]), chart_link(key, "M5", b))
            state[skey] = now.timestamp()

        # ---- Antest-Meldungen ----
        for tf, (df, full_tf, mins) in dfs.items():
            now_price = float(full_tf.iloc[-1].close)
            for b in blocks[tf]:
                if b["status"] != "angetestet" or b["touch_t"] is None:
                    continue
                if ADJACENT and not b["adj"]:
                    continue
                if not (b["fvg_known"] and b["fvg"]):
                    continue
                if b["touch_t"] + mins * 60 < cutoff.timestamp():
                    continue
                if not in_trend(b["kind"], trend):
                    continue   # Gegen-Trend-Blöcke werden nicht gemeldet
                bez = None
                if tf == "M5":
                    bez = h1_bezug(b, blocks["H1"], int(df.iloc[b["i"]].time.timestamp()), t_ref=b["touch_t"])
                    if bez is None:
                        continue   # Video-Regel: M5-Meldungen nur mit H1-Bezug
                skey = f"{epic}-{tf}-{b['kind']}-{b['t']}-test"
                if skey in state:
                    continue
                long_ = b["kind"] == "long"
                icon = "🟢" if long_ else "🔴"
                sw = sweep_info(df, b, levels, "letzten 4 Std." if tf == "M5" else "letzten 2 Tage")
                tg(alert_msg(name_disp, tf, icon, f"🎯 {'Long' if long_ else 'Short'} angetestet",
                             dec, b, trend, sw, extra=[bezug_zeile(bez, dec)] if bez else ()),
                   chart_link(key, tf, b))
                state[skey] = now.timestamp()

        # ---- Einstieg-Meldungen (Bestaetigungskerze nach dem Antest, nur Signal, keine Order) ----
        for tf, (df, full_tf, mins) in dfs.items():
            if tf not in ENTRY_ALERT_TF:
                continue   # M5-Einstiege nur noch als Statistik, keine Meldung
            times = [int(x.timestamp()) for x in df.time]
            for b in blocks[tf]:
                if b["status"] != "angetestet" or b["touch_t"] is None:
                    continue
                if ADJACENT and not b["adj"]:
                    continue
                if not (b["fvg_known"] and b["fvg"]):
                    continue
                if not in_trend(b["kind"], trend):
                    continue   # Einstieg nur in Trendrichtung
                j = entry_check(df, times, b, tf)
                if j is None or times[j] + mins * 60 < cutoff.timestamp():
                    continue
                bez = None
                if tf == "M5":
                    # Video-Regel: Einstieg auf M5 nur mit H1-Bezug; der H1-Block darf bis zum Einstieg nicht gebrochen sein
                    bez = h1_bezug(b, blocks["H1"], int(df.iloc[b["i"]].time.timestamp()), t_ref=times[j])
                    if bez is None:
                        continue
                skey = f"{epic}-{tf}-{b['kind']}-{b['t']}-entry"
                if skey in state:
                    continue
                long_ = b["kind"] == "long"
                price = float(df.iloc[j].close)
                stop = b["lo"] if long_ else b["hi"]
                risk = abs(price - stop)
                if not risk > 0:
                    continue
                tgt = price + risk if long_ else price - risk
                icon = "🟢" if long_ else "🔴"
                sw = sweep_info(df, b, levels, "letzten 4 Std." if tf == "M5" else "letzten 2 Tage")
                extra = [f"Einstieg {price:.{dec}f}"] + ([bezug_zeile(bez, dec)] if bez else [])
                tg(alert_msg(name_disp, tf, icon, f"📍 {'Long' if long_ else 'Short'} Einstieg",
                             dec, b, trend, sw,
                             extra=extra,
                             headline=f"🚨🚨 {tf} EINSTIEG 🚨🚨"), chart_link(key, tf, b))
                state[skey] = now.timestamp()

        # ---- Frueh-Meldungen (gruene Kerze in den Block, dann gleich grosse rote Kerze; nur Signal) ----
        for tf, (df, full_tf, mins) in dfs.items():
            if tf not in FRUEH_ALERT_TF:
                continue   # Frueh-Einstieg steht nicht im Video: keine Meldung
            times = [int(x.timestamp()) for x in df.time]
            for b in blocks[tf]:
                if b["status"] != "angetestet" or b["touch_t"] is None:
                    continue
                if ADJACENT and not b["adj"]:
                    continue
                if not (b["fvg_known"] and b["fvg"]):
                    continue
                if not in_trend(b["kind"], trend):
                    continue   # Frueh-Einstieg nur in Trendrichtung
                j = early_check(df, times, b, tf)
                if j is None or times[j] + mins * 60 < cutoff.timestamp():
                    continue
                skey = f"{epic}-{tf}-{b['kind']}-{b['t']}-early"
                if skey in state:
                    continue
                long_ = b["kind"] == "long"
                price = float(df.iloc[j].close)
                icon = "🟢" if long_ else "🔴"
                sw = sweep_info(df, b, levels, "letzten 4 Std." if tf == "M5" else "letzten 2 Tage")
                tg(alert_msg(name_disp, tf, icon,
                             f"⚡ {'Long' if long_ else 'Short'} Früh-Einstieg",
                             dec, b, trend, sw, extra=[f"Einstieg {price:.{dec}f}"],
                             headline=f"🚨🚨 {tf} EINSTIEG 🚨🚨"), chart_link(key, tf, b))
                state[skey] = now.timestamp()

    try:
        stats, trades = paper_stats(dfs, blocks)
    except Exception as e:
        print(name, "Statistik-Fehler:", e)
        stats, trades = {}, []

    try:
        _, ema_trades = paper_stats(dfs, blocks, entry_fn=ema_entry, tag="ema")
    except Exception as e:
        print(name, "EMA-Statistik-Fehler:", e)
        ema_trades = []

    # Struktur-Variante: gleicher Einstieg wie die Hauptregel, nur die Richtung kommt aus der 1H-Struktur
    try:
        _, struk_trades = paper_stats(dfs, blocks, tag="struk", filter_fn=struktur_filter(h1c))
    except Exception as e:
        print(name, "Struktur-Statistik-Fehler:", e)
        struk_trades = []

    # ---- App-Daten ----
    above = [l for l in levels if l["p"] > last]
    below = [l for l in levels if l["p"] < last]
    keyl = {
        "res": min(above, key=lambda l: l["p"]) if above else None,
        "sup": max(below, key=lambda l: l["p"]) if below else None,
    }
    frames = {}
    # Tagesbeginn (00:00 Rome): die App zeigt den Chart ab hier und alle Blöcke seit dann
    day_start = int(now.astimezone(ZoneInfo("Europe/Rome")).replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    for tf, (df, full, mins) in dfs.items():
        shown = full.iloc[-SHOW:]
        first_t = int(shown.iloc[0].time.timestamp())
        vis = [b for b in show_blocks[tf]
               if b["t"] >= first_t and b["status"] != "ungueltig"
               and (b["adj"] or not ADJACENT)
               and (b["fvg"] or not b["fvg_known"] or tf == "H1")]
        times = [int(x.timestamp()) for x in df.time]
        unit2 = "letzten 4 Std." if tf == "M5" else "letzten 2 Tage"
        zones = [zone_out(b, df, times, levels, unit2, tf, trend, dec) for b in vis]
        # Chart: mindestens die letzten SHOW Kerzen, sonst ab Tagesbeginn (je nachdem was weiter zurückreicht)
        src = full[full.time >= pd.Timestamp(min(day_start, first_t), unit="s", tz="UTC")]
        candles = [{
            "t": int(r.time.timestamp()),
            "o": round(float(r.open), dec), "h": round(float(r.high), dec),
            "l": round(float(r.low), dec), "c": round(float(r.close), dec),
        } for r in src.itertuples()]
        # alle gültigen Zonen seit Tagesbeginn (gleiche Filter wie oben), auch ungültige gedämpft, für die Tagesansicht
        day_zones = [zone_out(b, df, times, levels, unit2, tf, trend, dec) for b in show_blocks[tf]
                     if b["t"] >= day_start and (b["adj"] or not ADJACENT) and (b["fvg"] or not b["fvg_known"] or tf == "H1")]
        # gültige Zonen der HIST_TAGE Tage davor, mit Kennzeichen hist: App-Fußzeile, Chart und Zonenregeln nutzen sie, die Testtrades nicht
        day_zones += [dict(zone_out(b, df, times, levels, unit2, tf, trend, dec), hist=True)
                      for b in hist_blocks(show_blocks[tf], day_start, tf)]
        # nur Anzeige: M5-Orderblock mit Kerzen zwischen Block und Impuls (sonst nicht im Chart, weil ADJACENT gilt)
        anzeige = []
        if tf == "M5":
            anzeige = [anzeige_out(b, dec, trend) for b in show_blocks[tf]
                       if not b["adj"] and b["status"] != "ungueltig" and b["t"] >= first_t]
            anzeige += [dict(anzeige_out(b, dec, trend), art="impuls") for b in impuls
                        if b["status"] != "ungueltig" and b["t"] >= first_t]
        frames[tf] = {"candles": candles, "blocks": zones, "day": day_zones, "day_start": day_start,
                      "anzeige": anzeige}
    # M15: nur Anzeige (kein Alarm, keine Statistik, keine Order). Ein Fehler hier betrifft nur diesen Reiter.
    try:
        m15 = m15_frame(h, epic, levels, trend, dec, now, day_start)
        if m15:
            frames["M15"] = m15
    except Exception as e:
        print(name, "M15-Anzeige-Fehler:", e)
    # D: Tages-Orderblöcke (Tageschart), nur zur Anzeige. Keine Meldung, keine Statistik, keine Order.
    try:
        d1 = d1_frame(d1_full, levels, trends.get("D1") or "neutral", dec)
        if d1:
            frames["D"] = d1
    except Exception as e:
        print(name, "D-Anzeige-Fehler:", e)
    # LTF-Statistiktest: H1-Zone, Bestaetigung auf M5 (nur Statistik, keine Meldung)
    try:
        ltf_tr = ltf_trades(h1c, m5c, m5_full, blocks["H1"])
    except Exception as e:
        print(name, "LTF-Test-Fehler:", e)
        ltf_tr = []

    return {
        "key": key, "name": name, "epic": epic, "dec": dec, "trend": trend, "trends": trends,
        "struktur": struktur(h1c),
        "struktur_wechsel": struktur_wechsel(h1c),
        "price": round(float(m5_full["close"].iloc[-1]), dec), "levels": levels, "keyl": keyl, "frames": frames,
        "stats": stats, "trades": trades, "ema_trades": ema_trades, "struk_trades": struk_trades,
        "ltf_trades": ltf_tr,
    }


def main():
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(minutes=WINDOW_MIN)
    notify_ok = now.weekday() < 5
    state = load_state()
    try:
        with open("docs/data.json") as f:
            prev = json.load(f)
        old = {m["key"]: m for m in prev.get("markets", [])}
    except Exception:
        prev, old = {}, {}
    if prev.get("stats_rule") != STATS_RULE:
        # neue Statistikregel: gespeicherte Testtrades (auch Gegen-Trend) verwerfen, Statistik baut sich neu auf
        prev = {}
    h = login()
    out = []
    for key, name, cands, dec, step in MARKETS:
        try:
            m = process_market(h, state, now, cutoff, notify_ok, key, name, cands, dec, step,
                               old.get(key, {}).get("epic"))
            print(name, m["epic"], "ok, Trend", m["trend"])
            out.append(m)
        except Exception as e:
            print(name, "Fehler:", e)
            if key in old:
                o = old[key]
                o["stale"] = True
                out.append(o)
    os.makedirs("docs", exist_ok=True)
    try:
        log, archive, since = merge_log(prev, out, now)
    except Exception as e:
        print("Log-Fehler:", e)
        log, archive, since = prev.get("log", []), prev.get("archive", {}), prev.get("log_since")

    # EMA-13-Variante: eigene Speicherung, nur Statistik (kein Alarm, keine Order)
    ema_prev = {"log": prev.get("ema_log", []), "archive": prev.get("ema_archive", {}),
                "log_since": prev.get("ema_log_since")}
    ema_in = [{"key": m["key"], "stale": m.get("stale", False), "trades": m.get("ema_trades", [])} for m in out]
    try:
        elog, earchive, esince = merge_log(ema_prev, ema_in, now)
    except Exception as e:
        print("EMA-Log-Fehler:", e)
        elog, earchive, esince = ema_prev["log"], ema_prev["archive"], ema_prev["log_since"]
    for m, e in zip(out, ema_in):
        m["ema_stats"] = e.get("stats", {})
        m["ema_trades"] = e.get("trades", [])

    # LTF-Test: eigene Speicherung, nur Statistik
    ltf_prev = {"log": prev.get("ltf_log", []), "archive": prev.get("ltf_archive", {}),
                "log_since": prev.get("ltf_log_since")}
    ltf_in = [{"key": m["key"], "stale": m.get("stale", False), "trades": m.get("ltf_trades", [])} for m in out]
    try:
        llog, larchive, lsince = merge_log(ltf_prev, ltf_in, now)
    except Exception as e:
        print("LTF-Log-Fehler:", e)
        llog, larchive, lsince = ltf_prev["log"], ltf_prev["archive"], ltf_prev["log_since"]
    for m, e in zip(out, ltf_in):
        m["ltf_stats"] = e.get("stats", {})
        m["ltf_trades"] = e.get("trades", [])

    # Struktur-Variante: eigene Speicherung, nur Statistik (kein Alarm, keine Order)
    struk_prev = {"log": prev.get("struk_log", []), "archive": prev.get("struk_archive", {}),
                  "log_since": prev.get("struk_log_since")}
    struk_in = [{"key": m["key"], "stale": m.get("stale", False), "trades": m.get("struk_trades", [])} for m in out]
    try:
        slog, sarchive, ssince = merge_log(struk_prev, struk_in, now)
    except Exception as e:
        print("Struktur-Log-Fehler:", e)
        slog, sarchive, ssince = struk_prev["log"], struk_prev["archive"], struk_prev["log_since"]
    for m, e in zip(out, struk_in):
        m["struk_stats"] = e.get("stats", {})
        m["struk_trades"] = e.get("trades", [])

    # Langzeit-Statistik (stats_long.py, eigener taeglicher Lauf): ersetzt die Zaehler, wenn vorhanden und passend.
    # Die Testtrade-Listen bleiben wie bisher aus dem 14-Tage-Speicher. Alarme haengen nicht daran.
    long = load_long()
    long_meta = None
    if long:
        lm = {x["key"]: x for x in long.get("markets", [])}
        for m in out:
            x = lm.get(m["key"])
            if x:
                m["stats"] = x["stats"]
                m["ema_stats"] = x["ema_stats"]
                m["ltf_stats"] = x["ltf_stats"]
                if "struk_stats" in x:
                    m["struk_stats"] = x["struk_stats"]
        long_meta = {"computed": long.get("computed"), "days": long.get("days")}

    with open("docs/data.json", "w") as f:
        json.dump({"updated": now.isoformat(), "stats_rule": STATS_RULE, "markets": out, "log": log,
                   "archive": archive, "log_since": since,
                   "ema_log": elog, "ema_archive": earchive, "ema_log_since": esince,
                   "ltf_log": llog, "ltf_archive": larchive, "ltf_log_since": lsince,
                   "struk_log": slog, "struk_archive": sarchive, "struk_log_since": ssince,
                   "stats_long": long_meta},
                  f, separators=(",", ":"))
    save_state(state)


if __name__ == "__main__":
    main()
