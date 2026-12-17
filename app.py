"""Paper-trading bot on Hyperliquid perps (public API, no keys, no real orders)."""
import copy, json, os, re, threading, time
from datetime import datetime, timezone
from urllib.parse import unquote
import pandas as pd, requests
from flask import Flask, jsonify, request, send_from_directory
import strategies

HL = "https://api.hyperliquid.xyz/info"
DATA = os.getenv("DATA_DIR", "data"); os.makedirs(DATA, exist_ok=True)
FILE = f"{DATA}/state.json"
TF_MS = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
CFG = dict(market="BTC", strategy="hp_filter", tf="1d", balance=10000.0, leverage=3.0,
           size_pct=100.0, slippage_pct=0.05, fee_pct=0.045, sl_pct=0.0, tp_pct=0.0,
           allow_short=True,
           hp_filter=dict(window=365, t1=10, t2=30, lam=0),
           knn=dict(T=5, train=730, z1=1.0, z2=0.0))
lock, wake = threading.RLock(), threading.Event()
app = Flask(__name__, static_folder="static")


def fresh():
    return dict(cfg=copy.deepcopy(CFG), running=False, cash=CFG["balance"], pos=None, trades=[],
                logs=[], curve=[], last_candle=None, signal=None, error=None, mid=None)

S = fresh()
if os.path.exists(FILE):
    try: S.update(json.load(open(FILE)))
    except Exception: pass


def save():
    with lock: json.dump(S, open(FILE, "w"))

def log(msg):
    S["logs"] = (S["logs"] + [dict(t=datetime.now(timezone.utc).strftime("%m-%d %H:%M:%S"), msg=msg)])[-200:]

def hl(payload):
    r = requests.post(HL, json=payload, timeout=15); r.raise_for_status(); return r.json()

_uni = [0, []]
def universe():
    if time.time() - _uni[0] > 3600:
        _uni[:] = [time.time(), [u["name"] for u in hl({"type": "meta"})["universe"] if not u.get("isDelisted")]]
    return _uni[1]

def parse_market(s):
    s = (s or "").strip()
    if "hyperliquid" in s.lower() or s.startswith("http"):
        m = re.search(r"/trade/([^/?#]+)", s)
        s = unquote(m.group(1)) if m else s
    s = re.sub(r"[-/_ ](USDC|USDT|USD|PERP)$", "", s, flags=re.I)
    for n in universe():
        if n.lower() == s.lower(): return n
    raise ValueError(f"'{s}' is not a Hyperliquid perp market")

def candles(coin, tf, n):
    end = int(time.time() * 1000)
    raw = hl({"type": "candleSnapshot", "req": {"coin": coin, "interval": tf,
              "startTime": end - (min(n, 4990) + 2) * TF_MS[tf], "endTime": end}})
    df = pd.DataFrame(raw)[["t", "o", "h", "l", "c", "v"]].astype(float)
    df.columns = ["ts", "open", "high", "low", "close", "volume"]
    df.index = pd.to_datetime(df.pop("ts"), unit="ms", utc=True)
    return df[df.index + pd.Timedelta(milliseconds=TF_MS[tf]) <= pd.Timestamp.now(tz="UTC")]  # closed only


def upnl(mid):
    p = S["pos"]; return p["side"] * p["qty"] * (mid - p["entry"]) if p and mid else 0.0

def equity(mid): return S["cash"] + upnl(mid)

def open_pos(side, px, c):
    eq = equity(px)
    fill = px * (1 + side * c["slippage_pct"] / 100)
    notional = eq * c["size_pct"] / 100 * c["leverage"]
    fee = notional * c["fee_pct"] / 100
    S["cash"] -= fee
    S["pos"] = dict(side=side, qty=notional / fill, entry=fill, notional=notional, lev=c["leverage"],
                    liq=fill * (1 - side * 0.95 / c["leverage"]),
                    sl=fill * (1 - side * c["sl_pct"] / 100) if c["sl_pct"] > 0 else None,
                    tp=fill * (1 + side * c["tp_pct"] / 100) if c["tp_pct"] > 0 else None,
                    t=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    log(f"OPEN {'LONG' if side == 1 else 'SHORT'} {c['market']} @ {fill:.6g} notional ${notional:.2f} fee ${fee:.2f}")

def close_pos(px, reason, c):
    p = S["pos"]; fill = px * (1 - p["side"] * c["slippage_pct"] / 100)
    pnl = p["side"] * p["qty"] * (fill - p["entry"])
    fee = p["qty"] * fill * c["fee_pct"] / 100
    S["cash"] += pnl - fee
    S["trades"].append(dict(market=c["market"], side=p["side"], entry=p["entry"], exit=fill,
                            pnl=pnl - fee, reason=reason, t_open=p["t"],
                            t_close=datetime.now(timezone.utc).isoformat(timespec="seconds")))
    S["pos"] = None
    log(f"CLOSE ({reason}) @ {fill:.6g} pnl ${pnl - fee:.2f}")


def tick():
    with lock: c = copy.deepcopy(S["cfg"])
    mid = float(hl({"type": "allMids"})[c["market"]])
    df = candles(c["market"], c["tf"], strategies.need(c["strategy"], c[c["strategy"]]) + 5)
    with lock:
        S["mid"] = mid; p = S["pos"]
        if p:
            s = p["side"]
            hit = lambda lvl, up: lvl and ((mid >= lvl) if up else (mid <= lvl))
            if hit(p["liq"], s == -1): close_pos(p["liq"], "liquidated", c)
            elif hit(p["sl"], s == -1): close_pos(p["sl"], "stop loss", c)
            elif hit(p["tp"], s == 1): close_pos(p["tp"], "take profit", c)
        ts = str(df.index[-1])
        if ts != S["last_candle"]:
            cur = S["pos"]["side"] if S["pos"] else 0
            w, info = strategies.signal(c["strategy"], df, c[c["strategy"]], c["tf"], cur)
            if w < 0 and not c["allow_short"]: w = 0
            S["signal"] = dict(candle=ts, weight=w, info=info)
            log(f"candle {ts[:16]} signal={w:+d} {info}")
            if S["pos"] and S["pos"]["side"] != w: close_pos(mid, "signal", c)
            if w and not S["pos"]: open_pos(w, mid, c)
            S["last_candle"] = ts
        S["curve"] = (S["curve"] + [[int(time.time()), round(equity(mid), 2)]])[-600:]


def loop():
    while True:
        wake.wait(15); wake.clear()
        if not S["running"]: continue
        try:
            tick(); S["error"] = None
        except Exception as e:
            S["error"] = str(e); log(f"error: {e}")
        save()


@app.get("/")
def index(): return send_from_directory("static", "index.html")

@app.get("/api/state")
def state():
    with lock:
        mid = S["mid"]; p = S["pos"]
        return jsonify(cfg=S["cfg"], running=S["running"], cash=S["cash"], equity=equity(mid), mid=mid,
                       pos=dict(p, upnl=upnl(mid)) if p else None, signal=S["signal"], error=S["error"],
                       trades=S["trades"][-50:][::-1], logs=S["logs"][-40:][::-1], curve=S["curve"])

@app.post("/api/config")
def config():
    d = request.get_json(force=True)
    with lock:
        c = copy.deepcopy(S["cfg"])
        try:
            c["market"] = parse_market(d.get("market", c["market"]))
            if S["pos"] and c["market"] != S["cfg"]["market"]: raise ValueError("Close the open position before changing market")
            c["strategy"] = d["strategy"] if d.get("strategy") in ("hp_filter", "knn") else c["strategy"]
            c["tf"] = d["tf"] if d.get("tf") in TF_MS else c["tf"]
            for k in ("balance", "leverage", "size_pct", "slippage_pct", "fee_pct", "sl_pct", "tp_pct"):
                c[k] = float(d.get(k, c[k]))
            if not (1 <= c["leverage"] <= 50 and 0 < c["size_pct"] <= 100 and c["balance"] > 0
                    and min(c["slippage_pct"], c["fee_pct"], c["sl_pct"], c["tp_pct"]) >= 0):
                raise ValueError("Invalid number: leverage 1-50, size 1-100%, others >= 0")
            c["allow_short"] = bool(d.get("allow_short", c["allow_short"]))
            for s in ("hp_filter", "knn"):
                for k, v in (d.get(s) or {}).items():
                    if k in c[s]: c[s][k] = float(v)
        except (ValueError, KeyError, TypeError, requests.RequestException) as e:
            return jsonify(error=str(e)), 400
        if (c["market"], c["tf"], c["strategy"]) != (S["cfg"]["market"], S["cfg"]["tf"], S["cfg"]["strategy"]):
            S["last_candle"] = None
        S["cfg"] = c; log("config saved")
    save(); return jsonify(ok=True, cfg=c)

@app.post("/api/control")
def control():
    a = (request.get_json(force=True) or {}).get("action")
    with lock:
        if a == "start": S["running"] = True; S["last_candle"] = None; log("bot started"); wake.set()
        elif a == "stop": S["running"] = False; log("bot stopped (position kept)")
        elif a == "close" and S["pos"]:
            close_pos(S["mid"] or S["pos"]["entry"], "manual", S["cfg"])
        elif a == "reset":
            cfg = S["cfg"]; S.update(fresh()); S["cfg"] = cfg; S["cash"] = cfg["balance"]; log("reset")
        else: return jsonify(error="unknown action"), 400
    save(); return jsonify(ok=True)


threading.Thread(target=loop, daemon=True).start()
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 8000)), threaded=True)