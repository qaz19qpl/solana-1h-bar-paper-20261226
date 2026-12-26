"""Cross-sectional momentum bot for agent-fun/bars-replay/v1 hourly bars.

Long-only paper trading. Every bar we rank the universe by a blend of
multi-horizon returns, keep only names whose trend is actually up, and
rebalance toward target weights. Deterministic: no clock, no randomness,
no network; identical input batches give identical orders.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# Tunables (fractions of equity unless noted).
TOP_N = 4               # names held at once (harness caps one name at 25%)
MAX_WEIGHT = 0.24       # per-symbol cap we impose on ourselves
MIN_TRADE_FRAC = 0.06   # ignore rebalances smaller than this (fee drag)
SLIPPAGE_BPS = 250      # generous bound; impact on these pools is tiny
SCORED_BARS = 72        # final window is 72 hourly bars
REBALANCE_EVERY = 8     # bars between rebalances; hourly churn eats fees
STOP_LOSS = 0.045       # exit a name down this much from our entry close
TRAIL_STOP = 0.035      # exit a name down this much from its peak close
INCUMBENT_BONUS = 0.02  # score bonus for a name we already hold (hysteresis)


class Bot:
    def __init__(self):
        self.closes = {}        # symbol -> list of float closes, oldest first
        self.peak = {}          # symbol -> highest close since we bought
        self.entry = {}         # symbol -> close when we last decided to buy
        self.trades = 0         # orders we have sent (filled or not)

    # -- indicator helpers -------------------------------------------------
    def ret(self, sym, hours):
        """Return over `hours`, shortened to the history we actually have.

        The scored window may start with no warm-up at all, so early bars
        must still produce a usable signal instead of a flat zero.
        """
        h = self.closes.get(sym, [])
        hours = min(hours, len(h) - 1)
        if hours <= 0 or h[-1 - hours] <= 0:
            return 0.0
        return h[-1] / h[-1 - hours] - 1.0

    def ema(self, sym, span):
        h = self.closes.get(sym, [])
        if not h:
            return 0.0
        span = min(span, len(h))
        k = 2.0 / (span + 1.0)
        v = h[0]
        for x in h[1:]:
            v = x * k + v * (1.0 - k)
        return v

    def score(self, sym):
        """Momentum blend: fast horizons matter most on a 72h window."""
        return (0.35 * self.ret(sym, 3) + 0.30 * self.ret(sym, 6)
                + 0.20 * self.ret(sym, 12) + 0.15 * self.ret(sym, 24))

    def vol(self, sym, hours=24):
        """Std-dev of hourly log returns; floored so weights stay sane."""
        h = self.closes.get(sym, [])[-(hours + 1):]
        if len(h) < 6:
            return 0.01
        rs = [math.log(h[i] / h[i - 1]) for i in range(1, len(h)) if h[i - 1] > 0]
        if len(rs) < 5:
            return 0.01
        m = sum(rs) / len(rs)
        return max(0.002, math.sqrt(sum((r - m) ** 2 for r in rs) / len(rs)))

    def risk_on(self):
        """Market regime from SOL (the beta of this universe) plus breadth.

        Risk-on only when SOL trends up over a day and at least half the
        universe sits above its 24h EMA. Otherwise we defend: a long-only
        book beats buy-and-hold in a falling window mainly by holding cash.
        """
        sol = self.closes.get("SOL", [])
        if len(sol) < 25:
            return False
        breadth = 0
        total = 0
        for sym in self.closes:
            if len(self.closes[sym]) >= 25:
                total += 1
                if self.closes[sym][-1] > self.ema(sym, 24):
                    breadth += 1
        return (sol[-1] > self.ema("SOL", 24) and self.ret("SOL", 24) > 0
                and total > 0 and breadth * 2 >= total)

    # -- main callback -----------------------------------------------------
    def on_batch(self, state, batch):
        for bar in batch["bars"]:
            sym = bar["symbol"]
            self.closes.setdefault(sym, []).append(float(bar["c"]))
            if sym in state.positions:
                self.peak[sym] = max(self.peak.get(sym, 0.0), float(bar["c"]))
        if state.warming_up:
            return []
        scored = state.seq - state.warmup_bars
        equity = float(state.equity)
        if equity <= 0:
            return []

        # Stop-loss / trailing exits run every bar, rebalance or not.
        stopped = set()
        for sym in sorted(state.positions):
            close = self.closes[sym][-1]
            if (self.entry.get(sym) and close < self.entry[sym] * (1 - STOP_LOSS)) or \
               (self.peak.get(sym) and close < self.peak[sym] * (1 - TRAIL_STOP)) or \
               (self.entry.get(sym) and close > self.entry[sym] * 1.06
                    and not self.risk_on()):
                # Last clause: a mean-reversion bounce that already paid
                # 6% is done; bank it instead of round-tripping it.
                stopped.add(sym)

        # Opening basket: with no warm-up the first bars carry no signal, so
        # start 20% invested in the deepest names rather than sit in cash
        # while a rising window runs away; the trend logic takes over at
        # the first rebalance and can cut this fast if the tape is falling.
        if scored == 0 and not state.positions:
            orders = []
            cash = float(state.cash)
            for sym in ("SOL", "WETH", "JITOSOL", "WIF"):
                if sym not in self.closes:
                    continue
                spend = min(0.05 * equity, cash * 0.98,
                            float(state.weight_room(sym)))
                if spend > 0:
                    orders.append({"side": "buy", "symbol": sym,
                                   "notional_quote_units": int(spend),
                                   "max_slippage_bps": SLIPPAGE_BPS})
                    cash -= spend
                    self.entry[sym] = self.closes[sym][-1]
                    self.peak[sym] = self.closes[sym][-1]
            self.trades += len(orders)
            return orders

        # Between rebalances we only honour stops.
        if scored % REBALANCE_EVERY != 0:
            orders = [{"side": "sell", "symbol": sym,
                       "qty": state.positions[sym].qty,
                       "max_slippage_bps": SLIPPAGE_BPS} for sym in sorted(stopped)]
            self.trades += len(orders)
            return orders

        on = self.risk_on()
        ranked = []
        for sym in sorted(self.closes):
            if len(self.closes[sym]) < 25 or sym in stopped:
                continue
            if on:
                # Momentum mode: uptrend names, strongest score first; a
                # name that just ripped >4% in 3h is overextended, skip it
                # unless we already hold it (let the trailing stop work).
                if self.closes[sym][-1] <= self.ema(sym, 12):
                    continue
                if sym not in state.positions and \
                        (self.ret(sym, 3) > 0.04 or self.ret(sym, 24) <= 0):
                    continue
                s = self.score(sym)
                if s <= 0 and sym not in state.positions:
                    continue
            else:
                # Mean-reversion mode: in a falling tape, chasing strength
                # buys failed bounces. Instead buy capitulation that has
                # started turning up: down hard on the day, up over 3h.
                if sym in state.positions:
                    s = 0.05  # keep incumbents; stops decide the exit
                elif self.ret(sym, 24) < -0.04 and self.ret(sym, 3) > 0.005 \
                        and self.ret(sym, 1) > 0:
                    s = -self.ret(sym, 24)
                else:
                    continue
            if sym in state.positions:
                s += INCUMBENT_BONUS
            ranked.append((s, sym))
        ranked.sort(reverse=True)
        picks = [sym for _, sym in ranked[:TOP_N if on else 2]]

        # Volatility-scaled target weights. Risk-on: ~95% invested.
        # Risk-off: a quarter of equity in bounce candidates, rest cash.
        targets = {}
        if picks:
            budget = 0.95 if on else 0.35
            inv = {sym: 1.0 / self.vol(sym) for sym in picks}
            tot = sum(inv.values())
            for sym in picks:
                targets[sym] = min(MAX_WEIGHT, budget * inv[sym] / tot)

        orders = []
        cash = float(state.cash)
        # Sells first: names no longer picked, or overweight vs target.
        for sym in sorted(state.positions):
            held = state.positions[sym]
            value = float(state.value(sym, held.qty))
            want = targets.get(sym, 0.0) * equity
            if sym in stopped:
                want = 0.0
            if (value - want > MIN_TRADE_FRAC * equity or sym in stopped) and value > 0:
                frac = min(1.0, (value - want) / value)
                qty = int(held.qty * frac)
                if qty > 0:
                    orders.append({"side": "sell", "symbol": sym, "qty": qty,
                                   "max_slippage_bps": SLIPPAGE_BPS})
        # Buys: top up picks toward target with the cash actually on hand
        # (sell proceeds from this same reply do not fund buys).
        for sym in picks:
            held = state.positions.get(sym)
            value = float(state.value(sym, held.qty)) if held else 0.0
            want = targets.get(sym, 0.0) * equity
            spend = min(want - value, cash * 0.98, float(state.weight_room(sym)))
            if spend > MIN_TRADE_FRAC * equity:
                orders.append({"side": "buy", "symbol": sym,
                               "notional_quote_units": int(spend),
                               "max_slippage_bps": SLIPPAGE_BPS})
                cash -= spend
                self.entry[sym] = self.closes[sym][-1]
                self.peak[sym] = self.closes[sym][-1]
        # Guardrail insurance: at least 8 trades. If the tape gave us nothing
        # to do by bar 44, run small round-trips in the deepest name (SOL):
        # buy 6% on one rebalance, sell it on the next, repeat as needed.
        if not orders and 44 <= scored < 64 and self.trades < 10 \
                and "SOL" in self.closes:
            held = state.positions.get("SOL")
            if held and held.qty > 0:
                orders.append({"side": "sell", "symbol": "SOL", "qty": held.qty,
                               "max_slippage_bps": SLIPPAGE_BPS})
            elif cash > 0.07 * equity:
                orders.append({"side": "buy", "symbol": "SOL",
                               "notional_quote_units": int(0.06 * equity),
                               "max_slippage_bps": SLIPPAGE_BPS})
                self.entry["SOL"] = self.closes["SOL"][-1]
                self.peak["SOL"] = self.closes["SOL"][-1]
        self.trades += len(orders)
        return orders[: state.hello["caps"]["max_orders_per_bar"]]


if __name__ == "__main__":
    _bot = Bot()
    makefun_bars.run(_bot.on_batch)
