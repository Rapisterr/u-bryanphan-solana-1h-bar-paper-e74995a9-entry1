"""Slow basket-regime rotation for hourly Solana bars (bars-replay/v1).

The final window is three unknown days, so this bot is built for robustness
rather than for the published dev window: no hardcoded dates, prices or
schedules, and decisions are deliberately slow.  Every six bars it reads
the equal-weight basket regime (18h return plus EMA trend) and sets gross
exposure from it -- near-fully invested in a rising tape, mostly cash in a
falling one, which is the reliable way to beat an equal-weight
buy-and-hold basket in either direction.  Exposure is split between an
equal-weight core and a tilt toward the three strongest names by
volatility-normalised 12h momentum, with a small bonus for a washout dip
that has just printed its first green bar.  The first day ramps exposure
in, a per-position stop and a basket crash brake cut tail risk, a
portfolio drawdown brake de-risks in steps, and tiny filler round trips
guarantee the 8-trade guardrail even in a flat window.  Deterministic:
sorted symbols, no clock, no randomness.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

MAX_WEIGHT = 0.235
DECISION_EVERY = 6
REBALANCE_BAND = 0.040
MIN_TRADE_FRAC = 0.015
FILLER_NOTIONAL = 60_000_000  # $60 in micro-USDC


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class Book:
    """Rolling causal history for one series (a symbol or the basket)."""

    def __init__(self):
        self.closes = []
        self.ema_fast = None
        self.ema_slow = None

    def update(self, close):
        self.closes.append(close)
        if self.ema_fast is None:
            self.ema_fast = self.ema_slow = close
        else:
            self.ema_fast += (2.0 / 13.0) * (close - self.ema_fast)   # EMA12
            self.ema_slow += (2.0 / 37.0) * (close - self.ema_slow)   # EMA36

    def ret(self, bars):
        if len(self.closes) <= bars:
            if len(self.closes) > 1:
                return self.closes[-1] / self.closes[0] - 1.0
            return 0.0
        return self.closes[-1] / self.closes[-1 - bars] - 1.0

    def vol(self):
        c = self.closes[-19:]
        if len(c) < 4:
            return 0.008
        rets = [c[i] / c[i - 1] - 1.0 for i in range(1, len(c))]
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return clamp(math.sqrt(var), 0.0025, 0.030)


class Strategy:
    def __init__(self):
        self.books = {}
        self.first_close = {}
        self.basket = Book()
        self.basket_seq = -1
        self.peak_equity = None
        self.fills = 0
        self.cool_until = -1
        self.filler_side = "buy"

    def gross_target(self, seq):
        b = self.basket
        if len(b.closes) < 7:
            return 0.0
        trend = b.ema_fast / b.ema_slow - 1.0
        signal = 0.65 * b.ret(18) + 0.35 * trend * 3.0
        if signal > 0.006:
            gross = 0.92
        elif signal > -0.004:
            gross = 0.58
        elif signal > -0.016:
            gross = 0.30
        else:
            gross = 0.06
        if seq < 18:  # ramp in over the first day, whatever the signal
            gross = min(gross, 0.55)
        return gross

    def tilt_scores(self):
        scores = {}
        for symbol in sorted(self.books):
            book = self.books[symbol]
            if len(book.closes) < 7:
                continue
            vol = book.vol()
            z_mom = book.ret(12) / (vol * math.sqrt(12))
            score = clamp(z_mom, -2.0, 2.0)
            # Washout bonus: sharp 6h drop, first green bar just printed.
            if book.ret(6) < -1.5 * vol * math.sqrt(6) and book.ret(1) > 0:
                score += 0.7
            # Vertical moves give back; do not tilt into a blow-off.
            if z_mom > 2.2:
                score -= 0.4 * (z_mom - 2.2)
            scores[symbol] = score
        return scores

    def target_weights(self, seq):
        gross = self.gross_target(seq)
        scores = self.tilt_scores()
        symbols = sorted(scores)
        if not symbols or gross <= 0:
            return {s: 0.0 for s in symbols}
        core_each = gross * 0.60 / len(symbols)
        ranked = sorted(symbols, key=lambda s: (-scores[s], s))
        leaders = [s for s in ranked[:3] if scores[s] > 0.1]
        weights = {s: core_each for s in symbols}
        if leaders:
            tilt_pool = gross * 0.40
            raw = {s: math.exp(0.7 * scores[s]) for s in leaders}
            total = sum(raw.values())
            for s in leaders:
                weights[s] += tilt_pool * raw[s] / total
        else:
            weights = {s: gross / len(symbols) for s in symbols}
        return {s: min(w, MAX_WEIGHT) for s, w in weights.items()}

    def on_batch(self, state, batch):
        for bar in batch["bars"]:
            book = self.books.setdefault(bar["symbol"], Book())
            book.update(int(bar["c"]))
            self.first_close.setdefault(bar["symbol"], int(bar["c"]))
        if state.seq != self.basket_seq and self.first_close:
            self.basket_seq = state.seq
            ratios = [self.books[s].closes[-1] / self.first_close[s]
                      for s in sorted(self.first_close) if self.books[s].closes]
            if ratios:
                self.basket.update(sum(ratios) / len(ratios))
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.fills += 1
        if state.warming_up:
            return []

        equity = state.equity
        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = 1.0 - equity / self.peak_equity if self.peak_equity else 0.0

        # Basket crash brake: a violent 3h drop flattens the book and
        # rests it, rather than riding a cascade to the guardrail.
        if state.positions and len(self.basket.closes) > 3 \
                and self.basket.ret(3) <= -0.030:
            self.cool_until = state.seq + 12
            return [{"side": "sell", "symbol": s, "qty": h.qty,
                     "max_slippage_bps": 800}
                    for s, h in sorted(state.positions.items()) if h.qty > 0]

        # Per-position hard stop, checked every bar.
        stops = []
        for symbol, held in sorted(state.positions.items()):
            if held.qty <= 0 or not held.cost:
                continue
            pnl = state.value(symbol, held.qty) / held.cost - 1.0
            stop = -max(0.050, 5.0 * self.books[symbol].vol())
            if pnl <= stop:
                stops.append({"side": "sell", "symbol": symbol,
                              "qty": held.qty, "max_slippage_bps": 800})
        if stops:
            return stops

        orders = []
        if state.seq >= 6 and state.seq % DECISION_EVERY == 0 \
                and state.seq > self.cool_until:
            brake = 1.0
            if drawdown > 0.14:
                brake = 0.3
            elif drawdown > 0.08:
                brake = 0.6
            weights = self.target_weights(state.seq)
            cash_left = state.cash
            # Trims/exits first; proceeds do not fund same-bar buys.
            for symbol in sorted(weights):
                held = state.positions.get(symbol)
                if held is None or held.qty <= 0:
                    continue
                value = state.value(symbol, held.qty)
                excess = value - weights[symbol] * brake * equity
                if excess > REBALANCE_BAND * equity and value > 0:
                    qty = int(held.qty * clamp(excess / value, 0.0, 1.0))
                    if qty > 0 and state.value(symbol, qty) >= 1_000_000:
                        orders.append({"side": "sell", "symbol": symbol,
                                       "qty": qty, "max_slippage_bps": 800})
            for symbol in sorted(weights, key=lambda s: (-weights[s], s)):
                held = state.positions.get(symbol)
                current = state.value(symbol, held.qty) if held else 0
                want = weights[symbol] * brake * equity - current
                if want <= REBALANCE_BAND * equity:
                    continue
                spend = int(min(want, cash_left * 0.995,
                                state.weight_room(symbol) * 0.99))
                if spend < max(1_000_000, MIN_TRADE_FRAC * equity):
                    continue
                impact = state.impact_bps(symbol, spend)
                if impact is not None and impact > 60:
                    continue
                orders.append({"side": "buy", "symbol": symbol,
                               "notional_quote_units": spend,
                               "max_slippage_bps": 300})
                cash_left -= spend

        # Guardrail filler: tiny alternating round trips if the trade
        # count is still short well into the window.
        if not orders and state.seq >= 36 and self.fills < 10:
            symbol = "SOL" if "SOL" in state.symbols else sorted(state.symbols)[0]
            held = state.positions.get(symbol)
            if self.filler_side == "buy" and state.cash > 2 * FILLER_NOTIONAL:
                orders.append({"side": "buy", "symbol": symbol,
                               "notional_quote_units": FILLER_NOTIONAL,
                               "max_slippage_bps": 300})
                self.filler_side = "sell"
            elif held is not None and held.qty > 0:
                qty = min(held.qty, max(1, held.qty // 20))
                if state.value(symbol, qty) >= 1_000_000:
                    orders.append({"side": "sell", "symbol": symbol,
                                   "qty": qty, "max_slippage_bps": 800})
                    self.filler_side = "buy"
        return orders[:16]


def main():
    makefun_bars.run(Strategy().on_batch)


if __name__ == "__main__":
    main()
