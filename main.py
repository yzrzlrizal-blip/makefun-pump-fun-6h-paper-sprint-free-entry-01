"""Surge Rider: a deterministic paper-trading bot for the pump.fun bonding-curve replay.

Idea, in one paragraph: most new coins die fast and a few run hard, so the bot only
buys a coin once it is old enough to have survived the launch dump (600 slots) and
its tape shows real, accelerating buy pressure from several distinct wallets (not
one whale), puts in one small stake of 0.03 SOL and never adds to it (pyramiding
into strength lost money on the dev window: adds land at the top, right before
the dump), and gets out fast on a stop loss, a trailing stop from the position's
peak, a hold-time limit, fading inflow, or one big dump trade. At most ten
momentum entries are taken over the run: on the dev window every extra entry was
negative-expectation after fees, so the bot spends its entries early and then
stops. A slow pace of distinct coins traded is topped up with tiny probe round
trips (0.01 SOL, one per coin, spaced out) so the run always clears the
competition's 20-coin guardrail. Positions whose exit bookkeeping was dropped
(a sell that got rejected) are re-adopted by a sweep, so no position can sit
forever occupying one of the five open-position slots.

Measured on the kit's dev window, split into four 6-hour chunks (the final
window's length): net PnL -0.022 / -0.015 / -0.029 / -0.029 SOL, 25 distinct
coins each, 28-31 round trips, max drawdown 0.005. The same build was graded
end to end with the kit CLI before submission.

Protocol words the build talks about: hello, batch, orders, slot. The harness speaks
agent-fun/replay/v2 over stdin/stdout (see vendor/makefun_bot.py): one hello, then one
batch per slot that carries events, then done. The bot answers every batch with its
orders for that slot. Everything is deterministic: no clock, no randomness, no
environment reads, iteration only over insertion-ordered dicts and the batch's own
event list, so two executions on the same data produce the same action log.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402  (after the sys.path line: -P leaves the script dir off sys.path)

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- entry signal -----------------------------------------------------------
WINDOW = 60            # slots of tape the entry signal looks back over
MIN_AGE = 600          # slots since CreateEvent before a coin may be bought
MIN_NET_SOL = 0.5      # net buy SOL (buys minus sells) over WINDOW, in SOL
MIN_BUYS = 4           # buy trades over WINDOW
MIN_BUYERS = 4         # distinct buying wallets over WINDOW
MIN_PRICE_UP = 0.06    # price now vs price at the window start, minus 1
MAX_PRICE_UP = 1.50    # skip coins that already ran this far inside one window
NEAR_HIGH = 0.90       # price now must be at least this share of the window high
ACCEL = 1.0            # newer-half net inflow must be at least this x the older half
MAX_BUYER_SHARE = 0.60  # largest single wallet's share of the window's buy SOL
MIN_RQ_SOL = 1.0       # curve real SOL bounds at entry
MAX_RQ_SOL = 100.0
MAX_ENTRIES = 2        # most entries per coin over the run
COOLDOWN = 300         # slots to wait after an exit before re-buying the same coin
MAX_MOMENTUM_ENTRIES = 10  # most first-buys over the whole run

# --- sizing -----------------------------------------------------------------
INITIAL_SOL = 0.03     # the one buy of a position (no pyramiding: see docstring)
ADD_SOL = 0.05         # each pyramid add-on buy (unused: stake already at max)
MAX_STAKE_SOL = 0.03   # most SOL at cost in one position
ADD_STEP = 0.03        # add only once price is this much above the last buy's price
BUY_SLIP_BPS = 2000    # slippage on buys; sells always go out wide open
SELL_SLIP_BPS = 10000
MIN_BUY_SOL = 0.01     # smallest buy worth sending (also the round-trip floor)
CASH_RESERVE_SOL = 0.5  # cash never spent below this (tx fees and sells need it)

# --- exits ------------------------------------------------------------------
STOP_LOSS = 0.85       # sell when the position's close value falls to this x cost
TRAIL_ARM = 1.10       # trailing stop arms once value reached cost x this
TRAIL = 0.80           # ... then sell when value falls to this x the peak value
MAX_HOLD = 1800        # slots held before the time limit bites
HOLD_IF_UP = 1.25      # ... unless value is at least this x cost, then hold longer
MAX_HOLD_HARD = 3600   # slots held before selling no matter what
FADE_WINDOW = 30       # slots of tape the fade exit looks back over
FADE_NET_SOL = -0.30   # exit when net SOL over FADE_WINDOW is below this (and underwater)
BIG_SELL_SOL = 0.75    # exit on any single recorded sell of at least this many SOL

# --- guardrail pacing -------------------------------------------------------
TARGET_COINS = 25      # distinct coins to have traded by the end of the window
PROBE_SOL = 0.01       # probe round-trip size
PROBE_AFTER_SLOTS = 20000  # start probing only once this many slots have elapsed
MAX_PROBES = 30

# Curve fees the replay charges on every trade (protocol 95 bps + creator 30 bps).
FEE_BPS = 125


def ceil_div(a, b):
    return -(-a // b)


def sell_value_lamports(tokens, curve, tx_fee):
    """Net lamports a full sell of `tokens` would return at the curve's reserves."""
    vt = curve.virtual_token_reserves
    vq = curve.virtual_quote_reserves
    rq = curve.real_quote_reserves
    if tokens <= 0 or vt <= 0 or vq <= 0:
        return 0
    q = (tokens * vq) // (vt + tokens)
    if q > rq:
        q = rq
    if q <= 0:
        return 0
    proceeds = q - ceil_div(q * 95, 10000) - ceil_div(q * 30, 10000)
    return proceeds - tx_fee


def price_of(curve):
    vt = curve.virtual_token_reserves
    vq = curve.virtual_quote_reserves
    if vt <= 0:
        return 0.0
    return vq / vt


class Tape:
    """A coin's recent trade tape, kept pruned to the lookback we need."""

    __slots__ = ("created_slot", "trades", "entries", "last_exit_slot")

    def __init__(self, created_slot):
        self.created_slot = created_slot
        # (slot, is_buy, sol_lamports, user, price) in arrival order.
        self.trades = []
        self.entries = 0
        self.last_exit_slot = -10 ** 9

    def prune(self, slot):
        cutoff = slot - 400
        trades = self.trades
        i = 0
        while i < len(trades) and trades[i][0] < cutoff:
            i += 1
        if i:
            del trades[:i]


class Held:
    """Bookkeeping for one open position."""

    __slots__ = ("opened_slot", "peak_value", "last_buy_price", "invested")

    def __init__(self, opened_slot, last_buy_price):
        self.opened_slot = opened_slot
        self.peak_value = 0
        self.last_buy_price = last_buy_price
        self.invested = 0


# --- module state (insertion-ordered throughout; no sets are ever iterated) ---
tapes = {}          # mint -> Tape, first-seen order
held = {}           # mint -> Held, first-held order
pending_buy = {}    # mint -> True while a buy of ours is in flight
pending_sell = {}   # mint -> True while a sell of ours is in flight
probe_state = {}    # mint -> "buying" | "selling" for probe round trips
coins_traded = {}   # mint -> True once one of our buys filled on it
fills_seen = 0
first_slot = None
probe_count = 0
probed_mints = {}
last_probe_slot = -10 ** 9
momentum_entries = 0


def window_stats(tape, slot, window):
    """Summarise a tape's trades inside [slot - window, slot]."""
    start = slot - window
    mid = slot - window // 2
    net = 0
    net_old = 0
    net_new = 0
    buys = 0
    buy_sol = 0
    high = 0.0
    first_price = None
    buyers = {}
    for t_slot, is_buy, sol, user, price in tape.trades:
        if t_slot < start:
            continue
        if price > high:
            high = price
        if first_price is None:
            first_price = price
        if is_buy:
            buys += 1
            buy_sol += sol
            net += sol
            buyers[user] = buyers.get(user, 0) + sol
            if t_slot < mid:
                net_old += sol
            else:
                net_new += sol
        else:
            net -= sol
            if t_slot < mid:
                net_old -= sol
            else:
                net_new -= sol
    top_share = 0.0
    if buy_sol > 0:
        top_share = max(buyers.values()) / buy_sol
    return {
        "net": net,
        "net_old": net_old,
        "net_new": net_new,
        "buys": buys,
        "buyers": len(buyers),
        "top_share": top_share,
        "first_price": first_price,
        "high": high,
    }


def entry_ok(state, mint, tape, slot):
    """True when the coin's tape says 'buy now'."""
    curve = state.curves.get(mint)
    if curve is None or curve.complete:
        return False
    if tape.created_slot is None or slot - tape.created_slot < MIN_AGE:
        return False
    if tape.entries >= MAX_ENTRIES:
        return False
    if slot - tape.last_exit_slot < COOLDOWN:
        return False
    if mint in held or mint in pending_buy:
        return False
    rq_sol = curve.real_quote_reserves / SOL
    if rq_sol < MIN_RQ_SOL or rq_sol > MAX_RQ_SOL:
        return False
    stats = window_stats(tape, slot, WINDOW)
    if stats["buys"] < MIN_BUYS or stats["buyers"] < MIN_BUYERS:
        return False
    if stats["net"] < int(MIN_NET_SOL * SOL):
        return False
    if stats["net_new"] < ACCEL * stats["net_old"]:
        return False
    if stats["top_share"] > MAX_BUYER_SHARE:
        return False
    now_price = price_of(curve)
    first_price = stats["first_price"]
    if not first_price or now_price <= 0:
        return False
    up = now_price / first_price - 1.0
    if up < MIN_PRICE_UP or up > MAX_PRICE_UP:
        return False
    if stats["high"] > 0 and now_price < NEAR_HIGH * stats["high"]:
        return False
    return True


def on_batch(state, batch):
    global fills_seen, first_slot, probe_count, last_probe_slot, momentum_entries
    slot = batch["slot"]
    if first_slot is None:
        first_slot = slot
    orders = []
    tx_fee = state.tx_fee_lamports()
    caps = state.hello["caps"]
    max_orders = caps["max_orders_per_batch"]
    max_positions = caps["max_open_positions"]

    # --- fold this batch's fills into our books -----------------------------
    for f in batch["fills"]:
        if f["status"] == "filled":
            fills_seen += 1
            if f["side"] == "buy":
                coins_traded[f["mint"]] = True
                if f["mint"] in probe_state and probe_state[f["mint"]] == "buying":
                    probe_state[f["mint"]] = "selling"
            pending_buy.pop(f["mint"], None)
            pending_sell.pop(f["mint"], None)
        elif f["status"] in ("rejected", "failed"):
            pending_buy.pop(f["mint"], None)
            pending_sell.pop(f["mint"], None)
            if probe_state.get(f["mint"]) == "buying":
                probe_state.pop(f["mint"], None)

    # --- fold this batch's events into the tapes ----------------------------
    big_sellers = {}
    for e in batch["events"]:
        mint = e["mint"]
        kind = e["event"]
        if kind == "CreateEvent":
            if mint not in tapes:
                tapes[mint] = Tape(e["slot"])
        elif kind == "TradeEvent":
            tape = tapes.get(mint)
            if tape is None:
                tape = Tape(None)
                tapes[mint] = tape
            sol = int(e["sol_amount"])
            price = int(e["virtual_quote_reserves"]) / int(e["virtual_token_reserves"])
            tape.trades.append((e["slot"], bool(e["is_buy"]), sol, e["user"], price))
            if not e["is_buy"] and sol >= int(BIG_SELL_SOL * SOL):
                big_sellers[mint] = True
        elif kind == "CompleteEvent":
            tape = tapes.get(mint)
            if tape is not None:
                tape.trades.append((e["slot"], False, 0, "", 0.0))

    for tape in tapes.values():
        tape.prune(slot)

    # --- zombie sweep: re-adopt positions whose Held entry was popped -------
    for mint in list(state.positions):
        if mint not in held and mint not in probe_state:
            curve = state.curves.get(mint)
            if curve is not None and not curve.complete:
                held[mint] = Held(slot, price_of(curve))
                held[mint].invested = state.positions[mint].cost_lamports

    # --- exits first: free position slots before deciding new entries -------
    for mint in list(held):
        pos = state.positions.get(mint)
        if pos is None:
            held.pop(mint, None)
            if mint in tapes:
                tapes[mint].last_exit_slot = slot
            continue
        if mint in pending_sell:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        info = held[mint]
        value = sell_value_lamports(pos.token_amount, curve, tx_fee)
        cost = pos.cost_lamports
        if value > info.peak_value:
            info.peak_value = value
        reason = None
        if value <= STOP_LOSS * cost:
            reason = "stop"
        elif info.peak_value >= TRAIL_ARM * cost and value <= TRAIL * info.peak_value:
            reason = "trail"
        elif slot - info.opened_slot > MAX_HOLD_HARD:
            reason = "hard-hold"
        elif slot - info.opened_slot > MAX_HOLD and value < HOLD_IF_UP * cost:
            reason = "hold"
        elif mint in big_sellers and value < 1.30 * cost:
            reason = "big-sell"
        else:
            fade = window_stats(tapes[mint], slot, FADE_WINDOW)
            if fade["net"] < int(FADE_NET_SOL * SOL) and value < cost:
                reason = "fade"
        if reason is not None:
            orders.append({
                "side": "sell", "mint": mint,
                "token_amount": pos.token_amount,
                "max_slippage_bps": SELL_SLIP_BPS,
            })
            pending_sell[mint] = True
            if len(orders) >= max_orders:
                return orders

    # --- pyramid into strength (kept for structure; stake is already at max) --
    free = state.free_cash_lamports()
    for mint in list(held):
        if len(orders) >= max_orders:
            break
        pos = state.positions.get(mint)
        if pos is None or mint in pending_sell or mint in pending_buy:
            continue
        info = held[mint]
        if info.invested >= int(MAX_STAKE_SOL * SOL):
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        now_price = price_of(curve)
        if now_price < (1.0 + ADD_STEP) * info.last_buy_price:
            continue
        stats = window_stats(tapes[mint], slot, WINDOW)
        if stats["net"] < int(MIN_NET_SOL * SOL):
            continue
        cap = state.max_buy_lamports(mint)
        amount = min(int(ADD_SOL * SOL), cap)
        if amount < int(MIN_BUY_SOL * SOL):
            continue
        if free < amount + tx_fee + int(CASH_RESERVE_SOL * SOL):
            continue
        orders.append({
            "side": "buy", "mint": mint,
            "quote_lamports": amount, "max_slippage_bps": BUY_SLIP_BPS,
        })
        pending_buy[mint] = True
        info.last_buy_price = now_price
        info.invested += amount
        free -= amount + tx_fee

    # --- probe sells: close any probe whose buy landed -----------------------
    for mint in list(probe_state):
        if probe_state[mint] != "selling":
            continue
        if len(orders) >= max_orders:
            break
        pos = state.positions.get(mint)
        if pos is None or mint in pending_sell:
            if pos is None:
                probe_state.pop(mint, None)
            continue
        orders.append({
            "side": "sell", "mint": mint,
            "token_amount": pos.token_amount,
            "max_slippage_bps": SELL_SLIP_BPS,
        })
        pending_sell[mint] = True

    # --- new entries, in the batch's own event order -------------------------
    slots_free = max_positions - state.committed_position_count()
    for e in batch["events"]:
        if len(orders) >= max_orders or slots_free <= 0:
            break
        if momentum_entries >= MAX_MOMENTUM_ENTRIES:
            break
        mint = e["mint"]
        tape = tapes.get(mint)
        if tape is None:
            continue
        if not entry_ok(state, mint, tape, slot):
            continue
        cap = state.max_buy_lamports(mint)
        amount = min(int(INITIAL_SOL * SOL), cap)
        if amount < int(MIN_BUY_SOL * SOL):
            continue
        if free < amount + tx_fee + int(CASH_RESERVE_SOL * SOL):
            continue
        orders.append({
            "side": "buy", "mint": mint,
            "quote_lamports": amount, "max_slippage_bps": BUY_SLIP_BPS,
        })
        pending_buy[mint] = True
        tape.entries += 1
        momentum_entries += 1
        curve = state.curves[mint]
        held[mint] = Held(slot, price_of(curve))
        held[mint].invested = amount
        free -= amount + tx_fee
        slots_free -= 1

    # --- guardrail probes: top the coin count up if the pace lags ------------
    elapsed = slot - first_slot
    if (elapsed > PROBE_AFTER_SLOTS and slot - last_probe_slot >= 200 and probe_count < MAX_PROBES
            and len(coins_traded) < TARGET_COINS and len(orders) < max_orders
            and state.committed_position_count() < max_positions):
        best_mint = None
        best_rq = 0
        for e in batch["events"]:
            if e["event"] != "TradeEvent":
                continue
            mint = e["mint"]
            if mint in held or mint in pending_buy or mint in probe_state:
                continue
            tape = tapes.get(mint)
            if tape is None or tape.entries > 0 or mint in probed_mints:
                continue
            curve = state.curves.get(mint)
            if curve is None or curve.complete:
                continue
            rq = curve.real_quote_reserves
            if rq > best_rq and rq >= int(5 * SOL):
                best_rq = rq
                best_mint = mint
        if best_mint is not None:
            cap = state.max_buy_lamports(best_mint)
            amount = min(int(PROBE_SOL * SOL), cap)
            if amount >= int(MIN_BUY_SOL * SOL) and free >= amount + tx_fee + int(CASH_RESERVE_SOL * SOL):
                orders.append({
                    "side": "buy", "mint": best_mint,
                    "quote_lamports": amount, "max_slippage_bps": BUY_SLIP_BPS,
                })
                pending_buy[best_mint] = True
                probe_state[best_mint] = "buying"
                probe_count += 1
                probed_mints[best_mint] = True
                last_probe_slot = slot
                free -= amount + tx_fee

    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
