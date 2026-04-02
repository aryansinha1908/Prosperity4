"""
Realistic Grid Search with PASSIVE FILL modeling.

In Prosperity:
1. SNIPING: Our order crosses the existing book = immediate fill
2. PENNYING: We place at best_bid+1 or best_ask-1 = we sit in the book
   and NPC market orders fill us.

For the offline sim, we model passive fills probabilistically:
- If our buy is at best_bid+1, and the NEXT tick the market trades near that price,
  then our order was likely filled.
- More concretely: if next-tick ask <= our_buy_price, we got filled as a maker.

This matches the Prosperity engine: NPC flow crosses our passive orders.
"""
import pandas as pd
import glob
import numpy as np
from itertools import product as iproduct
import time

csv_files = glob.glob("TUTORIAL_ROUND_1/prices_*.csv")
df_list = [pd.read_csv(f, sep=";") for f in csv_files]
data = pd.concat(df_list, ignore_index=True)
POSITION_LIMIT = 80

# ===================================================================
# TOMATOES
# ===================================================================
tom = data[data['product'] == 'TOMATOES'].copy()
tom.sort_values(by=['day', 'timestamp'], inplace=True)
tom.reset_index(drop=True, inplace=True)

t_ask1 = tom['ask_price_1'].values.astype(int)
t_bid1 = tom['bid_price_1'].values.astype(int)
t_avol1 = np.abs(tom['ask_volume_1'].values.astype(int))
t_bvol1 = np.abs(tom['bid_volume_1'].values.astype(int))
t_avol2 = np.abs(tom['ask_volume_2'].fillna(0).values.astype(int))
t_bvol2 = np.abs(tom['bid_volume_2'].fillna(0).values.astype(int))
t_has_ask2 = ~np.isnan(tom['ask_price_2'].values)
t_has_bid2 = ~np.isnan(tom['bid_price_2'].values)
t_ask2_int = np.where(t_has_ask2, tom['ask_price_2'].fillna(0).values.astype(int), 999999)
t_bid2_int = np.where(t_has_bid2, tom['bid_price_2'].fillna(0).values.astype(int), 0)
t_micro = np.where(
    t_avol1 + t_bvol1 > 0,
    (t_bid1 * t_avol1 + t_ask1 * t_bvol1) / (t_avol1 + t_bvol1),
    (t_ask1 + t_bid1) / 2.0
)
t_deep_bid = t_bvol1 + t_bvol2
t_deep_ask = t_avol1 + t_avol2
t_obi = np.where(t_deep_bid + t_deep_ask > 0, (t_deep_bid - t_deep_ask) / (t_deep_bid + t_deep_ask), 0.0)
t_n = len(tom)

print("=" * 70)
print("TOMATOES GRID SEARCH (with passive fill modeling)")
print("=" * 70)

best_tom_profit = -float('inf')
best_tom_params = {}

obi_weights = [0, 1, 2, 3, 4, 5, 6, 8]
ar_w4_values = [0.7, 0.8, 0.9]
base_margins = [1, 2, 3]
skew_powers = [1, 2, 3]
max_skews = [2, 3, 4, 5]
# For passive orders, tier1_frac determines how much vol goes to the penny level
tier1_fractions = [0.5, 0.6, 0.7, 0.8, 1.0]

total_combos = len(obi_weights)*len(ar_w4_values)*len(base_margins)*len(skew_powers)*len(max_skews)*len(tier1_fractions)
print(f"Testing {total_combos} combos...")
t0 = time.time()
combo_count = 0

for obi_w, ar_w4, bm, skew_pow, max_skew, t1_frac in iproduct(
    obi_weights, ar_w4_values, base_margins, skew_powers, max_skews, tier1_fractions
):
    combo_count += 1
    rem = 1.0 - ar_w4
    ar_w3, ar_w2, ar_w1 = rem*0.5, rem*0.3, rem*0.2

    profit = 0.0
    pos = 0
    h0 = h1 = h2 = h3 = 0.0
    h_count = 0

    # Pending passive orders from previous tick
    pending_buy_price = 0
    pending_buy_vol = 0
    pending_sell_price = 0
    pending_sell_vol = 0

    for i in range(t_n):
        # 1. CHECK PASSIVE FILLS from previous tick
        # If current ask <= our pending buy, we got filled as maker
        if pending_buy_vol > 0 and t_ask1[i] <= pending_buy_price:
            fill = min(pending_buy_vol, t_avol1[i], POSITION_LIMIT - pos)
            if fill > 0:
                profit -= pending_buy_price * fill
                pos += fill
        # If current bid >= our pending sell, we got filled as maker
        if pending_sell_vol > 0 and t_bid1[i] >= pending_sell_price:
            fill = min(pending_sell_vol, t_bvol1[i], pos + POSITION_LIMIT)
            if fill > 0:
                profit += pending_sell_price * fill
                pos -= fill

        pending_buy_price = pending_buy_vol = 0
        pending_sell_price = pending_sell_vol = 0

        # 2. COMPUTE FAIR VALUE
        mc = t_micro[i]
        h0, h1, h2, h3 = h1, h2, h3, mc
        if h_count < 4:
            h_count += 1
        if h_count < 4:
            continue

        fv = ar_w4*h3 + ar_w3*h2 + ar_w2*h1 + ar_w1*h0
        fv += t_obi[i] * obi_w
        fv_int = int(round(fv))

        pr = pos / POSITION_LIMIT
        skew = int(round(max_skew * (abs(pr)**skew_pow) * (1 if pr>=0 else -1)))

        margin = bm
        pd_abs = abs(fv - h3)
        if pd_abs > 3.0: margin = bm + 2
        elif pd_abs > 1.5: margin = bm + 1
        if abs(pos) > 60: margin = 0

        ab = fv_int - margin - skew
        as_ = fv_int + margin - skew

        # 3. SNIPING: take existing book liquidity
        bl = POSITION_LIMIT - pos
        if bl > 0 and t_ask1[i] <= ab:
            take = min(bl, t_avol1[i])
            profit -= t_ask1[i] * take
            pos += take
            bl -= take
        if bl > 0 and t_has_ask2[i] and t_ask2_int[i] <= ab:
            take = min(bl, t_avol2[i])
            profit -= t_ask2_int[i] * take
            pos += take
            bl -= take

        sl = pos + POSITION_LIMIT
        if sl > 0 and t_bid1[i] >= as_:
            take = min(sl, t_bvol1[i])
            profit += t_bid1[i] * take
            pos -= take
            sl -= take
        if sl > 0 and t_has_bid2[i] and t_bid2_int[i] >= as_:
            take = min(sl, t_bvol2[i])
            profit += t_bid2_int[i] * take
            pos -= take
            sl -= take

        # 4. PASSIVE ORDERS: penny the book
        bl = POSITION_LIMIT - pos
        if bl > 0:
            target_buy = t_bid1[i] + 1 if t_bid1[i] > 0 else ab
            target_buy = min(target_buy, ab)
            pending_buy_price = target_buy
            pending_buy_vol = int(bl * t1_frac)

        sl = pos + POSITION_LIMIT
        if sl > 0:
            target_sell = t_ask1[i] - 1 if t_ask1[i] > 0 else as_
            target_sell = max(target_sell, as_)
            pending_sell_price = target_sell
            pending_sell_vol = int(sl * t1_frac)

    final_mid = (t_ask1[-1] + t_bid1[-1]) / 2.0
    profit += pos * final_mid

    if profit > best_tom_profit:
        best_tom_profit = profit
        best_tom_params = {
            'obi_weight': obi_w, 'ar_w4': ar_w4, 'base_margin': bm,
            'skew_power': skew_pow, 'max_skew': max_skew, 'tier1_frac': t1_frac
        }

    if combo_count % 200 == 0:
        elapsed = time.time() - t0
        rate = combo_count / elapsed
        eta = (total_combos - combo_count) / rate
        print(f"  [{combo_count}/{total_combos}] best={best_tom_profit:.1f} | {rate:.1f}/s | ETA {eta:.0f}s")

print(f"\n{'='*50}")
print(f"TOMATOES BEST PROFIT: {best_tom_profit:.1f}")
print(f"TOMATOES BEST PARAMS: {best_tom_params}")
print(f"{'='*50}")

# ===================================================================
# EMERALDS
# ===================================================================
em = data[data['product'] == 'EMERALDS'].copy()
em.sort_values(by=['day', 'timestamp'], inplace=True)
em.reset_index(drop=True, inplace=True)

e_ask1 = em['ask_price_1'].values.astype(int)
e_bid1 = em['bid_price_1'].values.astype(int)
e_avol1 = np.abs(em['ask_volume_1'].values.astype(int))
e_bvol1 = np.abs(em['bid_volume_1'].values.astype(int))
e_avol2 = np.abs(em['ask_volume_2'].fillna(0).values.astype(int))
e_bvol2 = np.abs(em['bid_volume_2'].fillna(0).values.astype(int))
e_has_ask2 = ~np.isnan(em['ask_price_2'].values)
e_has_bid2 = ~np.isnan(em['bid_price_2'].values)
e_ask2_int = np.where(e_has_ask2, em['ask_price_2'].fillna(0).values.astype(int), 999999)
e_bid2_int = np.where(e_has_bid2, em['bid_price_2'].fillna(0).values.astype(int), 0)
e_n = len(em)

print(f"\n{'='*70}")
print("EMERALDS GRID SEARCH (with passive fill modeling)")
print(f"{'='*70}")

best_em_profit = -float('inf')
best_em_params = {}

fair_value = 10000
em_margins = [1, 2, 3, 4, 5, 6, 7, 8]
em_max_skews = [2, 3, 4, 5]
em_skew_powers = [1, 2, 3]
low_pos_thresholds = [10, 20, 30, 40, 80]  # 80 = always use low_pos_margin
low_pos_margins = [1, 2, 3, 4, 5, 6, 7, 8]
em_tier1_fracs = [0.5, 0.7, 1.0]

total_em = len(em_margins)*len(em_max_skews)*len(em_skew_powers)*len(low_pos_thresholds)*len(low_pos_margins)*len(em_tier1_fracs)
print(f"Testing {total_em} combos...")
t0 = time.time()
combo_count = 0

for bm, max_skew, skew_pow, lp_thresh, lp_margin, t1_frac in iproduct(
    em_margins, em_max_skews, em_skew_powers, low_pos_thresholds, low_pos_margins, em_tier1_fracs
):
    combo_count += 1
    profit = 0.0
    pos = 0

    pending_buy_price = pending_buy_vol = 0
    pending_sell_price = pending_sell_vol = 0

    for i in range(e_n):
        # Check passive fills
        if pending_buy_vol > 0 and e_ask1[i] <= pending_buy_price:
            fill = min(pending_buy_vol, e_avol1[i], POSITION_LIMIT - pos)
            if fill > 0:
                profit -= pending_buy_price * fill
                pos += fill
        if pending_sell_vol > 0 and e_bid1[i] >= pending_sell_price:
            fill = min(pending_sell_vol, e_bvol1[i], pos + POSITION_LIMIT)
            if fill > 0:
                profit += pending_sell_price * fill
                pos -= fill

        pending_buy_price = pending_buy_vol = 0
        pending_sell_price = pending_sell_vol = 0

        if abs(pos) < lp_thresh:
            margin = lp_margin
        else:
            margin = bm

        pr = pos / POSITION_LIMIT
        skew = int(round(max_skew * (abs(pr)**skew_pow) * (1 if pr>=0 else -1)))

        ab = fair_value - margin - skew
        as_ = fair_value + margin - skew

        # Sniping
        bl = POSITION_LIMIT - pos
        if bl > 0 and e_ask1[i] <= ab:
            take = min(bl, e_avol1[i])
            profit -= e_ask1[i] * take
            pos += take
            bl -= take
        if bl > 0 and e_has_ask2[i] and e_ask2_int[i] <= ab:
            take = min(bl, e_avol2[i])
            profit -= e_ask2_int[i] * take
            pos += take
            bl -= take

        sl = pos + POSITION_LIMIT
        if sl > 0 and e_bid1[i] >= as_:
            take = min(sl, e_bvol1[i])
            profit += e_bid1[i] * take
            pos -= take
            sl -= take
        if sl > 0 and e_has_bid2[i] and e_bid2_int[i] >= as_:
            take = min(sl, e_bvol2[i])
            profit += e_bid2_int[i] * take
            pos -= take
            sl -= take

        # Passive penny orders
        bl = POSITION_LIMIT - pos
        if bl > 0:
            target_buy = e_bid1[i] + 1 if e_bid1[i] > 0 else ab
            target_buy = min(target_buy, ab)
            pending_buy_price = target_buy
            pending_buy_vol = int(bl * t1_frac)

        sl = pos + POSITION_LIMIT
        if sl > 0:
            target_sell = e_ask1[i] - 1 if e_ask1[i] > 0 else as_
            target_sell = max(target_sell, as_)
            pending_sell_price = target_sell
            pending_sell_vol = int(sl * t1_frac)

    profit += pos * fair_value
    if profit > best_em_profit:
        best_em_profit = profit
        best_em_params = {
            'base_margin': bm, 'max_skew': max_skew, 'skew_power': skew_pow,
            'low_pos_threshold': lp_thresh, 'low_pos_margin': lp_margin,
            'tier1_frac': t1_frac
        }

    if combo_count % 500 == 0:
        elapsed = time.time() - t0
        rate = combo_count / elapsed
        eta = (total_em - combo_count) / rate
        print(f"  [{combo_count}/{total_em}] best={best_em_profit:.1f} | {rate:.1f}/s | ETA {eta:.0f}s")

print(f"\n{'='*50}")
print(f"EMERALDS BEST PROFIT: {best_em_profit:.1f}")
print(f"EMERALDS BEST PARAMS: {best_em_params}")
print(f"{'='*50}")

print(f"\n{'='*70}")
print(f"TOTAL COMBINED PROFIT: {best_tom_profit + best_em_profit:.1f}")
print(f"TOMATOES: {best_tom_profit:.1f}  |  EMERALDS: {best_em_profit:.1f}")
print(f"{'='*70}")
