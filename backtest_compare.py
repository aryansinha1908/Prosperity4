"""
Comprehensive Backtester: Simulates BOTH the old and new trading bots
against historical data, reporting separate EMERALDS and TOMATOES P&L.

Models:
1. Sniping fills (immediate, against existing book)
2. Passive fills (penny orders filled by NPC flow on the next tick)
"""
import pandas as pd
import glob
import numpy as np
import json
import math
import sys

# ===== LOAD DATA =====
csv_files = glob.glob("TUTORIAL_ROUND_1/prices_*.csv")
if not csv_files:
    print("ERROR: No CSV files found in TUTORIAL_ROUND_1/")
    sys.exit(1)

df_list = [pd.read_csv(f, sep=";") for f in csv_files]
data = pd.concat(df_list, ignore_index=True)
data.sort_values(by=['day', 'timestamp'], inplace=True)
data.reset_index(drop=True, inplace=True)

POSITION_LIMIT = 80

def simulate_bot(version="new"):
    """Run a full simulation of the trading bot."""
    
    profits = {"EMERALDS": 0.0, "TOMATOES": 0.0}
    positions = {"EMERALDS": 0, "TOMATOES": 0}
    fills = {"EMERALDS": 0, "TOMATOES": 0}
    memory = {}

    # Per-product tracking by timestamp
    products = ["EMERALDS", "TOMATOES"]
    
    for product in products:
        prod_data = data[data['product'] == product].copy()
        prod_data.sort_values(by=['day', 'timestamp'], inplace=True)
        prod_data.reset_index(drop=True, inplace=True)
        
        pos = 0
        profit = 0.0
        fill_count = 0
        
        # Pending passive orders from previous tick
        pending_buys = []   # [(price, vol)]
        pending_sells = []  # [(price, vol)]
        
        # Memory for AR
        price_history = []
        
        n = len(prod_data)
        
        for i in range(n):
            row = prod_data.iloc[i]
            
            ask1 = int(row['ask_price_1'])
            bid1 = int(row['bid_price_1'])
            avol1 = abs(int(row['ask_volume_1']))
            bvol1 = abs(int(row['bid_volume_1']))
            
            has_ask2 = pd.notna(row.get('ask_price_2'))
            has_bid2 = pd.notna(row.get('bid_price_2'))
            ask2 = int(row['ask_price_2']) if has_ask2 else None
            bid2 = int(row['bid_price_2']) if has_bid2 else None
            avol2 = abs(int(row['ask_volume_2'])) if has_ask2 else 0
            bvol2 = abs(int(row['bid_volume_2'])) if has_bid2 else 0
            
            # ── PROCESS PASSIVE FILLS from previous tick ──
            for buy_price, buy_vol in pending_buys:
                # Our buy limit fills if the market ask drops to our price
                if ask1 <= buy_price:
                    fill = min(buy_vol, avol1, POSITION_LIMIT - pos)
                    if fill > 0:
                        profit -= buy_price * fill
                        pos += fill
                        fill_count += 1
                        
            for sell_price, sell_vol in pending_sells:
                # Our sell limit fills if the market bid rises to our price
                if bid1 >= sell_price:
                    fill = min(sell_vol, bvol1, pos + POSITION_LIMIT)
                    if fill > 0:
                        profit += sell_price * fill
                        pos -= fill
                        fill_count += 1
            
            pending_buys = []
            pending_sells = []
            
            # ── Build sell_levels and buy_levels ──
            sell_levels = [(ask1, avol1)]
            if ask2 is not None:
                sell_levels.append((ask2, avol2))
            sell_levels.sort(key=lambda x: x[0])
            
            buy_levels_list = [(bid1, bvol1)]
            if bid2 is not None:
                buy_levels_list.append((bid2, bvol2))
            buy_levels_list.sort(key=lambda x: -x[0])
            
            total_bid_vol = bvol1 + bvol2
            total_ask_vol = avol1 + avol2
            
            # ══════════════════════════════════════════════════════
            #  COMPUTE ORDERS (matching main.py logic)
            # ══════════════════════════════════════════════════════
            
            if product == "EMERALDS":
                fair_value = 10000
                
                if version == "new":
                    # New: emergency skew at extreme positions
                    pos_ratio = pos / POSITION_LIMIT
                    if abs(pos) > 60:
                        skew = int(round(5 * pos_ratio))
                    else:
                        skew = int(round(2.5 * pos_ratio))
                    base_margin = 1
                else:
                    # Old bot logic
                    skew = int(round((pos / POSITION_LIMIT) * 2.5))
                    base_margin = 1
                
                acceptable_buy = fair_value - base_margin - skew
                acceptable_sell = fair_value + base_margin - skew
                
                # BUY ENGINE
                buy_left = POSITION_LIMIT - pos
                
                if version == "new":
                    # Multi-level sweep
                    for price, vol in sell_levels:
                        if price > acceptable_buy or buy_left <= 0:
                            break
                        take = min(buy_left, vol)
                        if take > 0:
                            profit -= price * take
                            pos += take
                            buy_left -= take
                            fill_count += 1
                    
                    # 2-tier passive
                    if buy_left > 0:
                        t1 = max(1, int(buy_left * 0.6))
                        tb1 = min(bid1 + 1, acceptable_buy) if bid1 > 0 else acceptable_buy
                        pending_buys.append((tb1, t1))
                        buy_left -= t1
                    if buy_left > 0:
                        tb2 = max(acceptable_buy - 1, fair_value - 8)
                        pending_buys.append((tb2, buy_left))
                else:
                    # Old: single-level snipe + single penny
                    if ask1 > 0 and ask1 <= acceptable_buy:
                        take = min(buy_left, avol1)
                        if take > 0:
                            profit -= ask1 * take
                            pos += take
                            buy_left -= take
                            fill_count += 1
                    if buy_left > 0:
                        tb = min(bid1 + 1, acceptable_buy) if bid1 > 0 else acceptable_buy
                        pending_buys.append((tb, buy_left))
                
                # SELL ENGINE
                sell_left = pos + POSITION_LIMIT
                
                if version == "new":
                    for price, vol in buy_levels_list:
                        if price < acceptable_sell or sell_left <= 0:
                            break
                        take = min(sell_left, vol)
                        if take > 0:
                            profit += price * take
                            pos -= take
                            sell_left -= take
                            fill_count += 1
                    
                    if sell_left > 0:
                        t1 = max(1, int(sell_left * 0.6))
                        ts1 = max(ask1 - 1, acceptable_sell) if ask1 > 0 else acceptable_sell
                        pending_sells.append((ts1, t1))
                        sell_left -= t1
                    if sell_left > 0:
                        ts2 = min(acceptable_sell + 1, fair_value + 8)
                        pending_sells.append((ts2, sell_left))
                else:
                    if bid1 > 0 and bid1 >= acceptable_sell:
                        take = min(sell_left, bvol1)
                        if take > 0:
                            profit += bid1 * take
                            pos -= take
                            sell_left -= take
                            fill_count += 1
                    if sell_left > 0:
                        ts = max(ask1 - 1, acceptable_sell) if ask1 > 0 else acceptable_sell
                        pending_sells.append((ts, sell_left))
            
            elif product == "TOMATOES":
                # ── Micro-price ──
                if avol1 + bvol1 > 0:
                    micro = (bid1 * avol1 + ask1 * bvol1) / (avol1 + bvol1)
                else:
                    micro = (ask1 + bid1) / 2
                
                price_history.append(micro)
                if len(price_history) > 4:
                    price_history.pop(0)
                
                if len(price_history) < 4:
                    continue
                
                p1, p2, p3, p4 = price_history
                
                if version == "new":
                    # New AR weights + OBI
                    fair_value = 0.90*p4 + 0.05*p3 + 0.03*p2 + 0.02*p1
                    
                    if total_bid_vol + total_ask_vol > 0:
                        obi = (total_bid_vol - total_ask_vol) / (total_bid_vol + total_ask_vol)
                        fair_value += obi * 4
                    
                    fv_int = int(round(fair_value))
                    pos_ratio = pos / POSITION_LIMIT
                    skew = int(round(5 * pos_ratio))
                    
                    base_margin = 1
                    pd_abs = abs(fair_value - p4)
                    if pd_abs > 3.0: base_margin = 3
                    elif pd_abs > 1.5: base_margin = 2
                    
                    if total_bid_vol + total_ask_vol > 0:
                        obi_val = abs((total_bid_vol - total_ask_vol) / (total_bid_vol + total_ask_vol))
                        if obi_val > 0.4:
                            base_margin += 1
                    
                    if abs(pos) > 60: base_margin = 0
                else:
                    # Old AR weights
                    fair_value = 0.80*p4 + 0.10*p3 + 0.05*p2 + 0.05*p1
                    fv_int = int(round(fair_value))
                    skew = int(round((pos / POSITION_LIMIT) * 3))
                    
                    base_margin = 1
                    pd_abs = abs(fair_value - price_history[-1])
                    if pd_abs > 1.5: base_margin = 2
                    if pd_abs > 3.0: base_margin = 3
                    if abs(pos) > 60: base_margin = 0
                
                acceptable_buy = fv_int - base_margin - skew
                acceptable_sell = fv_int + base_margin - skew
                
                # BUY ENGINE
                buy_left = POSITION_LIMIT - pos
                
                if version == "new":
                    for price, vol in sell_levels:
                        if price > acceptable_buy or buy_left <= 0:
                            break
                        take = min(buy_left, vol)
                        if take > 0:
                            profit -= price * take
                            pos += take
                            buy_left -= take
                            fill_count += 1
                    
                    if buy_left > 0:
                        t1 = max(1, int(buy_left * 0.5))
                        tb1 = min(bid1 + 1, acceptable_buy) if bid1 > 0 else acceptable_buy
                        pending_buys.append((tb1, t1))
                        buy_left -= t1
                    if buy_left > 0:
                        pending_buys.append((acceptable_buy - 2, buy_left))
                else:
                    if ask1 > 0 and ask1 <= acceptable_buy:
                        take = min(buy_left, avol1)
                        if take > 0:
                            profit -= ask1 * take
                            pos += take
                            buy_left -= take
                            fill_count += 1
                    if buy_left > 0:
                        tb = min(bid1 + 1, acceptable_buy) if bid1 > 0 else acceptable_buy
                        pending_buys.append((tb, buy_left))
                
                # SELL ENGINE
                sell_left = pos + POSITION_LIMIT
                
                if version == "new":
                    for price, vol in buy_levels_list:
                        if price < acceptable_sell or sell_left <= 0:
                            break
                        take = min(sell_left, vol)
                        if take > 0:
                            profit += price * take
                            pos -= take
                            sell_left -= take
                            fill_count += 1
                    
                    if sell_left > 0:
                        t1 = max(1, int(sell_left * 0.5))
                        ts1 = max(ask1 - 1, acceptable_sell) if ask1 > 0 else acceptable_sell
                        pending_sells.append((ts1, t1))
                        sell_left -= t1
                    if sell_left > 0:
                        pending_sells.append((acceptable_sell + 2, sell_left))
                else:
                    if bid1 > 0 and bid1 >= acceptable_sell:
                        take = min(sell_left, bvol1)
                        if take > 0:
                            profit += bid1 * take
                            pos -= take
                            sell_left -= take
                            fill_count += 1
                    if sell_left > 0:
                        ts = max(ask1 - 1, acceptable_sell) if ask1 > 0 else acceptable_sell
                        pending_sells.append((ts, sell_left))
        
        # Close out remaining position at final mid
        final_mid = (prod_data.iloc[-1]['ask_price_1'] + prod_data.iloc[-1]['bid_price_1']) / 2
        if product == "EMERALDS":
            final_mid = 10000  # Emeralds always revert to 10000
        profit += pos * final_mid
        
        profits[product] = profit
        positions[product] = pos
        fills[product] = fill_count
    
    return profits, positions, fills


# ===== RUN COMPARISON =====
print("=" * 70)
print("  TRADING BOT BACKTEST COMPARISON")
print("=" * 70)

print("\n── OLD BOT ──────────────────────────────────────────────────────────")
old_profits, old_pos, old_fills = simulate_bot("old")
print(f"  EMERALDS:  Profit = {old_profits['EMERALDS']:>10.1f}  |  Fills = {old_fills['EMERALDS']:>5}  |  Final Pos = {old_pos['EMERALDS']}")
print(f"  TOMATOES:  Profit = {old_profits['TOMATOES']:>10.1f}  |  Fills = {old_fills['TOMATOES']:>5}  |  Final Pos = {old_pos['TOMATOES']}")
old_total = old_profits['EMERALDS'] + old_profits['TOMATOES']
print(f"  {'─'*60}")
print(f"  TOTAL:     Profit = {old_total:>10.1f}")

print("\n── NEW BOT ──────────────────────────────────────────────────────────")
new_profits, new_pos, new_fills = simulate_bot("new")
print(f"  EMERALDS:  Profit = {new_profits['EMERALDS']:>10.1f}  |  Fills = {new_fills['EMERALDS']:>5}  |  Final Pos = {new_pos['EMERALDS']}")
print(f"  TOMATOES:  Profit = {new_profits['TOMATOES']:>10.1f}  |  Fills = {new_fills['TOMATOES']:>5}  |  Final Pos = {new_pos['TOMATOES']}")
new_total = new_profits['EMERALDS'] + new_profits['TOMATOES']
print(f"  {'─'*60}")
print(f"  TOTAL:     Profit = {new_total:>10.1f}")

print(f"\n── IMPROVEMENT ──────────────────────────────────────────────────────")
for p in ["EMERALDS", "TOMATOES"]:
    delta = new_profits[p] - old_profits[p]
    pct = (delta / abs(old_profits[p]) * 100) if old_profits[p] != 0 else float('inf')
    marker = "↑" if delta > 0 else ("↓" if delta < 0 else "─")
    print(f"  {p}:  {marker} {delta:>+10.1f}  ({pct:>+.1f}%)")

total_delta = new_total - old_total
total_pct = (total_delta / abs(old_total) * 100) if old_total != 0 else float('inf')
marker = "↑" if total_delta > 0 else ("↓" if total_delta < 0 else "─")
print(f"  {'─'*60}")
print(f"  TOTAL:     {marker} {total_delta:>+10.1f}  ({total_pct:>+.1f}%)")
print("=" * 70)
