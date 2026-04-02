from datamodel import OrderDepth, UserId, TradingState, Order
from typing import List, Dict
import json

class Trader:
    def run(self, state: TradingState):
        result = {}
        
        memory: Dict[str, any] = {}
        if state.traderData != "":
            try:
                memory = json.loads(state.traderData)
            except Exception:
                pass

        POSITION_LIMITS = {
            "EMERALDS": 80,
            "TOMATOES": 80
        }

        for product in state.order_depths.keys():
            order_book: OrderDepth = state.order_depths[product]
            orders: List[Order] = []
            
            position_limit = POSITION_LIMITS.get(product, 0)
            if position_limit == 0:
                continue
                
            current_position = state.position.get(product, 0)
            
            # ── Extract Full Order Book (sorted for multi-level sweep) ────
            # Sell orders: {price: -qty}, sorted ascending (cheapest first)
            sell_levels = sorted(order_book.sell_orders.items(), key=lambda x: x[0])
            # Buy orders: {price: +qty}, sorted descending (most expensive first)
            buy_levels = sorted(order_book.buy_orders.items(), key=lambda x: -x[0])
            
            best_ask = sell_levels[0][0] if sell_levels else 0
            best_ask_amount = sell_levels[0][1] if sell_levels else 0  # negative
            best_bid = buy_levels[0][0] if buy_levels else 0
            best_bid_amount = buy_levels[0][1] if buy_levels else 0  # positive

            # ========================================================
            # EMERALDS: Order Book Dominance (Max Vol + Pennying)
            # ========================================================
            if product == "EMERALDS":
                fair_value = 10000
                
                skew = int(round((current_position / position_limit) * 2.5))
                base_margin = 1 
                
                acceptable_buy = fair_value - base_margin - skew
                acceptable_sell = fair_value + base_margin - skew
                
                # --- BUY ENGINE ---
                buy_volume_left = position_limit - current_position
                
                # 1. Multi-level sniper: sweep ALL sell levels at or below our price
                for price, qty in sell_levels:
                    if price > acceptable_buy or buy_volume_left <= 0:
                        break
                    take_vol = min(buy_volume_left, -qty)
                    if take_vol > 0:
                        orders.append(Order(product, price, take_vol))
                        buy_volume_left -= take_vol
                        
                # 2. Pennying Volumetric Maker — FULL remaining volume at penny
                if buy_volume_left > 0:
                    target_buy = best_bid + 1 if best_bid > 0 else acceptable_buy
                    target_buy = min(target_buy, acceptable_buy)
                    orders.append(Order(product, target_buy, buy_volume_left))
                    
                # --- SELL ENGINE ---
                sell_volume_left = -position_limit - current_position
                
                # 1. Multi-level sniper: sweep ALL buy levels at or above our price
                for price, qty in buy_levels:
                    if price < acceptable_sell or sell_volume_left >= 0:
                        break
                    take_vol = max(sell_volume_left, -qty)
                    if take_vol < 0:
                        orders.append(Order(product, price, take_vol))
                        sell_volume_left -= take_vol
                        
                # 2. Pennying Volumetric Maker — FULL remaining volume at penny
                if sell_volume_left < 0:
                    target_sell = best_ask - 1 if best_ask > 0 else acceptable_sell
                    target_sell = max(target_sell, acceptable_sell)
                    orders.append(Order(product, target_sell, sell_volume_left))
                    
                result[product] = orders

            # ========================================================
            # TOMATOES: AR Model + Micro-Price + Volatility Scaling
            # ========================================================
            elif product == "TOMATOES":
                if "TOMATOES_PRICES" not in memory:
                    memory["TOMATOES_PRICES"] = []
                
                if best_ask > 0 and best_bid > 0:
                    ask_vol = -best_ask_amount
                    bid_vol = best_bid_amount
                    if ask_vol + bid_vol > 0:
                        micro_price = (best_bid * ask_vol + best_ask * bid_vol) / (ask_vol + bid_vol)
                    else:
                        micro_price = (best_ask + best_bid) / 2
                        
                    memory["TOMATOES_PRICES"].append(micro_price)
                    if len(memory["TOMATOES_PRICES"]) > 4:
                        memory["TOMATOES_PRICES"].pop(0)

                fair_value = None
                if len(memory.get("TOMATOES_PRICES", [])) == 4:
                    p1, p2, p3, p4 = memory["TOMATOES_PRICES"]
                    # Proven AR(4) weights
                    fair_value = (0.80 * p4) + (0.10 * p3) + (0.05 * p2) + (0.05 * p1)

                if fair_value is not None:
                    fv_int = int(round(fair_value))
                    skew = int(round((current_position / position_limit) * 3))
                    
                    # --- Volatility Expansion ---
                    base_margin = 1
                    current_micro = memory["TOMATOES_PRICES"][-1]
                    price_diff = abs(fair_value - current_micro)
                    
                    if price_diff > 1.5:
                        base_margin = 2
                    if price_diff > 3.0:
                        base_margin = 3
                        
                    # Emergency inventory dump
                    if abs(current_position) > 60:
                        base_margin = 0
                    
                    acceptable_buy = fv_int - base_margin - skew
                    acceptable_sell = fv_int + base_margin - skew
                    
                    # --- BUY ENGINE ---
                    buy_volume_left = position_limit - current_position
                    
                    # 1. Multi-level sniper: sweep ALL sell levels
                    for price, qty in sell_levels:
                        if price > acceptable_buy or buy_volume_left <= 0:
                            break
                        take_vol = min(buy_volume_left, -qty)
                        if take_vol > 0:
                            orders.append(Order(product, price, take_vol))
                            buy_volume_left -= take_vol
                            
                    # 2. Pennying Volumetric Maker — FULL volume at penny
                    if buy_volume_left > 0:
                        target_buy = best_bid + 1 if best_bid > 0 else acceptable_buy
                        target_buy = min(target_buy, acceptable_buy)
                        orders.append(Order(product, target_buy, buy_volume_left))
                        
                    # --- SELL ENGINE ---
                    sell_volume_left = -position_limit - current_position
                    
                    # 1. Multi-level sniper: sweep ALL buy levels
                    for price, qty in buy_levels:
                        if price < acceptable_sell or sell_volume_left >= 0:
                            break
                        take_vol = max(sell_volume_left, -qty)
                        if take_vol < 0:
                            orders.append(Order(product, price, take_vol))
                            sell_volume_left -= take_vol
                            
                    # 2. Pennying Volumetric Maker — FULL volume at penny
                    if sell_volume_left < 0:
                        target_sell = best_ask - 1 if best_ask > 0 else acceptable_sell
                        target_sell = max(target_sell, acceptable_sell)
                        orders.append(Order(product, target_sell, sell_volume_left))

                result[product] = orders

        new_trader_data = json.dumps(memory)
        return result, 0, new_trader_data
