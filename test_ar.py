import pandas as pd
import glob

# Load dataset
csv_files = glob.glob("TUTORIAL_ROUND_1/prices_*.csv")
if not csv_files:
    print("NO FILES FOUND")
    exit(0)

df_list = [pd.read_csv(f, sep=";") for f in csv_files]
data = pd.concat(df_list, ignore_index=True)
tomatoes = data[data['product'] == 'TOMATOES'].copy()
tomatoes.sort_values(by=['day', 'timestamp'], inplace=True)
tomatoes.reset_index(drop=True, inplace=True)

best_profit = -float('inf')
best_params = {}

print("Running Detailed AR Offline Simulator...")

weights_pool = [
    (0.8, 0.1, 0.05, 0.05),
    (0.6, 0.2, 0.1, 0.1),
    (0.5, 0.25, 0.15, 0.10), # MSE winner
    (0.45, 0.25, 0.20, 0.10), # User's original
    (0.40, 0.30, 0.20, 0.10),
    (0.35, 0.25, 0.25, 0.15)
]

margins_pool = [
    (1, 3), (1, 4), (1, 5),
    (2, 4), (2, 5), (2, 6)
]

for w in weights_pool:
    for m in margins_pool:
        w4, w3, w2, w1 = w
        m1, m2 = m
        
        simulated_profit = 0
        current_position = 0
        history = []
        
        # We track our active limits placed AT TIMESTAMP T, 
        # and see if they get hit AT TIMESTAMP T+1.
        active_buy_levels = []
        active_sell_levels = []
        
        for index, row in tomatoes.iterrows():
            ask = row['ask_price_1']
            bid = row['bid_price_1']
            
            # 1. PROCESS FILLS FROM PREVIOUS TICK'S LIMITS
            # If the market ask DROPS to our bid limit or lower, we got filled!
            for limit_price, vol in active_buy_levels:
                if ask <= limit_price:  # The seller hit our bid!
                    simulated_profit -= limit_price * vol
                    current_position += vol
                    
            # If the market bid RISES to our ask limit or higher, we got filled!
            for limit_price, vol in active_sell_levels:
                if bid >= limit_price:  # The buyer hit our ask!
                    simulated_profit += limit_price * (-vol) # vol is negative here
                    current_position += vol

            active_buy_levels = []
            active_sell_levels = []

            # 2. PLACE NEW LIMIT ORDERS
            mid_price = (ask + bid) / 2
            history.append(mid_price)
            if len(history) > 4:
                history.pop(0)
                
            if len(history) == 4:
                p1, p2, p3, p4 = history
                fair_value = (w4 * p4) + (w3 * p3) + (w2 * p2) + (w1 * p1)
                fv_int = int(round(fair_value))
                
                # BUY LOGIC
                buy_vol_avail = 80 - current_position
                if buy_vol_avail > 0:
                    vol = min(buy_vol_avail, 30)
                    active_buy_levels.append((fv_int - m1, vol))
                    buy_vol_avail -= vol
                if buy_vol_avail > 0:
                    active_buy_levels.append((fv_int - m2, buy_vol_avail))
                    
                # SELL LOGIC
                sell_vol_avail = -80 - current_position
                if sell_vol_avail < 0:
                    vol = max(sell_vol_avail, -30)
                    active_sell_levels.append((fv_int + m1, vol))  # vol is negative
                    sell_vol_avail -= vol
                if sell_vol_avail < 0:
                    active_sell_levels.append((fv_int + m2, sell_vol_avail))
                    
        # Close out remaining
        if current_position != 0:
            final_mid = (tomatoes.iloc[-1]['ask_price_1'] + tomatoes.iloc[-1]['bid_price_1']) / 2
            simulated_profit += (current_position * final_mid)
            
        print(f"Weights:{w} Margins:{m} -> Target Profit: {simulated_profit}")
        if simulated_profit > best_profit:
            best_profit = simulated_profit
            best_params = {'weights': w, 'margins': m}

print("\n--- WINNING PARAMETERS ---")
print(f"Optimal AR Weights: {best_params['weights']}")
print(f"Optimal Margins: {best_params['margins']}")
print(f"Algorithm Offline Profit: {best_profit}")
