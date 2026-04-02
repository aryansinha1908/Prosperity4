import pandas as pd
import glob
import itertools

# Load all available historical data from the tutorial folder
csv_files = glob.glob("TUTORIAL_ROUND_1/prices_*.csv")
df_list = [pd.read_csv(f, sep=";") for f in csv_files]
data = pd.concat(df_list, ignore_index=True)

# Isolate just the Tomatoes
tomatoes = data[data['product'] == 'TOMATOES'].copy()
tomatoes.sort_values(by=['day', 'timestamp'], inplace=True)
tomatoes.reset_index(drop=True, inplace=True)

best_profit = -float('inf')
best_weights = None
best_margin = 0

# Test grid for AR weights
weight_pool = [
    (0.40, 0.30, 0.20, 0.10),
    (0.45, 0.25, 0.20, 0.10), # User's current
    (0.50, 0.25, 0.15, 0.10),
    (0.60, 0.20, 0.15, 0.05),
    (0.70, 0.15, 0.10, 0.05),
    (0.80, 0.10, 0.05, 0.05),
    (0.25, 0.25, 0.25, 0.25),
    (0.35, 0.35, 0.20, 0.10)
]

print("Running AR Order-Book Search...")

for weights in weight_pool:
    w4, w3, w2, w1 = weights
    for test_margin in [1, 2, 3, 4, 5]:
        
        simulated_profit = 0
        current_position = 0
        history = []
        
        for index, row in tomatoes.iterrows():
            ask = row['ask_price_1']
            bid = row['bid_price_1']
            mid_price = (ask + bid) / 2
            
            history.append(mid_price)
            if len(history) > 4:
                history.pop(0)
                
            if len(history) == 4:
                p1, p2, p3, p4 = history
                fair_value = (w4 * p4) + (w3 * p3) + (w2 * p2) + (w1 * p1)
                
                # Simulate the user's exact logic from their backtester
                if ask < (fair_value - test_margin) and current_position < 80:
                    simulated_profit -= ask 
                    current_position += 1
                    
                if bid > (fair_value + test_margin) and current_position > -80:
                    simulated_profit += bid
                    current_position -= 1
                    
        final_mid = (tomatoes.iloc[-1]['ask_price_1'] + tomatoes.iloc[-1]['bid_price_1']) / 2
        simulated_profit += (current_position * final_mid)
        
        print(f"Weights:{weights} Margin:{test_margin} -> Profit: {simulated_profit}")
        if simulated_profit > best_profit:
            best_profit = simulated_profit
            best_weights = weights
            best_margin = test_margin

print("\n--- WINNING AR PARAMETERS ---")
print(f"Optimal AR Weights (p4, p3, p2, p1): {best_weights}")
print(f"Optimal Margin: {best_margin}")
print(f"Maximum Theoretical Profit: {best_profit}")