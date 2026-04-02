import pandas as pd
import glob
import itertools

# Load dataset
csv_files = glob.glob("TUTORIAL_ROUND_1/prices_*.csv")
if not csv_files:
    print("NO FILES FOUND. Cannot compute.")
    exit(0)

df_list = [pd.read_csv(f, sep=";") for f in csv_files]
data = pd.concat(df_list, ignore_index=True)
tomatoes = data[data['product'] == 'TOMATOES'].copy()
tomatoes.sort_values(by=['day', 'timestamp'], inplace=True)
tomatoes.reset_index(drop=True, inplace=True)

# Generate list of micro-prices
micro_prices = []
for index, row in tomatoes.iterrows():
    ask = row['ask_price_1']
    bid = row['bid_price_1']
    ask_vol = row.get('ask_volume_1', 0)
    bid_vol = row.get('bid_volume_1', 0)
    
    # In CSV, volume values might be positive or missing. 
    # Usually ask volume in Prosperity CSV is positive.
    if pd.isna(ask_vol): ask_vol = 0
    if pd.isna(bid_vol): bid_vol = 0
    
    # Ensure they are absolute for volume weighting
    ask_vol = abs(ask_vol)
    bid_vol = abs(bid_vol)
    
    if ask_vol + bid_vol > 0:
        micro_price = (bid * ask_vol + ask * bid_vol) / (ask_vol + bid_vol)
    else:
        micro_price = (ask + bid) / 2
        
    micro_prices.append(micro_price)

best_mse = float('inf')
best_weights = None

# Grid search weights w4, w3, w2, w1 where w4 + w3 + w2 + w1 = 1.0 (approx)
weight_pool = [
    (0.80, 0.10, 0.05, 0.05),
    (0.60, 0.20, 0.10, 0.10),
    (0.50, 0.25, 0.15, 0.10),
    (0.45, 0.25, 0.20, 0.10), # User's current
    (0.40, 0.30, 0.20, 0.10),
    (0.35, 0.25, 0.25, 0.15),
    (0.25, 0.25, 0.25, 0.25),
    (0.10, 0.20, 0.30, 0.40)  # Contrarian
]

# We want to use the previous 4 prices to predict the NEXT price.
# MSE = Mean Squared Error

for w in weight_pool:
    w4, w3, w2, w1 = w
    total_squared_error = 0
    valid_predictions = 0
    
    for i in range(4, len(micro_prices) - 1):
        p1 = micro_prices[i-4]
        p2 = micro_prices[i-3]
        p3 = micro_prices[i-2]
        p4 = micro_prices[i-1]
        
        predicted_fv = (w4 * p4) + (w3 * p3) + (w2 * p2) + (w1 * p1)
        
        actual_price = micro_prices[i] # The price at T
        
        error = (predicted_fv - actual_price) ** 2
        total_squared_error += error
        valid_predictions += 1
        
    mse = total_squared_error / valid_predictions
    print(f"Weights {w} -> Prediction Error (MSE): {mse:.4f}")
    
    if mse < best_mse:
        best_mse = mse
        best_weights = w

print("\n--- WINNING FORECAST WEIGHTS ---")
print(f"Optimal AR Weights (p4, p3, p2, p1): {best_weights}")
print(f"Lowest Prediction Error (MSE): {best_mse:.4f}")
