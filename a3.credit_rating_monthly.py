import os
import sys
import pandas as pd
import numpy as np
from datetime import date, timedelta
from pathlib import Path

# --- Absolute Path Fix for GitHub Actions ---
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, "_src")
sys.path.insert(0, src_dir)

from financial_tools import FinancialAnalyzer, FMPClient

pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.expand_frame_repr', False)

# --- Handle Inputs: Cloud UI ---
env_tickers = os.environ.get("TARGET_TICKERS")
env_anchor_date = os.environ.get("TARGET_ANCHOR_DATE")
# used for local debug
# env_tickers = 'penn'
# env_anchor_date = '2026-10-01'
env_anchor_date2 = env_anchor_date 
env_anchor_date = (pd.to_datetime(env_anchor_date, errors="coerce") - pd.offsets.BusinessDay(1)).strftime('%Y-%m-%d')
print(f"env_anchor_date: {env_anchor_date}")

# Exit early if inputs are null, empty, or just whitespace
if not env_tickers or not env_tickers.strip():
    print("⚠️ No tickers provided in the input variables. Exiting early.")
    sys.exit(0)

print(f"☁️ Cloud mode detected. Analyzing inputs: {env_tickers}")
clean_tickers = [t.strip().upper() for t in env_tickers.split(',') if t.strip()]

if not clean_tickers:
    print("⚠️ Ticker list is empty after cleaning. Exiting early.")
    sys.exit(0)

# Simplified: Just a flat list [string, list]
ticker_list = [env_anchor_date, clean_tickers]

# --- Run the Logic ---
# Unpack the list directly instead of looping
category, tickers = ticker_list


output_dir = Path("bqr") / f"{env_anchor_date2}"
output_dir.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------
# 1. Pulling Price Data for Each Ticker
# ------------------------------------------------------------------

client1 = FMPClient()
all_tickers_price = []
for symbol in np.unique(tickers):
    print(f"\n--- Processing {symbol} ---")

    price_data = client1.get_data('historical-price-eod', symbol)
    if price_data:
        price = pd.DataFrame(price_data)
        all_tickers_price.append(price)
        
# --- Combine and Export ---
if all_tickers_price:
    price_df = pd.concat(all_tickers_price, axis=0, ignore_index=False)
    price_file = os.path.join(output_dir, "_price.xlsx")
    price_df.to_excel(price_file, index=False)
    print(f"Saved {price_file}")

    
# ------------------------------------------------------------------
# 2. Calculate Z-Scores and Decline Triggers
# ------------------------------------------------------------------
print(f"\n--- Calculating Z-scores and Decline Trigger ---")

from zscore_stats import (
    ZScoreConfig,
    calculate_all_z_statistics,
    get_decline_trigger_summary,
    get_first_decline_trigger,
    get_first_trigger,
    get_trigger_summary,
    format_z_statistics,
)

config = ZScoreConfig(
    anchor_date=env_anchor_date,
    volatility_returns=252,
    horizon=20,
    thresholds=(1.0, 1.5, 2.0, 2.5),
    decline_thresholds=(0.10, 0.15, 0.20, 0.25, 0.30),
    include_upside=True,
)

z_df, error_df = calculate_all_z_statistics(
    price_df=price_df,
    config=config,
    stop_on_error=True,
)

z_df_display = format_z_statistics(
    z_df,
    decimals=2,
)


wulf_columns = [    
    "symbol","anchor_date","anchor_close","sigma (%)",
    "date","open","high","low","close","cumulative_return_from_anchor",

    # 'decline_trigger_price_10',
    'decline_trigger_10',
    # 'decline_trigger_price_15',
    'decline_trigger_15',
    # 'decline_trigger_price_20',
    'decline_trigger_20',
    # 'decline_trigger_price_25',
    'decline_trigger_25',
    # 'decline_trigger_price_30',
    'decline_trigger_30',

    # "trigger_price_n1_0",
    'low_trigger_n1_0',
    # "trigger_price_n1_5",
    'low_trigger_n1_5',
    # "trigger_price_n2_0",
    'low_trigger_n2_0',
    # "trigger_price_n2_5",
    'low_trigger_n2_5',

    # --- Upside mirror (intraday high) ---
    # 'rally_trigger_price_10',
    'rally_trigger_10',
    # 'rally_trigger_price_15',
    'rally_trigger_15',
    # 'rally_trigger_price_20',
    'rally_trigger_20',
    # 'rally_trigger_price_25',
    'rally_trigger_25',
    # 'rally_trigger_price_30',
    'rally_trigger_30',

    # "trigger_price_p1_0",
    'high_trigger_p1_0',
    # "trigger_price_p1_5",
    'high_trigger_p1_5',
    # "trigger_price_p2_0",
    'high_trigger_p2_0',
    # "trigger_price_p2_5",
    'high_trigger_p2_5',
]

column_rename_map = {
    "anchor_date": "anchor date",
    "anchor_close": "anchor close",
    "cumulative_return_from_anchor": "ret_itd (%)",
    
    # "decline_trigger_price_10": "px dd10",
    "decline_trigger_10": "10pct_down",

    # "decline_trigger_price_15": "px dd15",
    "decline_trigger_15": "15pct_down",

    # "decline_trigger_price_20": "px dd20",
    "decline_trigger_20": "20pct_down",

    # "decline_trigger_price_25": "px dd25",
    "decline_trigger_25": "25pct_down",

    # "decline_trigger_price_30": "px dd30",
    "decline_trigger_30": "30pct_down",

    # "trigger_price_n1_0": "px z1.0",
    "low_trigger_n1_0": "z1p0_down",

    # "trigger_price_n1_5": "px z1.5",
    "low_trigger_n1_5": "z1p5_down",

    # "trigger_price_n2_0": "px z2.0",
    "low_trigger_n2_0": "z2p0_down",

    # "trigger_price_n2_5": "px z2.5",
    "low_trigger_n2_5": "z2p5_down",

    # --- Upside mirror ---
    # "rally_trigger_price_10": "px up10",
    "rally_trigger_10": "10pct_up",

    # "rally_trigger_price_15": "px up15",
    "rally_trigger_15": "15pct_up",

    # "rally_trigger_price_20": "px up20",
    "rally_trigger_20": "20pct_up",

    # "rally_trigger_price_25": "px up25",
    "rally_trigger_25": "25pct_up",

    # "rally_trigger_price_30": "px up30",
    "rally_trigger_30": "30pct_up",

    # "trigger_price_p1_0": "px z+1.0",
    "high_trigger_p1_0": "z1p0_up",

    # "trigger_price_p1_5": "px z+1.5",
    "high_trigger_p1_5": "z1p5_up",

    # "trigger_price_p2_0": "px z+2.0",
    "high_trigger_p2_0": "z2p0_up",

    # "trigger_price_p2_5": "px z+2.5",
    "high_trigger_p2_5": "z2p5_up",
}

output_df = (
    z_df_display.loc[:, wulf_columns]
    .rename(columns=column_rename_map)
    .sort_values(['symbol', 'date'])
    .reset_index(drop=True)
)

bool_cols = output_df.columns[
    output_df.dtypes.map(pd.api.types.is_bool_dtype)
]
output_df[bool_cols] = (
    output_df[bool_cols].astype(object).replace({False: ""})
)

# ------------------------------------------------------------------
# 3. Save to CSV
# ------------------------------------------------------------------
print(f"\n--- Writing to BQR folder ---")

for symbol in np.unique(tickers):
    symbol_df = output_df[output_df['symbol'] == symbol]
    if not symbol_df.empty:
        symbol_file = os.path.join(output_dir, f"{symbol}.csv")
        symbol_df.to_csv(symbol_file, index=False)
        print(f"Saved {symbol_file}")
    else:
        print(f"\n--- Fail to write {symbol} to csv---")