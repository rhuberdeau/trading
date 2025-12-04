import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from math import sqrt
from tqdm import tqdm
import os
from pathlib import Path

# ---------------------------
# Utilities / Indicators
# ---------------------------
def atr(df, window=20):
    high = df['High']
    low = df['Low']
    close = df['Close']
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(window=window).mean()

def compute_indicators(df, atr_window=20, ma_short=50, ma_long=200):
    df = df.copy()
    df['ATR'] = atr(df, window=atr_window)
    df['MA_short'] = df['Close'].rolling(ma_short).mean()
    df['MA_long'] = df['Close'].rolling(ma_long).mean()
    return df

# ---------------------------
# Breakout detection
# ---------------------------
def detect_turtle_breakout(df,
                           n_short=20,
                           n_long=55,
                           k_atr=1.0,
                           require_trend=True,
                           lookback_days=7):
    """
    Returns dict with breakout info if a qualifying breakout was detected in the
    last `lookback_days` of data; otherwise returns None.

    - n_short, n_long: breakout windows
    - k_atr: ATR buffer added to breakout
    - require_trend: require MA_short > MA_long or price > MA_long
    """
    df = df.copy()
    # Save the index as Date column before resetting
    df['Date'] = df.index
    df = df.reset_index(drop=True)  # reset to integer index, Date column already saved

    # compute highest/lowest excluding current bar (shift(1))
    df['Highest_20'] = df['High'].rolling(n_short).max().shift(1)
    df['Highest_55'] = df['High'].rolling(n_long).max().shift(1)
    df['Lowest_20']  = df['Low'].rolling(n_short).min().shift(1)
    df['Lowest_55']  = df['Low'].rolling(n_long).min().shift(1)

    # thresholds
    df['Long_th_20'] = df['Highest_20'] + k_atr * df['ATR']
    df['Long_th_55'] = df['Highest_55'] + k_atr * df['ATR']

    # identify breakouts in last lookback_days (by row count approximate)
    recent = df.tail(lookback_days)

    # check for breakout events (close > threshold)
    for idx, row in recent.iterrows():
        # ensure enough indicator data
        if pd.isna(row['ATR']) or pd.isna(row['Highest_20']):
            continue

        # Short breakout (20)
        if row['Close'] > row['Long_th_20']:
            # trend filter
            trend_ok = True
            if require_trend:
                # either price > MA_long or MA_short > MA_long
                trend_ok = (row['Close'] > row['MA_long']) or (row['MA_short'] > row['MA_long'])
            if trend_ok:
                return {
                    'breakout_type': '20',
                    'breakout_level': row['Highest_20'],
                    'breakout_date': row['Date'],
                    'price_on_breakout': row['Close'],
                    'current_price': df['Close'].iloc[-1],
                    'row': row
                }

        # Long breakout (55)
        if not pd.isna(row['Highest_55']) and row['Close'] > row['Long_th_55']:
            trend_ok = True
            if require_trend:
                trend_ok = (row['Close'] > row['MA_long']) or (row['MA_short'] > row['MA_long'])
            if trend_ok:
                return {
                    'breakout_type': '55',
                    'breakout_level': row['Highest_55'],
                    'breakout_date': row['Date'],
                    'price_on_breakout': row['Close'],
                    'current_price': df['Close'].iloc[-1],
                    'row': row
                }
    return None

# ---------------------------
# Option chain helpers
# ---------------------------
def days_to_expiration(expiration_date):
    today = datetime.utcnow().date()
    if isinstance(expiration_date, str):
        exp = datetime.strptime(expiration_date, "%Y-%m-%d").date()
    elif isinstance(expiration_date, datetime):
        exp = expiration_date.date()
    else:
        exp = expiration_date
    return (exp - today).days

def mid_price(row):
    bid = row.get('bid', np.nan)
    ask = row.get('ask', np.nan)
    last = row.get('lastPrice', np.nan)
    if pd.notna(bid) and pd.notna(ask) and (bid > 0 or ask > 0):
        return (bid + ask) / 2.0
    if pd.notna(last) and last > 0:
        return last
    # fallback to mark or implied estimates
    return np.nan

# ---------------------------
# CSP candidate extraction
# ---------------------------
def find_csp_candidates(ticker_symbol,
                        breakout_info,
                        yf_ticker,
                        dte_min=7,
                        dte_max=45,
                        strike_distance_pct=0.03,
                        max_candidates_per_exp=3,
                        min_premium=0.25):
    """
    For a ticker that had a breakout, examine option expirations and return
    candidate cash-secured put (CSP) strikes near the breakout/current price.

    - strike_distance_pct: how far OTM compared to price (e.g., 0.03 => within 3%)
    """
    results = []
    current_price = breakout_info['current_price']
    breakout_level = breakout_info['breakout_level']

    # fetch expirations
    try:
        expirations = yf_ticker.options  # list of expiry strings like '2025-12-19'
    except Exception as e:
        print(f"Could not fetch options for {ticker_symbol}: {e}")
        return results

    for exp in expirations:
        try:
            dte = days_to_expiration(exp)
        except Exception:
            continue
        if dte < dte_min or dte > dte_max:
            continue

        # get option chain for this expiration
        try:
            oc = yf_ticker.option_chain(exp)
            puts = oc.puts.copy()
            if puts.empty:
                continue
        except Exception as e:
            # sometimes option_chain fails; skip
            continue

        # compute mid premium and filter put strikes <= current_price (cash-secured)
        puts['mid'] = puts.apply(mid_price, axis=1)
        # remove unreasonable rows
        puts = puts[puts['strike'] > 0].dropna(subset=['mid'])

        # filter strikes near breakout level or near-the-money based on strike_distance_pct
        lower_bound = current_price * (1 - strike_distance_pct)
        upper_bound = current_price  # prefer strikes <= current price for selling cash-secured puts
        # Also allow strikes near breakout_level +/- small buffer
        breakout_lower = breakout_level * (1 - strike_distance_pct)
        breakout_upper = breakout_level * (1 + strike_distance_pct)

        # candidate mask: strike within either area
        mask = ((puts['strike'] >= lower_bound) & (puts['strike'] <= upper_bound)) | \
               ((puts['strike'] >= breakout_lower) & (puts['strike'] <= breakout_upper))

        candidates = puts[mask].copy()
        if candidates.empty:
            # fallback: take closest few ITM/OTM puts to current_price
            candidates = puts.iloc[(puts['strike'] - current_price).abs().argsort()[:max_candidates_per_exp]]

        # limit to top by mid premium (or by liquidity later)
        candidates = candidates.sort_values('mid', ascending=False).head(max_candidates_per_exp)

        for _, p in candidates.iterrows():
            strike = float(p['strike'])
            mid = float(p['mid'])
            implied_vol = float(p.get('impliedVol', np.nan)) if 'impliedVol' in p else np.nan
            oi = int(p.get('openInterest', 0)) if 'openInterest' in p else 0
            bid = float(p.get('bid', np.nan))
            ask = float(p.get('ask', np.nan))
            dte_days = dte
            if mid < min_premium:
                continue

            # cash locked per contract = strike * 100
            premium = mid * 100  # $ received per contract
            cash_locked = strike * 100
            # simple yield for DTE
            yield_pct = premium / cash_locked
            annualized_yield = yield_pct * (365 / max(1, dte_days))

            # distance to breakout and to price
            dist_to_price_pct = (current_price - strike) / current_price
            dist_to_breakout_pct = (current_price - breakout_level) / breakout_level

            results.append({
                'ticker': ticker_symbol,
                'expiration': exp,
                'dte': dte_days,
                'strike': strike,
                'mid_premium': mid,
                'bid': bid,
                'ask': ask,
                'implied_vol': implied_vol,
                'open_interest': oi,
                'premium$_per_contract': premium,
                'cash_locked_per_contract': cash_locked,
                'yield_pct': yield_pct,
                'annualized_yield_pct': annualized_yield,
                'current_price': current_price,
                'breakout_level': breakout_level,
                'dist_to_price_pct': dist_to_price_pct,
                'dist_to_breakout_pct': dist_to_breakout_pct
            })

    # return sorted by annualized yield (desc) and reasonable liquidity
    if results:
        df = pd.DataFrame(results)
        df = df.sort_values(['annualized_yield_pct', 'open_interest'], ascending=[False, False])
        return df
    return []

# ---------------------------
# Data persistence helpers
# ---------------------------
def get_data_dir():
    """Returns the data directory path, creates it if it doesn't exist."""
    data_dir = Path("D:/projects/trading/data")
    data_dir.mkdir(exist_ok=True)
    return data_dir

def load_historical_data(ticker, data_dir=None):
    """Load stored historical data for a ticker. Returns None if not found."""
    if data_dir is None:
        data_dir = get_data_dir()
    file_path = data_dir / f"{ticker}_history.csv"
    if file_path.exists():
        try:
            df = pd.read_csv(file_path, index_col=0, parse_dates=True)
            return df
        except Exception as e:
            print(f"Error loading {ticker} data: {e}")
            return None
    return None

def save_historical_data(ticker, df, data_dir=None):
    """Save historical data for a ticker to CSV."""
    if data_dir is None:
        data_dir = get_data_dir()
    file_path = data_dir / f"{ticker}_history.csv"
    try:
        df.to_csv(file_path)
    except Exception as e:
        print(f"Error saving {ticker} data: {e}")

def fetch_and_update_historical_data(ticker, start_date, yf_ticker=None):
    """
    Fetches historical data, merging with stored data if available.
    Only fetches new days since the last stored date.
    Returns the complete DataFrame.
    """
    if yf_ticker is None:
        yf_ticker = yf.Ticker(ticker)
    
    # Try to load existing data
    stored_data = load_historical_data(ticker)
    
    if stored_data is not None and not stored_data.empty:
        # Get the last date we have
        last_date = stored_data.index.max()
        # Fetch only new data since last date (add 1 day to avoid overlap)
        fetch_start = (last_date + timedelta(days=1)).strftime("%Y-%m-%d")
        # Fetch new data
        new_data = yf_ticker.history(start=fetch_start, interval='1d', actions=False)
        
        if new_data is not None and not new_data.empty:
            # Combine old and new data
            combined = pd.concat([stored_data, new_data])
            # Remove duplicates (in case of overlap) and sort
            combined = combined[~combined.index.duplicated(keep='last')].sort_index()
            # Save updated data
            save_historical_data(ticker, combined)
            return combined
        else:
            # No new data, return stored data
            return stored_data
    else:
        # No stored data, fetch everything
        hist = yf_ticker.history(start=start_date, interval='1d', actions=False)
        if hist is not None and not hist.empty:
            save_historical_data(ticker, hist)
        return hist

# ---------------------------
# Scanner that ties everything together
# ---------------------------
def turtle_csp_scanner(tickers,
                       start_date="2005-01-01",
                       lookback_days_price=400,
                       atr_window=20,
                       n_short=20,
                       n_long=55,
                       k_atr=1.0,
                       ma_short=50,
                       ma_long=200,
                       lookback_for_breakout=7,
                       require_trend=True,
                       dte_min=7,
                       dte_max=45,
                       strike_dist_pct=0.03,
                       min_premium=0.25):
    """
    Scans a list of tickers; returns two DataFrames:
      - breakouts_df: list of tickers that had a recent qualifying breakout and metadata
      - csp_recs_df: recommended CSP candidates (strikes) with yields
    """
    breakout_rows = []
    all_csp_candidates = []

    for ticker in tqdm(tickers, desc="Scanning tickers"):
        try:
            yf_ticker = yf.Ticker(ticker)
            # fetch history (using persisted data, only downloading new days)
            hist = fetch_and_update_historical_data(ticker, start_date, yf_ticker)
            if hist is None or hist.empty or len(hist) < ma_long + 10:
                continue

            hist = hist[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
            hist = compute_indicators(hist, atr_window=atr_window, ma_short=ma_short, ma_long=ma_long)

            breakout_info = detect_turtle_breakout(hist,
                                                   n_short=n_short,
                                                   n_long=n_long,
                                                   k_atr=k_atr,
                                                   require_trend=require_trend,
                                                   lookback_days=lookback_for_breakout)
            if breakout_info is None:
                continue

            # how close is current price to breakout level?
            current_price = breakout_info['current_price']
            breakout_level = breakout_info['breakout_level']
            pct_from_breakout = (current_price - breakout_level) / breakout_level

            breakout_rows.append({
                'ticker': ticker,
                'breakout_type': breakout_info['breakout_type'],
                'breakout_level': breakout_level,
                'breakout_date': breakout_info['breakout_date'],
                'current_price': current_price,
                'pct_from_breakout': pct_from_breakout
            })

            # find CSP candidates for this ticker
            candidates = find_csp_candidates(ticker,
                                             breakout_info,
                                             yf_ticker,
                                             dte_min=dte_min,
                                             dte_max=dte_max,
                                             strike_distance_pct=strike_dist_pct,
                                             min_premium=min_premium)
            if isinstance(candidates, pd.DataFrame) and not candidates.empty:
                # attach ticker-level metadata
                candidates['breakout_type'] = breakout_info['breakout_type']
                candidates['breakout_level'] = breakout_info['breakout_level']
                candidates['breakout_date'] = breakout_info['breakout_date']
                all_csp_candidates.append(candidates)

        except Exception as e:
            # skip tickers with issues but continue
            print(f"Error scanning {ticker}: {e}")
            continue

    breakouts_df = pd.DataFrame(breakout_rows)
    if len(all_csp_candidates) > 0:
        csp_recs_df = pd.concat(all_csp_candidates, ignore_index=True)
        # sort by annualized_yield_pct desc
        csp_recs_df = csp_recs_df.sort_values('annualized_yield_pct', ascending=False)
    else:
        csp_recs_df = pd.DataFrame()

    return breakouts_df, csp_recs_df

# ---------------------------
# Example usage
# ---------------------------
if __name__ == "__main__":
    # Example watchlist — replace with your watchlist or a screener result
    watchlist = ["AAPL", "MSFT", "AMZN", "NVDA", "TSLA", "JPM", "SPY", "QQQ", "META", "GOOG"]

    breakouts, csp_recs = turtle_csp_scanner(
        tickers=watchlist,
        start_date="2024-01-01",
        lookback_days_price=400,
        atr_window=20,
        n_short=20,
        n_long=50,
        k_atr=1.0,
        ma_short=50,
        ma_long=200,
        lookback_for_breakout=7,
        require_trend=True,
        dte_min=7,
        dte_max=45,
        strike_dist_pct=0.03,
        min_premium=0.25
    )

    print("=== Breakouts found ===")
    if not breakouts.empty and 'pct_from_breakout' in breakouts.columns:
        print(breakouts.sort_values('pct_from_breakout').to_string(index=False))
    else:
        print("No breakouts found with the current parameters.")

    print("\n=== CSP Recommendations (top 50) ===")
    if not csp_recs.empty:
        display_cols = ['ticker', 'expiration', 'dte', 'strike', 'mid_premium', 'annualized_yield_pct',
                        'open_interest', 'current_price', 'breakout_level', 'dist_to_price_pct']
        print(csp_recs[display_cols].head(50).to_string(index=False))
    else:
        print("No CSP candidates found with the current parameters.")
