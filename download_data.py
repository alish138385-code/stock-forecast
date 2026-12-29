# pip install yfinance
import yfinance as yf

tickers = ["AAPL", "NVDA", "AMZN", "INTC"]
for t in tickers:
    df = yf.download(t, start="2015-01-01", end="2026-01-01",
                     auto_adjust=True, multi_level_index=False)
    df.to_csv(f"{t}.csv")
    print(t, df.shape)