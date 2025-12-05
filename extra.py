import yfinance as yf

ticker = "NVDA"
df = yf.download(ticker, period="5d", interval="1d", auto_adjust=False, progress=False)

print(df.head())
print("\nCOLUMNS:", df.columns)
print("\nSHAPE:", df.shape)
