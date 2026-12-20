"""Read raw Bloomberg exports and standardize names, dates and units.

Finds columns by ticker, turns Bloomberg error strings into missing values and
converts rates from whole numbers to decimals. Applies no publication lags: that
is the job of ``pit``.
"""
