import re
from datetime import date, datetime, timedelta

MULTIPLIERS = {"BTC": 5, "ETH": 50, "SOL": 500, "XRP": 50_000}
MONTHS = "FGHJKMNQUVXZ"
OUTRIGHT = re.compile(
    rf"({'|'.join(MULTIPLIERS)})([{MONTHS}])(\d{{1,2}}|\d{{4}})"
)
EPOCH = date(1970, 1, 1)
NS = 10**9
DAY = 86_400
GAP = 30 * 60


def iso(day: int) -> str:
    return (EPOCH + timedelta(days=int(day))).isoformat()


def day_number(text: str) -> int:
    return (datetime.strptime(text, "%Y%m%d").date() - EPOCH).days


def contract_month(symbol: str, year: int) -> int:
    match = OUTRIGHT.fullmatch(symbol)
    if not match:
        raise ValueError(f"Unknown contract {symbol}")
    num = int(match[3])
    modulus = 10 ** len(match[3])
    expiry_year = year - 1 + (num - year + 1) % modulus
    return 12 * expiry_year + MONTHS.index(match[2])
