"""Single source of truth for the data window and the time-based split.

Defaults reproduce the reported results (Mar 2023 - Feb 2025, 24 months; test = last 59 days, validation = the 46 days before).

Override with environment variables:
  CITIBIKE_START / CITIBIKE_END   e.g. 2024-04-01 / 2025-03-31
  CITIBIKE_ROLLING=1              use the last 24 months that Citi Bike has published
                                  (ends at the last day of the month two months ago, to be safe)
  CITIBIKE_TEST_START / CITIBIKE_VAL_START   explicit split dates

CLI (used by the Makefile and CI):  python src/pipeline_config.py start_month|end_month|start_date|end_date
"""
import os
import sys

import pandas as pd


def _rolling():
    first_of_this_month = pd.Timestamp.today().normalize().replace(day=1)
    end = (first_of_this_month - pd.DateOffset(months=2)) + pd.offsets.MonthEnd(0)
    start = end.replace(day=1) - pd.DateOffset(months=23)
    return start, end


if os.environ.get("CITIBIKE_ROLLING") == "1":
    START, END = _rolling()
else:
    START = pd.Timestamp(os.environ.get("CITIBIKE_START", "2023-03-01"))
    END = pd.Timestamp(os.environ.get("CITIBIKE_END", "2025-02-28"))

T0 = f"{START:%Y-%m-%d} 00:00"
T1 = f"{END:%Y-%m-%d} 23:00"
TEST_START = pd.Timestamp(os.environ.get("CITIBIKE_TEST_START", END - pd.Timedelta(days=58)))
VAL_START = pd.Timestamp(os.environ.get("CITIBIKE_VAL_START", END - pd.Timedelta(days=104)))
START_MONTH, END_MONTH = f"{START:%Y%m}", f"{END:%Y%m}"

if __name__ == "__main__":
    print({"start_month": START_MONTH, "end_month": END_MONTH, "start_date": f"{START:%Y-%m-%d}",
           "end_date": f"{END:%Y-%m-%d}"}[sys.argv[1]])
