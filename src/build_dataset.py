"""Citi Bike pipeline: monthly zip -> station x hour parquet -> weather join.

Usage:
  python build_dataset.py month 202502            # process one month (uses local zip if present)
  python build_dataset.py months 202403 202502    # inclusive range; downloads zips, deletes after
  python build_dataset.py combine                 # merge monthly parquets + weather -> panel
"""
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
TMP = ROOT / "data" / "tmp_extract"
PROC = ROOT / "data" / "processed"
URL = "https://s3.amazonaws.com/tripdata/{m}-citibike-tripdata.zip"
ANNUAL_URL = "https://s3.amazonaws.com/tripdata/{y}-citibike-tripdata.zip"  # 2023 and earlier

AGG_SQL = """
COPY (
  WITH trips AS (
    SELECT * FROM read_csv('{glob}', header=true, union_by_name=true,
      types={{'start_station_id':'VARCHAR','end_station_id':'VARCHAR'}})
  ),
  dep AS (
    SELECT start_station_id AS station_id, date_trunc('hour', started_at) AS hour,
           count(*) AS departures,
           sum((rideable_type = 'electric_bike')::int) AS dep_ebike,
           sum((member_casual = 'member')::int) AS dep_member
    FROM trips WHERE start_station_id IS NOT NULL GROUP BY 1, 2
  ),
  arr AS (
    SELECT end_station_id AS station_id, date_trunc('hour', ended_at) AS hour,
           count(*) AS arrivals
    FROM trips WHERE end_station_id IS NOT NULL GROUP BY 1, 2
  )
  SELECT coalesce(d.station_id, a.station_id) AS station_id,
         coalesce(d.hour, a.hour) AS hour,
         coalesce(d.departures, 0) AS departures,
         coalesce(a.arrivals, 0) AS arrivals,
         coalesce(d.dep_ebike, 0) AS dep_ebike,
         coalesce(d.dep_member, 0) AS dep_member
  FROM dep d FULL OUTER JOIN arr a USING (station_id, hour)
) TO '{out}' (FORMAT parquet);
"""

STATIONS_SQL = """
COPY (
  SELECT start_station_id AS station_id,
         any_value(start_station_name) AS "name",
         median(start_lat) AS lat, median(start_lng) AS lng
  FROM read_csv('{glob}', header=true, union_by_name=true,
    types={{'start_station_id':'VARCHAR','end_station_id':'VARCHAR'}})
  WHERE start_station_id IS NOT NULL AND start_lat IS NOT NULL
  GROUP BY 1
) TO '{out}' (FORMAT parquet);
"""


def process_month(m: str, keep_zip: bool = False) -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    out = PROC / f"hourly_{m}.parquet"
    if out.exists():
        print(f"{m}: already processed, skipping")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    nested = None
    if int(m[:4]) <= 2023:
        # Citi Bike ships 2023 and earlier as one annual zip that contains one zip per month
        year = m[:4]
        annual = RAW / f"{year}-citibike-tripdata.zip"
        if not annual.exists():
            print(f"{m}: downloading annual file {ANNUAL_URL.format(y=year)}")
            urllib.request.urlretrieve(ANNUAL_URL.format(y=year), annual)
        inner = f"{year}-citibike-tripdata/{m}-citibike-tripdata.zip"
        nested = TMP / f"nested_{m}"
        shutil.rmtree(nested, ignore_errors=True)
        nested.mkdir(parents=True)
        with zipfile.ZipFile(annual) as za:
            za.extract(inner, nested)
        zpath = nested / inner
        keep_zip = True  # the annual file is kept until the whole range is done
    else:
        zpath = RAW / f"{m}-citibike-tripdata.zip"
        if not zpath.exists():
            print(f"{m}: downloading {URL.format(m=m)}")
            urllib.request.urlretrieve(URL.format(m=m), zpath)
    ext = TMP / m
    if ext.exists():
        shutil.rmtree(ext)
    ext.mkdir(parents=True)
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            # only plain csv files, flat names (guards against odd archive paths)
            if name.endswith(".csv") and "/" not in name and not name.startswith("."):
                z.extract(name, ext)
    glob = str(ext / "*.csv")
    con = duckdb.connect()
    con.execute(AGG_SQL.format(glob=glob, out=out))
    con.execute(STATIONS_SQL.format(glob=glob, out=PROC / f"stations_{m}.parquet"))
    shutil.rmtree(ext)
    if nested is not None:
        shutil.rmtree(nested, ignore_errors=True)
    elif not keep_zip:
        zpath.unlink()
    n = duckdb.sql(f"select count(*), sum(departures) from '{out}'").fetchone()
    print(f"{m}: {n[0]:,} station-hour rows, {int(n[1]):,} departures")


def month_range(a: str, b: str):
    y, mo = int(a[:4]), int(a[4:])
    ey, em = int(b[:4]), int(b[4:])
    while (y, mo) <= (ey, em):
        yield f"{y}{mo:02d}"
        mo += 1
        if mo == 13:
            y, mo = y + 1, 1


def combine() -> None:
    con = duckdb.connect()
    con.execute(f"""
    COPY (
      SELECT station_id, hour, sum(departures) departures, sum(arrivals) arrivals,
             sum(dep_ebike) dep_ebike, sum(dep_member) dep_member
      FROM read_parquet('{PROC}/hourly_*.parquet') GROUP BY 1, 2
    ) TO '{PROC}/panel_hourly.parquet' (FORMAT parquet);
    COPY (
      SELECT station_id, any_value("name") AS station_name, median(lat) lat, median(lng) lng
      FROM read_parquet('{PROC}/stations_*.parquet') GROUP BY 1
    ) TO '{PROC}/stations.parquet' (FORMAT parquet);
    """)
    print(duckdb.sql(f"select count(*) AS n_rows, min(hour), max(hour), count(distinct station_id) stations from '{PROC}/panel_hourly.parquet'").fetchdf())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "month":
        process_month(sys.argv[2], keep_zip="--keep" in sys.argv)
    elif cmd == "months":
        for m in month_range(sys.argv[2], sys.argv[3]):
            process_month(m)
        for annual in RAW.glob("20??-citibike-tripdata.zip"):  # annual files are only needed during the run
            annual.unlink()
    elif cmd == "combine":
        combine()
