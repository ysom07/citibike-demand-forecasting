import sys
import duckdb

glob = sys.argv[1]
con = duckdb.connect()
con.execute(f"""
CREATE VIEW trips AS
SELECT * FROM read_csv('{glob}', header=true, union_by_name=true,
    types={{'start_station_id':'VARCHAR','end_station_id':'VARCHAR'}})
""")

def show(title, sql):
    print(f"\n== {title}")
    print(con.execute(sql).fetchdf().to_string(index=False))

show("rows / time range / nulls", """
SELECT count(*) AS rows,
       min(started_at) AS first_start, max(started_at) AS last_start,
       sum((start_station_id IS NULL)::int) AS null_start_station,
       sum((end_station_id IS NULL)::int) AS null_end_station,
       sum((ended_at < started_at)::int) AS negative_duration,
       count(DISTINCT start_station_id) AS start_stations
FROM trips""")

show("bike types", "SELECT rideable_type, count(*) n FROM trips GROUP BY 1 ORDER BY 2 DESC")

show("trips per day (first/last days)", """
SELECT CAST(started_at AS DATE) d, count(*) n FROM trips GROUP BY 1 ORDER BY 1""")

# Density: station x hour grid over the month
show("station demand concentration", """
WITH s AS (SELECT start_station_id sid, count(*) n FROM trips
           WHERE start_station_id IS NOT NULL GROUP BY 1)
SELECT count(*) stations,
       sum((n >= 500)::int) AS stations_ge_500_trips,
       sum((n >= 1000)::int) AS stations_ge_1000_trips,
       round(median(n)) AS median_trips,
       max(n) AS max_trips FROM s""")

show("hourly density for stations with >=500 trips", """
WITH s AS (SELECT start_station_id sid FROM trips
           WHERE start_station_id IS NOT NULL
           GROUP BY 1 HAVING count(*) >= 500),
h AS (SELECT start_station_id sid, date_trunc('hour', started_at) hr, count(*) n
      FROM trips WHERE start_station_id IN (SELECT sid FROM s) GROUP BY 1,2),
tot AS (SELECT (SELECT count(*) FROM s) * (28*24) AS cells)
SELECT (SELECT cells FROM tot) AS possible_station_hours,
       count(*) AS nonzero_station_hours,
       round(100.0*count(*)/(SELECT cells FROM tot),1) AS pct_nonzero,
       round(avg(n),2) AS mean_trips_when_nonzero FROM h""")

show("top 10 stations", """
SELECT start_station_name, count(*) n FROM trips
WHERE start_station_name IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 10""")
