"""Times the click-feature job. Usage: python bench.py <spark|pandas> <workers> <repeats> <out.jsonl> <pages.csv> label=file[*copies] ..."""
import json, sys, threading, time
import psutil
from features import CLICK_SCHEMA, pandas_click_features, spark_click_features

engine, workers, repeats, out, pages_csv, *jobs = sys.argv[1:]
workers, repeats, me = int(workers), int(repeats), psutil.Process()
peak = 0

try: open("/proc/self/oom_score_adj", "w").write("1000")      # if memory runs out, stop THIS process, not the notebook
except OSError: pass

def memory_mb():                                     # this process + its children (Spark's Java process)
    total = 0
    for p in [me, *me.children(recursive=True)]:
        try: total += p.memory_info().rss
        except psutil.Error: pass
    return total / 1e6

def watch():
    global peak
    while True:
        peak = max(peak, memory_mb()); time.sleep(0.1)
threading.Thread(target=watch, daemon=True).start()

if engine == "spark":
    from functools import reduce
    from pyspark.sql import SparkSession, functions as F
    spark = (SparkSession.builder.master(f"local[{workers}]").appName(f"bench-{workers}-workers")
             .config("spark.driver.memory", "4g").config("spark.sql.shuffle.partitions", "8")
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    pages = spark.read.csv(pages_csv, header=True, inferSchema=True)
    def job(path, copies):
        one = spark.read.csv(path, header=True, schema=CLICK_SCHEMA)
        parts = [one.withColumn("id_student", F.col("id_student") + F.lit(k * 10_000_000)) for k in range(copies)]
        return spark_click_features(reduce(lambda a, b: a.unionAll(b), parts), pages).toPandas()
else:
    import pandas as pd
    pages = pd.read_csv(pages_csv)
    def job(path, copies):
        parts = []
        for k in range(copies):
            p = pd.read_csv(path); p["id_student"] += k * 10_000_000; parts.append(p)
        return pandas_click_features(pd.concat(parts) if copies > 1 else parts[0], pages)

first = jobs[0].split("=")[1].split("*")[0]
job(first, 1)                                        # warm-up run, not timed (Java is slow the first time)
for j in jobs:
    label, rest = j.split("="); path, _, copies = rest.partition("*"); copies = int(copies or 1)
    for r in range(repeats):
        peak = 0; t0 = time.time(); res = job(path, copies); sec = time.time() - t0
        rec = {"engine": engine, "workers": workers, "data": label, "run": r + 1, "seconds": round(sec, 2), "peak_memory_mb": round(peak),
               "students_out": len(res), "clicks_total": int(res.clicks.sum()), "active_days_total": int(res.active_days.sum())}
        with open(out, "a") as f: f.write(json.dumps(rec) + "\n")
        print(rec, flush=True)
