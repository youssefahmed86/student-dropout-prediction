"""The same click-feature job written twice: once for Spark and once for Pandas."""
import pandas as pd

CUTOFF = 30
KEY = ["code_module", "code_presentation", "id_student"]
TYPES = ["homepage", "oucontent", "forumng", "quiz", "resource", "subpage", "url"]     # the most used page types
WEEKS = {"clicks_week1": (0, 7), "clicks_week2": (8, 15), "clicks_week3": (16, 23), "clicks_week4": (24, 30)}
CLICK_SCHEMA = "code_module string, code_presentation string, id_student int, id_site int, date int, sum_click int"


def spark_click_features(clicks, pages):
    from pyspark.sql import functions as F
    day, n = F.col("date"), F.col("sum_click")
    return (clicks.filter(day <= CUTOFF)                                                   # narrow
        .join(F.broadcast(pages.select("id_site", "activity_type")), "id_site")            # broadcast: big table not shuffled
        .groupBy(*KEY).agg(                                                                # wide: the shuffle
            F.sum(n).alias("clicks"),
            F.countDistinct("date").alias("active_days"),
            F.countDistinct("id_site").alias("pages_visited"),
            (F.lit(CUTOFF) - F.max("date")).alias("days_since_last_click"),
            F.sum(F.when(day < 0, n).otherwise(0)).alias("clicks_before_start"),
            *[F.sum(F.when(day.between(lo, hi), n).otherwise(0)).alias(w) for w, (lo, hi) in WEEKS.items()],
            *[F.sum(F.when(F.col("activity_type") == t, n).otherwise(0)).alias("clicks_" + t) for t in TYPES]))


def pandas_click_features(clicks, pages):
    d = clicks[clicks.date <= CUTOFF].merge(pages[["id_site", "activity_type"]], on="id_site")
    d["clicks_before_start"] = d.sum_click.where(d.date < 0, 0)
    for w, (lo, hi) in WEEKS.items():
        d[w] = d.sum_click.where(d.date.between(lo, hi), 0)
    for t in TYPES:
        d["clicks_" + t] = d.sum_click.where(d.activity_type == t, 0)
    g = d.groupby(KEY)
    out = g[["clicks_before_start", *WEEKS, *["clicks_" + t for t in TYPES]]].sum()
    out["clicks"], out["active_days"], out["pages_visited"] = g.sum_click.sum(), g.date.nunique(), g.id_site.nunique()
    out["days_since_last_click"] = CUTOFF - g.date.max()
    return out.reset_index()
