from pyspark.sql import functions as F
from pyspark.sql.window import Window

df_comments = spark.table("css.silver.comments_enriched")

base = (
    df_comments
    .select(
        "comment_id",
        "subreddit",
        "post_title",
        "comment_text",
        "created_timestamp"
    )
    .filter(F.col("comment_text").isNotNull())
    .withColumn("year", F.year("created_timestamp"))
)

w = (
    Window
    .partitionBy("subreddit", "year")
    .orderBy(F.rand(42))
)

general_sample = (
    base
    .withColumn("rn", F.row_number().over(w))
    .filter(F.col("rn") <= 250)
    .drop("rn")
)

war_regex = (
    r"(?i)"
    r"ukraine|ukrainian|russia|russian|putin|zelensky|kyiv|kiev|weapons|"
    r"nato|crimea|donbas|invasion|war|sanctions|missile|drone|escalation|"
    r"frontline|ceasefire|weapons|military aid|occupation|refugee"
)

war_candidates = (
    base
    .filter(
        F.lower(
            F.concat_ws(
                " | ",
                F.coalesce(F.col("post_title"), F.lit("")),
                F.coalesce(F.col("comment_text"), F.lit(""))
            )
        ).rlike(war_regex)
    )
)

w_war = (
    Window
    .partitionBy("subreddit", "year")
    .orderBy(F.rand(43))
)

war_sample = (
    war_candidates
    .withColumn("rn", F.row_number().over(w_war))
    .filter(F.col("rn") <= 400)
    .drop("rn")
)

label_sample = (
    general_sample
    .unionByName(war_sample)
    .dropDuplicates(["comment_id"])
    .limit(5000)
)

(
    label_sample.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable("css.gold.llm_label_sample_full")
)

(
    label_sample
    .select("comment_id", "post_title", "comment_text")
    .limit(5000)
    .coalesce(1)
    .write
    .mode("overwrite")
    .option("header", "true")
    .option("quote", '"')
    .option("escape", '"')
    .csv("/Volumes/css/silver/export/llm_reddit_sample")
)
