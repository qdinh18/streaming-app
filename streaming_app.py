"""
streaming_app.py
----------------
Spark Structured Streaming app:

  Kafka topic  ->  extract document_id  ->  (per partition) ThreadPoolExecutor
                                            -> ai_tool.process_document(doc_id)

Parallelism model
-----------------
  * Spark gives you ONE task per Kafka partition (or per repartitioned slice).
    Tasks run in parallel up to the total executor cores in the cluster.
  * Inside each task we run a ThreadPoolExecutor. Because the work is network
    I/O (ES -> LLM -> RAG), threads overlap nicely (the GIL is released during
    I/O waits).
  * Effective concurrency = (parallel tasks) x THREADS_PER_PARTITION.
    Tune THREADS_PER_PARTITION to whatever the LLM endpoint can absorb.

The Kafka message value may be:
  * a raw document_id string, e.g.  "fcb81f60...e20b"
  * a JSON object, e.g.  {"document_id": "fcb81f60...e20b"}
    (keys document_id / documentId / id / doc_id are all accepted)
"""

import os
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from pyspark.sql import SparkSession

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
logger = logging.getLogger("streaming_app")

# ================= Config (from environment) =================
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "")
STARTING_OFFSETS = os.getenv("KAFKA_STARTING_OFFSETS", "latest")  # latest | earliest
CHECKPOINT_LOCATION = os.getenv("CHECKPOINT_LOCATION", "")  # MUST be durable shared storage
TRIGGER_INTERVAL = os.getenv("TRIGGER_INTERVAL", "30 seconds")
MAX_OFFSETS_PER_TRIGGER = os.getenv("MAX_OFFSETS_PER_TRIGGER", "")  # optional rate limit
BATCH_REPARTITION = os.getenv("BATCH_REPARTITION", "")  # optional: force more parallel tasks

# Optional Kafka security (SASL/SSL). Leave unset for PLAINTEXT.
KAFKA_SECURITY_PROTOCOL = os.getenv("KAFKA_SECURITY_PROTOCOL", "")  # e.g. SASL_SSL
KAFKA_SASL_MECHANISM = os.getenv("KAFKA_SASL_MECHANISM", "")        # e.g. SCRAM-SHA-512
KAFKA_SASL_JAAS_CONFIG = os.getenv("KAFKA_SASL_JAAS_CONFIG", "")    # full jaas string


def extract_document_id(raw):
    """Pull a document_id out of a Kafka value (raw string or JSON)."""
    if raw is None:
        return None
    raw = raw.strip()
    if not raw:
        return None
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
            for k in ("document_id", "documentId", "id", "doc_id"):
                v = obj.get(k)
                if v:
                    return str(v)
            return None
        except Exception:
            return raw
    return raw


def process_partition(rows):
    """
    Runs on an executor, once per partition. Fans the partition's document_ids
    out over a thread pool. Imports ai_tool here so the module loads inside the
    executor process.
    """
    import ai_tool  # noqa: E402  (executor-side import)

    doc_ids = []
    for r in rows:
        d = extract_document_id(r["raw"])
        if d:
            doc_ids.append(d)

    if not doc_ids:
        return

    # de-dup within this partition
    doc_ids = list(dict.fromkeys(doc_ids))

    max_workers = int(os.getenv("THREADS_PER_PARTITION", "20"))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(ai_tool.process_document, d): d for d in doc_ids}
        for fut in as_completed(futures):
            d = futures[fut]
            try:
                res = fut.result()
                logger.info(
                    "[%s] document_id=%s rag_doc_id=%s error=%s",
                    res.get("status"), d, res.get("rag_doc_id"), res.get("error"),
                )
            except Exception as e:  # should not happen; process_document swallows errors
                logger.error("[EXCEPTION] document_id=%s : %s", d, e)


def process_batch(batch_df, batch_id):
    """foreachBatch handler (runs on the driver). Dedups, then distributes."""
    batch_df = batch_df.dropDuplicates(["raw"])  # within-batch dedup only (no growing state)

    if BATCH_REPARTITION:
        batch_df = batch_df.repartition(int(BATCH_REPARTITION))

    logger.info("Processing micro-batch %s", batch_id)
    batch_df.foreachPartition(process_partition)


def build_reader(spark):
    reader = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe", KAFKA_TOPIC)
        .option("startingOffsets", STARTING_OFFSETS)
        .option("failOnDataLoss", "false")
    )
    if MAX_OFFSETS_PER_TRIGGER:
        reader = reader.option("maxOffsetsPerTrigger", MAX_OFFSETS_PER_TRIGGER)
    if KAFKA_SECURITY_PROTOCOL:
        reader = reader.option("kafka.security.protocol", KAFKA_SECURITY_PROTOCOL)
    if KAFKA_SASL_MECHANISM:
        reader = reader.option("kafka.sasl.mechanism", KAFKA_SASL_MECHANISM)
    if KAFKA_SASL_JAAS_CONFIG:
        reader = reader.option("kafka.sasl.jaas.config", KAFKA_SASL_JAAS_CONFIG)
    return reader.load()


def main():
    missing = [k for k, v in {
        "KAFKA_BOOTSTRAP_SERVERS": KAFKA_BOOTSTRAP,
        "KAFKA_TOPIC": KAFKA_TOPIC,
        "CHECKPOINT_LOCATION": CHECKPOINT_LOCATION,
    }.items() if not v]
    if missing:
        raise SystemExit(f"Missing required env vars: {', '.join(missing)}")

    spark = SparkSession.builder.appName("voffice-rag-streaming").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    df = build_reader(spark)
    values = df.selectExpr("CAST(value AS STRING) AS raw")

    query = (
        values.writeStream
        .foreachBatch(process_batch)
        .option("checkpointLocation", CHECKPOINT_LOCATION)
        .trigger(processingTime=TRIGGER_INTERVAL)
        .start()
    )

    logger.info(
        "Streaming started. topic=%s offsets=%s trigger=%s threads/partition=%s",
        KAFKA_TOPIC, STARTING_OFFSETS, TRIGGER_INTERVAL, os.getenv("THREADS_PER_PARTITION", "20"),
    )
    query.awaitTermination()


if __name__ == "__main__":
    main()
