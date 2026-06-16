# ---------------------------------------------------------------------------
# Spark Structured Streaming image for Kubernetes (spark-operator).
#
# Build:
#   docker build -t <registry>/voffice-rag-streaming:1.0.0 .
#   docker push    <registry>/voffice-rag-streaming:1.0.0
#
# The SAME image is used for the driver and the executors. Reference it from
# the SparkApplication spec as:
#   image: <registry>/voffice-rag-streaming:1.0.0
#   mainApplicationFile: local:///opt/spark/work-dir/streaming_app.py
# ---------------------------------------------------------------------------
FROM apache/spark:3.5.3-scala2.12-java17-python3-ubuntu

# Base image runs as user 185 (spark); switch to root to install deps + jars.
USER root

ARG SPARK_VERSION=3.5.3
ARG SCALA_VERSION=2.12
ARG KAFKA_CLIENTS_VERSION=3.4.1
ARG COMMONS_POOL2_VERSION=2.11.1
ARG MAVEN=https://repo1.maven.org/maven2

# --- Kafka structured-streaming connector jars (baked in, no runtime download) ---
# Versions are the exact transitive deps of spark-sql-kafka-0-10 for Spark 3.5.3.
RUN set -eux; \
    curl -fSL -o /opt/spark/jars/spark-sql-kafka-0-10_${SCALA_VERSION}-${SPARK_VERSION}.jar \
        ${MAVEN}/org/apache/spark/spark-sql-kafka-0-10_${SCALA_VERSION}/${SPARK_VERSION}/spark-sql-kafka-0-10_${SCALA_VERSION}-${SPARK_VERSION}.jar; \
    curl -fSL -o /opt/spark/jars/spark-token-provider-kafka-0-10_${SCALA_VERSION}-${SPARK_VERSION}.jar \
        ${MAVEN}/org/apache/spark/spark-token-provider-kafka-0-10_${SCALA_VERSION}/${SPARK_VERSION}/spark-token-provider-kafka-0-10_${SCALA_VERSION}-${SPARK_VERSION}.jar; \
    curl -fSL -o /opt/spark/jars/kafka-clients-${KAFKA_CLIENTS_VERSION}.jar \
        ${MAVEN}/org/apache/kafka/kafka-clients/${KAFKA_CLIENTS_VERSION}/kafka-clients-${KAFKA_CLIENTS_VERSION}.jar; \
    curl -fSL -o /opt/spark/jars/commons-pool2-${COMMONS_POOL2_VERSION}.jar \
        ${MAVEN}/org/apache/commons/commons-pool2/${COMMONS_POOL2_VERSION}/commons-pool2-${COMMONS_POOL2_VERSION}.jar

# --- Python dependencies (requests, urllib3) on driver + executors ---
COPY requirements.txt /opt/spark/work-dir/requirements.txt
RUN pip install --no-cache-dir -r /opt/spark/work-dir/requirements.txt

# --- Application code ---
COPY ai_tool.py /opt/spark/work-dir/ai_tool.py
COPY streaming_app.py /opt/spark/work-dir/streaming_app.py

# Make ai_tool importable from driver + executor worker threads (`import ai_tool`).
# Spark's entrypoint prepends the pyspark/py4j libs to PYTHONPATH at launch time,
# so we only need to add the app directory here.
ENV PYTHONPATH=/opt/spark/work-dir

# Drop back to the non-root spark user expected by the base image.
USER 185
WORKDIR /opt/spark/work-dir
