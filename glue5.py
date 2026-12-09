import sys
import logging
from datetime import datetime
from pyspark.context import SparkContext
from pyspark.sql.functions import col, lit, when, max as spark_max, coalesce
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, TimestampType
from awsglue.context import GlueContext
from awsglue.job import Job
from awsglue.utils import getResolvedOptions

# Setup logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("glue_scd2_pipeline")

args = getResolvedOptions(sys.argv, ['JOB_NAME'])
sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
job = Job(glueContext)
job.init(args['JOB_NAME'], args)

logger.info("Initializing Dimension tables for SCD-2 processing...")

historical_schema = StructType([
    StructField("emp_id", IntegerType(), False),
    StructField("emp_name", StringType(), True),
    StructField("department", StringType(), True),
    StructField("salary", IntegerType(), True),
    StructField("start_date", StringType(), True),
    StructField("end_date", StringType(), True),
    StructField("is_current", StringType(), True)
])

history_data = [
    (101, "Alice Smith", "Engineering", 95000, "2024-01-01", "2024-12-31", "N"),
    (101, "Alice Smith", "Platform Eng", 105000, "2025-01-01", None, "Y"),
    (102, "Bob Jones", "Sales", 60000, "2024-06-01", None, "Y"),
    (103, "Charlie Brown", "Marketing", 70000, "2024-03-15", None, "Y")
]
dim_employee_df = spark.createDataFrame(history_data, schema=historical_schema)

incoming_schema = StructType([
    StructField("emp_id", IntegerType(), False),
    StructField("emp_name", StringType(), True),
    StructField("department", StringType(), True),
    StructField("salary", IntegerType(), True),
    StructField("effective_date", StringType(), True)
])

incoming_data = [
    (101, "Alice Smith", "Principal Eng", 120000, "2026-02-01"),
    (102, "Bob Jones", "Sales Lead", 75000, "2026-02-01"),
    (104, "David Miller", "Finance", 80000, "2026-02-01")
]
updates_df = spark.createDataFrame(incoming_data, schema=incoming_schema)

logger.info("Performing reconciliation join between target dimension and source batch...")

# Outer join to capture updates and new inserts
current_dim = dim_employee_df.filter(col("is_current") == "Y")
merged_stage = current_dim.join(
    updates_df,
    current_dim.emp_id == updates_df.emp_id,
    "full_outer"
)

# Defensive check: because the join condition uses DataFrame-qualified
# references (current_dim.emp_id == updates_df.emp_id) instead of a string
# column name, Spark does NOT deduplicate the join key column. Both
# current_dim.emp_id and updates_df.emp_id are carried forward into
# merged_stage under the identical unqualified name 'emp_id'. Log this so
# future join changes that reintroduce duplicate columns are caught early
# in CloudWatch logs rather than surfacing only as a delayed
# AnalysisException during .select().
logger.info("merged_stage columns: %s", merged_stage.columns)
duplicate_columns = [c for c in set(merged_stage.columns) if merged_stage.columns.count(c) > 1]
if duplicate_columns:
    logger.warning("Duplicate columns detected after join: %s", duplicate_columns)

logger.info("Transforming SCD type 2 records and projecting schema...")

try:
    # FIXED: emp_id is present in both current_dim and updates_df after the
    # full outer join, and Spark cannot determine which table's emp_id to
    # select without disambiguation (AMBIGUOUS_REFERENCE). Use coalesce
    # across both qualified column references so that for new inserts
    # (no current_dim row) the updates_df.emp_id value is used, and for
    # unchanged/removed records (no updates_df row) the current_dim.emp_id
    # value is used.
    final_audit = merged_stage.select(
        coalesce(current_dim['emp_id'], updates_df['emp_id']).alias("emp_id"),
        coalesce(updates_df.emp_name, current_dim.emp_name).alias("resolved_name"),
        when(updates_df.department != current_dim.department, lit("DEPT_CHANGE"))
        .otherwise(lit("NO_CHANGE")).alias("change_type"),
        coalesce(updates_df.effective_date, current_dim.start_date).alias("record_timestamp")
    )

    final_audit.show(10, truncate=False)
    job.commit()
except Exception as e:
    logger.error("Glue job failed before commit: %s", str(e), exc_info=True)
    raise
