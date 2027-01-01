from __future__ import annotations

import argparse
import os
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse


DEFAULT_REGION = os.getenv("AWS_REGION", "ap-south-1")
DEFAULT_PROFILE = os.getenv("AWS_PROFILE", "churn360")
DEFAULT_ROLE_ARN = os.getenv("CHURN360_ROLE_ARN")
BUCKET = os.getenv("CHURN360_BUCKET", "configure-me")
DEFAULT_INPUT_URI = f"s3://{BUCKET}/sagemaker-input/"
DEFAULT_OUTPUT_URI = f"s3://{BUCKET}/sagemaker-output/"
DEFAULT_CODE_URI = f"s3://{BUCKET}/sagemaker-code/"


def validate_s3_uri(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise argparse.ArgumentTypeError("Expected an S3 URI, for example s3://bucket/prefix/.")
    return value.rstrip("/") + "/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Submit the Churn360 SageMaker training job after explicit confirmation."
    )
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--role-arn", default=DEFAULT_ROLE_ARN)
    parser.add_argument("--input-uri", type=validate_s3_uri, default=DEFAULT_INPUT_URI)
    parser.add_argument("--output-uri", type=validate_s3_uri, default=DEFAULT_OUTPUT_URI)
    parser.add_argument("--code-uri", type=validate_s3_uri, default=DEFAULT_CODE_URI)
    parser.add_argument("--confirm-submit", action="store_true")
    parser.add_argument("--no-wait", action="store_true")
    return parser.parse_args()


def print_plan(args: argparse.Namespace, job_name: str) -> None:
    print("Churn360 SageMaker training plan")
    print("=" * 40)
    print(f"Job name: {job_name}")
    print(f"Region: {args.region}")
    print(f"Profile: {args.profile}")
    print(f"Role: {args.role_arn}")
    print("Instance: ml.m5.large x 1")
    print("Maximum runtime: 900 seconds")
    print(f"Training input: {args.input_uri}")
    print(f"Model output: {args.output_uri}")
    print(f"Code location: {args.code_uri}")
    print("Endpoint creation: disabled (this script never calls deploy).")


def submit_training_job(args: argparse.Namespace, job_name: str) -> None:
    import boto3
    import sagemaker
    from sagemaker.sklearn import SKLearn

    project_root = Path(__file__).resolve().parents[1]
    training_source = project_root / "sagemaker" / "training"
    project_source = project_root / "src"
    boto_session = boto3.Session(profile_name=args.profile, region_name=args.region)
    sagemaker_session = sagemaker.Session(boto_session=boto_session)

    estimator = SKLearn(
        entry_point="train.py",
        source_dir=str(training_source),
        dependencies=[str(project_source)],
        role=args.role_arn,
        image_uri="720646828776.dkr.ecr.ap-south-1.amazonaws.com/sagemaker-scikit-learn:1.9-0",
        py_version="py3",
        instance_type="ml.m5.large",
        instance_count=1,
        max_run=900,
        output_path=args.output_uri,
        code_location=args.code_uri,
        sagemaker_session=sagemaker_session,
    )
    estimator.fit(
        inputs={"training": args.input_uri},
        job_name=job_name,
        wait=not args.no_wait,
        logs=not args.no_wait,
    )
    print(f"Training job submitted: {job_name}")


def main() -> None:
    args = parse_args()
    job_name = f"churn360-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}"
    print_plan(args, job_name)

    if not args.confirm_submit:
        print("\nDry run only. No AWS API calls, uploads, or training jobs were created.")
        print("Add --confirm-submit only when you are ready to create the training job.")
        return

    if not args.role_arn or any(
        "configure-me" in value for value in (args.input_uri, args.output_uri, args.code_uri)
    ):
        raise SystemExit("Set CHURN360_ROLE_ARN and CHURN360_BUCKET before submitting.")
    if args.region != "ap-south-1":
        raise SystemExit("The configured training image requires ap-south-1.")
    submit_training_job(args, job_name)


if __name__ == "__main__":
    main()
