"""Cloud settings for the scripts in this directory, read from the environment (never hard-coded).

`source env.sh` loads them from the gitignored `.secrets/aws.env`:
  FLEXDP_AWS_PROFILE   AWS CLI profile name (optional: default credential chain if unset)
  FLEXDP_AWS_REGION    region (default us-east-1)
  FLEXDP_S3_BUCKET     bucket for job code, the data tar and job outputs
  FLEXDP_SM_ROLE       ARN of the SageMaker execution role (needed by submit.py only)
"""
import os

PROFILE = os.environ.get("FLEXDP_AWS_PROFILE") or None
REGION = os.environ.get("FLEXDP_AWS_REGION", "us-east-1")


def need(name):
    v = os.environ.get(name)
    if not v:
        raise SystemExit(f"{name} is not set: `source env.sh` (it loads .secrets/aws.env), see scripts/sm/awscfg.py")
    return v


def bucket():
    return need("FLEXDP_S3_BUCKET")


def role():
    return need("FLEXDP_SM_ROLE")


def session():
    import boto3
    return boto3.Session(profile_name=PROFILE, region_name=REGION)


def cli_profile_args():
    return ["--profile", PROFILE] if PROFILE else []
