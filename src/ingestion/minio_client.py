import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class MinioClient:
    """
    Thin wrapper around boto3 S3 client pointing at a MinIO instance.

    Connection settings are read from environment variables:
      MINIO_ENDPOINT  — e.g. "http://localhost:9000"
      MINIO_ACCESS_KEY
      MINIO_SECRET_KEY
      MINIO_BUCKET    — default bucket name
      MINIO_SECURE    — "true" / "false"  (default false)
    """

    def __init__(
        self,
        endpoint: Optional[str] = None,
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        bucket: Optional[str] = None,
        secure: Optional[bool] = None,
    ):
        import boto3
        from botocore.config import Config

        self.endpoint = endpoint or os.getenv("MINIO_ENDPOINT", "http://localhost:9000")
        if self.endpoint and "://" not in self.endpoint:
            # boto3 requires full endpoint URL with scheme.
            self.endpoint = f"http://{self.endpoint}"
        self.access_key = access_key or os.getenv("MINIO_ACCESS_KEY", "minioadmin")
        self.secret_key = secret_key or os.getenv("MINIO_SECRET_KEY", "minioadmin")
        self.bucket = bucket or os.getenv("MINIO_BUCKET", "rag-hse")
        _secure_env = os.getenv("MINIO_SECURE", "false").lower() == "true"
        self.secure = secure if secure is not None else _secure_env

        self._client = boto3.client(
            "s3",
            endpoint_url=self.endpoint,
            aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key,
            config=Config(signature_version="s3v4"),
        )
        self._ensure_bucket()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def upload(self, local_path: str | Path, object_name: Optional[str] = None) -> str:
        """Upload a local file to MinIO. Returns the object name."""
        path = Path(local_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        key = object_name or path.name
        self._client.upload_file(str(path), self.bucket, key)
        logger.info("Uploaded %s → s3://%s/%s", path, self.bucket, key)
        return key

    def download(self, object_name: str, local_path: str | Path) -> None:
        """Download an object from MinIO to local_path."""
        dest = Path(local_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(self.bucket, object_name, str(dest))
        logger.info("Downloaded s3://%s/%s → %s", self.bucket, object_name, dest)

    def exists(self, object_name: str) -> bool:
        """Return True if the object exists in the bucket."""
        from botocore.exceptions import ClientError
        try:
            self._client.head_object(Bucket=self.bucket, Key=object_name)
            return True
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("404", "NoSuchKey"):
                return False
            raise

    def delete(self, object_name: str) -> None:
        """Delete an object from the bucket."""
        self._client.delete_object(Bucket=self.bucket, Key=object_name)
        logger.info("Deleted s3://%s/%s", self.bucket, object_name)

    def list_objects(self, prefix: str = "") -> list[str]:
        """Return a list of object names matching the given prefix."""
        paginator = self._client.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
        return keys

    def get_url(self, object_name: str, expires: int = 3600) -> str:
        """Generate a presigned URL valid for `expires` seconds."""
        return self._client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": object_name},
            ExpiresIn=expires,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _ensure_bucket(self) -> None:
        from botocore.exceptions import ClientError
        try:
            self._client.head_bucket(Bucket=self.bucket)
        except ClientError as exc:
            code = exc.response["Error"]["Code"]
            if code in ("404", "NoSuchBucket"):
                self._client.create_bucket(Bucket=self.bucket)
                logger.info("Created MinIO bucket: %s", self.bucket)
            else:
                raise
