"""MinIO / S3-compatible object storage — the local-full and production profiles.

boto3 is synchronous; every call is offloaded to a worker thread so it can't block the
event loop, the same pattern used for rasterio/Pillow in ``infrastructure/imaging``.
"""

from __future__ import annotations

import asyncio

import boto3
from botocore.client import Config as BotoConfig
from botocore.exceptions import ClientError

from app.core.logging import get_logger
from app.domain.interfaces import ObjectStorage

logger = get_logger(__name__)


class MinioStorage(ObjectStorage):
    """Talks to MinIO (or any S3-compatible endpoint) via boto3's S3 client."""

    def __init__(
        self,
        *,
        endpoint: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        secure: bool = False,
    ) -> None:
        self._bucket = bucket
        scheme = "https" if secure else "http"
        self._client = boto3.client(
            "s3",
            endpoint_url=f"{scheme}://{endpoint}",
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            # MinIO needs path-style addressing (endpoint/bucket/key); AWS S3's default
            # virtual-hosted style (bucket.endpoint/key) doesn't resolve for it.
            config=BotoConfig(s3={"addressing_style": "path"}, signature_version="s3v4"),
        )
        self._ensure_bucket()

    async def put(self, key: str, data: bytes, *, content_type: str) -> None:
        await asyncio.to_thread(
            self._client.put_object,
            Bucket=self._bucket,
            Key=key,
            Body=data,
            ContentType=content_type,
        )

    async def get(self, key: str) -> bytes:
        response = await asyncio.to_thread(
            self._client.get_object, Bucket=self._bucket, Key=key
        )
        body: bytes = await asyncio.to_thread(response["Body"].read)
        return body

    async def delete(self, key: str) -> None:
        await asyncio.to_thread(self._client.delete_object, Bucket=self._bucket, Key=key)

    async def exists(self, key: str) -> bool:
        try:
            await asyncio.to_thread(self._client.head_object, Bucket=self._bucket, Key=key)
            return True
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey"):
                return False
            raise

    def _ensure_bucket(self) -> None:
        """Create the bucket on first use so a fresh MinIO instance doesn't need a manual
        setup step — safe to call every startup, head_bucket is idempotent."""
        try:
            self._client.head_bucket(Bucket=self._bucket)
        except ClientError:
            self._client.create_bucket(Bucket=self._bucket)
            logger.info("storage_bucket_created", bucket=self._bucket)
