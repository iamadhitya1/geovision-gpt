"""Storage backend selection — mirrors ``infrastructure/cache/factory.py``'s pattern."""

from __future__ import annotations

from app.core.config import Settings
from app.core.logging import get_logger
from app.domain.interfaces import ObjectStorage

logger = get_logger(__name__)


def build_storage(settings: Settings) -> ObjectStorage:
    """Return the configured object storage implementation.

    ``s3`` reuses the MinIO client since both speak the S3 API; the distinction in
    ``GVG_STORAGE_BACKEND`` exists for operators, not for the code, which treats them
    identically.
    """
    if settings.storage_backend in ("minio", "s3"):
        from app.infrastructure.storage.minio_storage import MinioStorage

        logger.info("storage_backend_selected", backend=settings.storage_backend)
        return MinioStorage(
            endpoint=settings.minio_endpoint,
            access_key=settings.minio_access_key.get_secret_value(),
            secret_key=settings.minio_secret_key.get_secret_value(),
            bucket=settings.minio_bucket,
            secure=settings.is_production,
        )

    from app.infrastructure.storage.filesystem import FilesystemStorage

    logger.info("storage_backend_selected", backend="filesystem")
    return FilesystemStorage(settings.storage_root)
