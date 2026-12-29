from fastapi import APIRouter, Depends
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.db.session import get_db_session

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> dict:
    components: dict[str, str] = {}

    try:
        await session.execute(text("SELECT 1"))
        components["postgres"] = "healthy"
    except Exception:
        components["postgres"] = "unavailable"

    redis_client = Redis.from_url(settings.redis_url, socket_connect_timeout=1)
    try:
        await redis_client.ping()
        components["redis"] = "healthy"
    except Exception:
        components["redis"] = "unavailable"
    finally:
        await redis_client.aclose()

    status = "healthy" if all(value == "healthy" for value in components.values()) else "degraded"
    return {
        "status": status,
        "environment": settings.environment,
        "components": components,
    }
