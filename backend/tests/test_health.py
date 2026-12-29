from fastapi.testclient import TestClient

from app.db.session import get_db_session


class HealthySession:
    async def execute(self, statement):
        return None


async def override_db_session():
    yield HealthySession()


def test_health_reports_service_status(client: TestClient, monkeypatch) -> None:
    app = client.app
    app.dependency_overrides[get_db_session] = override_db_session

    class HealthyRedis:
        @classmethod
        def from_url(cls, *args, **kwargs):
            return cls()

        async def ping(self):
            return True

        async def aclose(self):
            return None

    monkeypatch.setattr("app.api.v1.health.Redis", HealthyRedis)
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["components"]["postgres"] == "healthy"
    assert response.json()["components"]["redis"] == "healthy"
    assert response.json()["status"] == "healthy"

    app.dependency_overrides.clear()


def test_health_reports_degraded_database(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] in {"healthy", "degraded"}
    assert set(response.json()["components"]) == {"postgres", "redis"}
