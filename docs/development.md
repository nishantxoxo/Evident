# Development

Copy the example environment files and start the infrastructure dependencies.

```powershell
Copy-Item .env.example .env
Copy-Item apps/web/.env.example apps/web/.env.local
docker compose up -d postgres redis minio
```

Run backend migrations and the API from the `backend` directory. Run the Next.js application from `apps/web`.
