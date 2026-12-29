export type HealthResponse = {
  status: "healthy" | "degraded";
  environment: string;
  components: Record<string, string>;
};
