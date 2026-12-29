CREATE TABLE IF NOT EXISTS prediction_jobs(
 job_id text PRIMARY KEY, tenant_id text NOT NULL, idempotency_key text NOT NULL,
 release_id text NOT NULL, payload text NOT NULL, fingerprint text NOT NULL,
 state text NOT NULL DEFAULT 'queued' CHECK(state IN ('queued','running','complete','failed')),
 attempts int NOT NULL DEFAULT 0 CHECK(attempts>=0), created_at timestamptz NOT NULL DEFAULT now(),
 lease_token text, lease_until double precision, result jsonb,
 UNIQUE(tenant_id,idempotency_key));
CREATE INDEX IF NOT EXISTS prediction_claim_idx ON prediction_jobs(release_id,state,created_at);
DO $$ BEGIN
 IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='eaep_job_runtime') THEN
  CREATE ROLE eaep_job_runtime NOLOGIN NOSUPERUSER NOBYPASSRLS;
 END IF;
END $$;
GRANT SELECT,INSERT,UPDATE ON prediction_jobs TO eaep_job_runtime;
