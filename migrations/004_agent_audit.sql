CREATE TABLE IF NOT EXISTS eaep_agent_effects(
 tenant_id text NOT NULL, workflow_id text NOT NULL, call_id text NOT NULL,
 payload jsonb NOT NULL, payload_sha256 text NOT NULL,
 created_at timestamptz NOT NULL DEFAULT now(),
 PRIMARY KEY(tenant_id,workflow_id,call_id));
ALTER TABLE eaep_agent_effects ENABLE ROW LEVEL SECURITY;
ALTER TABLE eaep_agent_effects FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS agent_scope ON eaep_agent_effects;
CREATE POLICY agent_scope ON eaep_agent_effects USING (tenant_id=current_setting('eaep.tenant_id',true)) WITH CHECK(tenant_id=current_setting('eaep.tenant_id',true));
