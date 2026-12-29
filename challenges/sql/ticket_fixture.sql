CREATE TABLE tenants (
    tenant_id TEXT PRIMARY KEY
);
CREATE TABLE tickets (
    tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id),
    ticket_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'pending', 'closed')),
    PRIMARY KEY (tenant_id, ticket_id)
);
INSERT INTO tenants VALUES ('t1'), ('t2'), ('t3');
INSERT INTO tickets VALUES
    ('t1', 'T-1', 'open'),
    ('t1', 'T-2', 'pending'),
    ('t1', 'T-3', 'closed'),
    ('t2', 'T-1', 'closed');
