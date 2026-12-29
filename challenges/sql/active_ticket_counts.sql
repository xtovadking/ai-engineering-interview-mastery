SELECT
    n.tenant_id,
    COUNT(t.ticket_id) AS active_tickets
FROM tenants AS n
LEFT JOIN tickets AS t
    ON t.tenant_id = n.tenant_id
    AND t.status IN ('open', 'pending')
GROUP BY n.tenant_id
ORDER BY n.tenant_id;
