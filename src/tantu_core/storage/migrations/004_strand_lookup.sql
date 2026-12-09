-- Support typed adjacency lookups in either direction, in strand ID order.
CREATE INDEX IF NOT EXISTS idx_strands_source_type
    ON strands (source_id, link_type, strand_id, target_id);

CREATE INDEX IF NOT EXISTS idx_strands_target_type
    ON strands (target_id, link_type, strand_id, source_id);
