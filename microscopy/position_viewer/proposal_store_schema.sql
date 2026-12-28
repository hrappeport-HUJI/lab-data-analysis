-- Apply on a local reviews.sqlite connection. Set these pragmas on every writer.
PRAGMA foreign_keys = ON;
PRAGMA recursive_triggers = ON;

BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS machine_proposals (
    proposal_id INTEGER PRIMARY KEY,
    manifest_hash TEXT NOT NULL
        CHECK (length(manifest_hash) = 64 AND manifest_hash NOT GLOB '*[^0-9a-f]*'),
    run_fingerprint TEXT NOT NULL
        CHECK (length(run_fingerprint) = 64 AND run_fingerprint NOT GLOB '*[^0-9a-f]*'),
    target_id TEXT NOT NULL CHECK (length(target_id) > 0),
    frame_first INTEGER NOT NULL CHECK (frame_first >= 0),
    frame_last INTEGER NOT NULL CHECK (frame_last >= frame_first),
    channels_json TEXT NOT NULL
        CHECK (json_valid(channels_json) AND json_type(channels_json) = 'array'
               AND json_array_length(channels_json) > 0),
    evidence_hash TEXT NOT NULL
        CHECK (length(evidence_hash) = 64 AND evidence_hash NOT GLOB '*[^0-9a-f]*'),
    task TEXT NOT NULL CHECK (length(task) > 0),
    model_version TEXT NOT NULL CHECK (length(model_version) > 0),
    prompt_version TEXT NOT NULL CHECK (length(prompt_version) > 0),
    prompt_hash TEXT NOT NULL
        CHECK (length(prompt_hash) = 64 AND prompt_hash NOT GLOB '*[^0-9a-f]*'),
    attempt INTEGER NOT NULL DEFAULT 0 CHECK (attempt >= 0),
    response_json TEXT NOT NULL
        CHECK (json_valid(response_json) AND json_type(response_json) = 'object'),
    response_hash TEXT NOT NULL
        CHECK (length(response_hash) = 64 AND response_hash NOT GLOB '*[^0-9a-f]*'),
    calibration_version TEXT CHECK (length(calibration_version) > 0),
    calibrated_risk REAL CHECK (calibrated_risk BETWEEN 0.0 AND 1.0),
    initial_route TEXT NOT NULL CHECK (initial_route IN ('human_review', 'rank_only', 'random_audit')),
    base_review_revision INTEGER NOT NULL CHECK (base_review_revision >= 0),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    CHECK ((calibration_version IS NULL) = (calibrated_risk IS NULL)),
    CHECK (calibrated_risk IS NOT NULL OR initial_route IN ('human_review', 'random_audit')),
    UNIQUE (manifest_hash, run_fingerprint, target_id, evidence_hash, task,
            model_version, prompt_version, prompt_hash, attempt)
) STRICT;

CREATE TABLE IF NOT EXISTS machine_proposal_adjudications (
    proposal_id INTEGER PRIMARY KEY REFERENCES machine_proposals(proposal_id),
    human_actor TEXT NOT NULL CHECK (length(trim(human_actor)) > 0),
    action TEXT NOT NULL CHECK (action IN ('accepted', 'edited', 'rejected', 'stale')),
    reason TEXT NOT NULL CHECK (length(trim(reason)) > 0),
    reviewed_against_revision INTEGER NOT NULL CHECK (reviewed_against_revision >= 0),
    human_review_revision INTEGER CHECK (human_review_revision > reviewed_against_revision),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    CHECK ((action IN ('accepted', 'edited')) = (human_review_revision IS NOT NULL))
) STRICT;

CREATE INDEX IF NOT EXISTS machine_proposals_target ON machine_proposals
    (manifest_hash, run_fingerprint, target_id, proposal_id);
CREATE INDEX IF NOT EXISTS machine_proposals_route ON machine_proposals
    (manifest_hash, run_fingerprint, initial_route, calibrated_risk, proposal_id);

-- Guard existing rows even against INSERT OR REPLACE on connections where
-- recursive triggers are disabled. Exact request retries use a lookup.
CREATE TRIGGER IF NOT EXISTS machine_proposals_no_replace
BEFORE INSERT ON machine_proposals
WHEN EXISTS (
    SELECT 1 FROM machine_proposals
    WHERE proposal_id = NEW.proposal_id
       OR (manifest_hash, run_fingerprint, target_id, evidence_hash, task,
           model_version, prompt_version, prompt_hash, attempt) =
          (NEW.manifest_hash, NEW.run_fingerprint, NEW.target_id, NEW.evidence_hash,
           NEW.task, NEW.model_version, NEW.prompt_version, NEW.prompt_hash, NEW.attempt)
)
BEGIN
    SELECT RAISE(ABORT, 'proposal already exists');
END;

CREATE TRIGGER IF NOT EXISTS machine_proposals_no_update
BEFORE UPDATE ON machine_proposals
BEGIN
    SELECT RAISE(ABORT, 'machine proposals are append-only');
END;

CREATE TRIGGER IF NOT EXISTS machine_proposals_no_delete
BEFORE DELETE ON machine_proposals
BEGIN
    SELECT RAISE(ABORT, 'machine proposals are append-only');
END;

CREATE TRIGGER IF NOT EXISTS machine_proposal_adjudications_validate
BEFORE INSERT ON machine_proposal_adjudications
BEGIN
    SELECT CASE
        WHEN NOT EXISTS (SELECT 1 FROM machine_proposals WHERE proposal_id = NEW.proposal_id)
        THEN RAISE(ABORT, 'unknown proposal')
        WHEN EXISTS (SELECT 1 FROM machine_proposal_adjudications WHERE proposal_id = NEW.proposal_id)
        THEN RAISE(ABORT, 'proposal already adjudicated')
        WHEN NEW.reviewed_against_revision < (
            SELECT base_review_revision FROM machine_proposals WHERE proposal_id = NEW.proposal_id
        )
        THEN RAISE(ABORT, 'review revision predates proposal')
    END;
END;

CREATE TRIGGER IF NOT EXISTS machine_proposal_adjudications_no_update
BEFORE UPDATE ON machine_proposal_adjudications
BEGIN
    SELECT RAISE(ABORT, 'proposal adjudications are append-only');
END;

CREATE TRIGGER IF NOT EXISTS machine_proposal_adjudications_no_delete
BEFORE DELETE ON machine_proposal_adjudications
BEGIN
    SELECT RAISE(ABORT, 'proposal adjudications are append-only');
END;

COMMIT;
