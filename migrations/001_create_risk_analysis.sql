CREATE TABLE IF NOT EXISTS risk_analysis (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(10) NOT NULL,
    analysis TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
