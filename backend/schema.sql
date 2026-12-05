PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS catalog (
    sku TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    name_ur TEXT NOT NULL DEFAULT '',
    brand TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT '',
    aliases TEXT NOT NULL DEFAULT '[]',
    alias_group TEXT NOT NULL DEFAULT '',
    unit TEXT NOT NULL,
    base_price REAL NOT NULL,
    daily_price REAL,
    bulk_threshold REAL,
    bulk_price REAL,
    bulk_discount_pct REAL,
    is_active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS stock (
    sku TEXT PRIMARY KEY REFERENCES catalog(sku) ON DELETE CASCADE,
    qty REAL NOT NULL DEFAULT 0,
    low_stock_threshold REAL NOT NULL DEFAULT 5,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    phone TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    name_ur TEXT NOT NULL DEFAULT '',
    customer_type TEXT NOT NULL DEFAULT 'household',
    credit_limit REAL NOT NULL DEFAULT 0,
    balance REAL NOT NULL DEFAULT 0,
    is_new INTEGER NOT NULL DEFAULT 0,
    language_pref TEXT NOT NULL DEFAULT 'roman_urdu',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    status TEXT NOT NULL DEFAULT 'new'
        CHECK(status IN ('new', 'needs_clarification', 'confirmed', 'packed', 'delivered', 'rejected', 'cancelled')),
    current_version INTEGER NOT NULL DEFAULT 0,
    subtotal REAL NOT NULL DEFAULT 0,
    discount_total REAL NOT NULL DEFAULT 0,
    total REAL NOT NULL DEFAULT 0,
    payment_type TEXT NOT NULL DEFAULT 'credit',
    delivery_date TEXT,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    confirmed_at TEXT
);

CREATE TABLE IF NOT EXISTS order_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    sku TEXT NOT NULL REFERENCES catalog(sku),
    item_name TEXT NOT NULL,
    qty REAL NOT NULL,
    unit TEXT NOT NULL,
    base_unit_price REAL NOT NULL,
    unit_price REAL NOT NULL,
    bulk_applied INTEGER NOT NULL DEFAULT 0,
    line_total REAL NOT NULL,
    raw_text TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS order_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    snapshot_json TEXT NOT NULL,
    diff_json TEXT NOT NULL,
    change_reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE(order_id, version)
);

CREATE TABLE IF NOT EXISTS customer_item_stats (
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    sku TEXT NOT NULL REFERENCES catalog(sku),
    purchase_count INTEGER NOT NULL DEFAULT 0,
    total_qty REAL NOT NULL DEFAULT 0,
    last_purchased_at TEXT,
    PRIMARY KEY (customer_id, sku)
);

CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT,
    raw_term TEXT NOT NULL,
    normalized_term TEXT NOT NULL,
    corrected_sku TEXT NOT NULL REFERENCES catalog(sku),
    source TEXT NOT NULL DEFAULT 'owner',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS term_cache (
    normalized_term TEXT PRIMARY KEY,
    raw_term TEXT NOT NULL,
    sku TEXT REFERENCES catalog(sku),
    item_name TEXT NOT NULL DEFAULT '',
    unit TEXT NOT NULL DEFAULT 'unknown',
    quantity_value REAL,
    confidence REAL NOT NULL DEFAULT 1.0,
    source TEXT NOT NULL DEFAULT 'customer_confirmed',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    msg_id TEXT UNIQUE,
    sender TEXT NOT NULL,
    direction TEXT NOT NULL DEFAULT 'inbound'
        CHECK(direction IN ('inbound', 'outbound')),
    msg_type TEXT NOT NULL DEFAULT 'text'
        CHECK(msg_type IN ('text', 'audio', 'image')),
    body TEXT NOT NULL DEFAULT '',
    media_path TEXT,
    transcript TEXT,
    msg_hash TEXT,
    order_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversation_state (
    customer_id TEXT PRIMARY KEY REFERENCES customers(customer_id),
    phone TEXT NOT NULL,
    active_order_id TEXT,
    pending_question_json TEXT,
    pending_lines_json TEXT NOT NULL DEFAULT '[]',
    last_intent TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL,
    customer_id TEXT,
    order_id TEXT,
    step_name TEXT NOT NULL,
    input_json TEXT NOT NULL,
    output_json TEXT NOT NULL,
    risk_flags TEXT NOT NULL DEFAULT '[]',
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS owner_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    order_id TEXT,
    queue_type TEXT NOT NULL,
    reason TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK(status IN ('pending', 'approved', 'corrected', 'dismissed')),
    resolution_json TEXT,
    created_at TEXT NOT NULL,
    resolved_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_catalog_alias_group ON catalog(alias_group);
CREATE INDEX IF NOT EXISTS idx_messages_sender_hash_time ON messages(sender, msg_hash, created_at);
CREATE INDEX IF NOT EXISTS idx_orders_customer_status ON orders(customer_id, status);
CREATE INDEX IF NOT EXISTS idx_traces_trace_id ON traces(trace_id);
CREATE INDEX IF NOT EXISTS idx_traces_customer ON traces(customer_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_corrections_lookup ON corrections(customer_id, normalized_term);
CREATE INDEX IF NOT EXISTS idx_owner_queue_status ON owner_queue(status, created_at);
