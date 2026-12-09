-- ==========================================================================
--  database.sql  -  complete schema for the WhatsApp Expense Assistant
-- ==========================================================================
--  Run it once, either with:
--      mysql -u root -p < database.sql
--  or (easier on Windows):
--      python database.py --init
--
--  utf8mb4 is important: it is the only MySQL charset that can store the
--  rupee sign and the emoji we use in WhatsApp replies.
-- ==========================================================================

CREATE DATABASE IF NOT EXISTS expense_tracker
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE expense_tracker;


-- --------------------------------------------------------------------------
-- 1. users  -  one row per WhatsApp number that talks to the bot
-- --------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id               INT AUTO_INCREMENT PRIMARY KEY,
    name             VARCHAR(100)   DEFAULT NULL,
    whatsapp_number  VARCHAR(20)    NOT NULL UNIQUE,
    monthly_budget   DECIMAL(12, 2) NOT NULL DEFAULT 0.00,

    -- Remembers which budget alert (80 / 100) we already sent this month,
    -- so the user is not spammed with the same warning after every expense.
    alert_level_sent INT            NOT NULL DEFAULT 0,
    alert_month      CHAR(7)        DEFAULT NULL,   -- format: 2026-08

    created_at       TIMESTAMP      NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4;


-- --------------------------------------------------------------------------
-- 2. expenses  -  one row per recorded expense (text message OR receipt)
-- --------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS expenses (
    id             INT AUTO_INCREMENT PRIMARY KEY,
    user_id        INT            NOT NULL,
    date           DATE           NOT NULL,
    merchant       VARCHAR(150)   DEFAULT NULL,
    description    VARCHAR(255)   DEFAULT NULL,
    amount         DECIMAL(12, 2) NOT NULL,
    category       VARCHAR(50)    NOT NULL DEFAULT 'Other',

    -- 'text'    -> came from a normal WhatsApp message
    -- 'receipt' -> came from a photo that went through Tesseract OCR
    source         VARCHAR(20)    NOT NULL DEFAULT 'text',

    -- file name of the saved photo inside uploads/ (NULL for text expenses)
    receipt_image  VARCHAR(255)   DEFAULT NULL,

    created_at     TIMESTAMP      NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_expenses_user
        FOREIGN KEY (user_id) REFERENCES users (id)
        ON DELETE CASCADE,

    -- Nearly every report filters by "this user, this month", so an index
    -- on (user_id, date) makes those queries fast.
    INDEX idx_user_date (user_id, date),
    INDEX idx_user_category (user_id, category)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4;


-- --------------------------------------------------------------------------
-- 3. expense_items  -  the individual lines of a receipt
-- --------------------------------------------------------------------------
--  A receipt for 840 rupees becomes 1 row in `expenses` and N rows here
--  (Rice 650, Milk 70, Biscuits 120). Each line gets its own category so
--  "Shampoo" inside a supermarket bill is counted as Personal Care and not
--  as Groceries.
-- --------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS expense_items (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    expense_id  INT            NOT NULL,
    item_name   VARCHAR(150)   NOT NULL,
    amount      DECIMAL(12, 2) NOT NULL,
    category    VARCHAR(50)    NOT NULL DEFAULT 'Other',

    CONSTRAINT fk_items_expense
        FOREIGN KEY (expense_id) REFERENCES expenses (id)
        ON DELETE CASCADE,

    INDEX idx_expense (expense_id)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4;


-- --------------------------------------------------------------------------
-- 4. pending_expenses  -  short-lived "waiting for a yes/no" storage
-- --------------------------------------------------------------------------
--  Used by the duplicate check. When the bot asks
--      "This expense may already be recorded... add it again?"
--  the half-finished expense is parked here as JSON until the user replies
--  "yes" or "no". Keeping it in MySQL (instead of a Python variable) means
--  the answer still works after the Flask server restarts.
-- --------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS pending_expenses (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    user_id     INT       NOT NULL,
    payload     TEXT      NOT NULL,          -- the expense encoded as JSON
    created_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_pending_user
        FOREIGN KEY (user_id) REFERENCES users (id)
        ON DELETE CASCADE,

    INDEX idx_pending_user (user_id)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4;
