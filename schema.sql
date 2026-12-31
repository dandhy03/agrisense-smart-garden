-- ============================================================
-- AgriSense – IoT Smart Garden Database Schema
-- Engine  : MySQL 5.7+ / MariaDB 10.3+
-- ============================================================

CREATE DATABASE IF NOT EXISTS agrisense_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_general_ci;

USE agrisense_db;

-- Tabel utama pencatatan telemetri sensor & keputusan sistem
CREATE TABLE IF NOT EXISTS sensor_logs (
    id             INT AUTO_INCREMENT PRIMARY KEY,
    timestamp      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
    soil_moisture  FLOAT           NOT NULL COMMENT 'Kelembapan tanah (%)',
    temperature    FLOAT           NOT NULL COMMENT 'Suhu lingkungan (°C)',
    water_level    FLOAT           NOT NULL COMMENT 'Level air tangki (%)',
    mode           VARCHAR(10)     NOT NULL DEFAULT 'AUTO' COMMENT 'AUTO | MANUAL',
    ml_decision    TINYINT         NOT NULL DEFAULT 0 COMMENT '0 = Tidak Siram, 1 = Butuh Siram',
    pump_status    VARCHAR(5)      NOT NULL DEFAULT 'OFF' COMMENT 'ON | OFF',
    INDEX idx_timestamp (timestamp)
) ENGINE=InnoDB;
