"""将 data/db_connections.json 和 data/datasource.json 同步到 MySQL。

用法：
    python scripts/sync_datasource_json.py
"""
import json
import os
import sys

import pymysql

DB_CONFIG = {
    "host": "120.25.209.253",
    "port": 3306,
    "user": "root",
    "password": "hntsMysqlPwd123!",
    "database": "ds_ai",
    "charset": "utf8mb4",
    "autocommit": True,
}

DATA_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
DS_JSON   = os.path.join(DATA_DIR, "datasource.json")
CONN_JSON = os.path.join(DATA_DIR, "db_connections.json")

# ─── sys_db_connection 字段 ───────────────────────────────────

CONN_FIELDS = [
    "conn_id", "tenant_id", "name", "description",
    "db_type", "host", "port", "db_name",
    "db_user", "db_password", "timeout",
    "created_at", "updated_at",
]

# db_connections.json 中字段名与 DB 列名不同时的映射（json_key → db_col）
CONN_KEY_MAP = {
    "user":     "db_user",
    "password": "db_password",
}

# ─── sys_datasource 字段 ──────────────────────────────────────

DS_FIELDS = [
    "ds_id", "tenant_id", "ds_type", "name", "description", "is_active",
    "seasonal_index", "target_agents", "inline_data",
    "erp_base_url", "erp_orders_path", "erp_stock_path", "erp_suppliers_path",
    "erp_headers", "erp_params", "erp_timeout",
    "csv_orders_file", "csv_stock_file", "csv_suppliers_file",
    "db_conn_id", "db_query_mode",
    "db_orders_table", "db_orders_fields", "db_orders_where", "db_orders_limit",
    "db_stock_table", "db_stock_fields", "db_stock_where",
    "db_suppliers_table", "db_suppliers_fields", "db_suppliers_where",
    "db_orders_sql", "db_stock_sql", "db_suppliers_sql",
    "db_query_params", "db_table_schemas",
    "created_at", "updated_at",
]

DS_JSON_FIELDS = {"seasonal_index", "target_agents", "inline_data", "erp_headers", "erp_params", "db_query_params"}


def _serialize(field: str, val, json_fields: set):
    if val is None:
        return None
    if field in json_fields:
        return json.dumps(val, ensure_ascii=False) if not isinstance(val, str) else val
    return val


# ─── 同步数据库连接 ───────────────────────────────────────────

def sync_db_connections(cursor):
    """同步 db_connections.json → sys_db_connection"""
    if not os.path.exists(CONN_JSON):
        print(f"[SKIP] {CONN_JSON} 不存在，跳过数据库连接同步")
        return

    with open(CONN_JSON, "r", encoding="utf-8") as f:
        conn_map: dict = json.load(f)

    if not conn_map:
        print("[INFO] db_connections.json 为空，跳过")
        return

    print(f"[INFO] 读到 {len(conn_map)} 条数据库连接，开始同步到 sys_db_connection...")

    placeholders = ", ".join([f"%({f})s" for f in CONN_FIELDS])
    update_clause = ", ".join([
        f"{f}=VALUES({f})" for f in CONN_FIELDS
        if f not in ("conn_id", "tenant_id", "created_at")
    ])
    sql = (
        f"INSERT INTO sys_db_connection ({', '.join(CONN_FIELDS)}) "
        f"VALUES ({placeholders}) "
        f"ON DUPLICATE KEY UPDATE {update_clause}, updated_at=NOW()"
    )

    ok = 0
    for conn_id, row in conn_map.items():
        params = {}
        for db_col in CONN_FIELDS:
            # 找到该 db_col 对应的 JSON key（可能被重命名）
            json_key = next((k for k, v in CONN_KEY_MAP.items() if v == db_col), db_col)
            val = row.get(json_key)
            if val is None:
                val = row.get(db_col)  # 兜底：直接按 db_col 查
            params[db_col] = val
        params["conn_id"] = conn_id
        params.setdefault("created_at", None)
        params.setdefault("updated_at", None)
        try:
            cursor.execute(sql, params)
            ok += 1
            print(f"  [OK] {conn_id}  {row.get('name', '')}")
        except Exception as e:
            print(f"  [FAIL] {conn_id}  {e}")

    print(f"数据库连接同步完成: 成功={ok}/{len(conn_map)}\n")


# ─── 同步数据源 ───────────────────────────────────────────────

def sync_datasources(cursor):
    """同步 datasource.json → sys_datasource"""
    if not os.path.exists(DS_JSON):
        print(f"[SKIP] {DS_JSON} 不存在，跳过数据源同步")
        return

    with open(DS_JSON, "r", encoding="utf-8") as f:
        ds_map: dict = json.load(f)

    if not ds_map:
        print("[INFO] datasource.json 为空，无需同步")
        return

    print(f"[INFO] 读到 {len(ds_map)} 条数据源，开始同步到 sys_datasource...")

    placeholders = ", ".join([f"%({f})s" for f in DS_FIELDS])
    update_clause = ", ".join([
        f"{f}=VALUES({f})" for f in DS_FIELDS
        if f not in ("ds_id", "tenant_id", "created_at")
    ])
    sql = (
        f"INSERT INTO sys_datasource ({', '.join(DS_FIELDS)}) "
        f"VALUES ({placeholders}) "
        f"ON DUPLICATE KEY UPDATE {update_clause}, updated_at=NOW()"
    )

    ok = 0
    errors = []
    for ds_id, row in ds_map.items():
        params = {field: _serialize(field, row.get(field), DS_JSON_FIELDS) for field in DS_FIELDS}
        params["ds_id"] = ds_id
        params.setdefault("created_at", None)
        params.setdefault("updated_at", None)
        try:
            cursor.execute(sql, params)
            ok += 1
            print(f"  [OK] {ds_id}  {row.get('name', '')}")
        except Exception as e:
            errors.append((ds_id, str(e)))
            print(f"  [FAIL] {ds_id}  {e}")

    print(f"数据源同步完成: 成功={ok}, 失败={len(errors)}")
    for ds_id, err in errors:
        print(f"  {ds_id}: {err}")
    if not errors:
        print("[OK] 全部同步成功！")


# ─── 入口 ─────────────────────────────────────────────────────

def run():
    conn = pymysql.connect(**DB_CONFIG)
    cursor = conn.cursor()
    try:
        sync_db_connections(cursor)
        sync_datasources(cursor)
    finally:
        cursor.close()
        conn.close()


if __name__ == "__main__":
    run()
