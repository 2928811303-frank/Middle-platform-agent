"""执行 init_hardcoded_to_mysql.sql 初始化数据库"""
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

SQL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "init_hardcoded_to_mysql.sql")


def run():
    print(f"连接 MySQL: {DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}")
    conn = pymysql.connect(**DB_CONFIG)
    cursor = conn.cursor()

    with open(SQL_FILE, "r", encoding="utf-8") as f:
        sql_content = f.read()

    # 按分号拆分语句，过滤空行和注释行
    statements = []
    current = []
    for line in sql_content.splitlines():
        stripped = line.strip()
        if stripped.startswith("--") or not stripped:
            continue
        current.append(line)
        if stripped.endswith(";"):
            stmt = "\n".join(current).strip()
            if stmt and stmt != ";":
                statements.append(stmt)
            current = []

    print(f"共 {len(statements)} 条SQL语句，开始执行...")
    ok = 0
    errors = []
    for i, stmt in enumerate(statements, 1):
        try:
            cursor.execute(stmt)
            ok += 1
        except pymysql.err.OperationalError as e:
            if "already exists" in str(e) or e.args[0] in (1050, 1060, 1061, 1062):
                ok += 1  # 忽略已存在
            else:
                errors.append((i, str(e)[:200], stmt[:100]))
        except Exception as e:
            errors.append((i, str(e)[:200], stmt[:100]))

    cursor.close()
    conn.close()

    print(f"\n执行完成: 成功={ok}, 失败={len(errors)}")
    for idx, err, s in errors:
        print(f"  [#{idx}] {err}\n    SQL: {s}...")

    if not errors:
        print("\n[OK] 数据库初始化成功！")
    else:
        print(f"\n[WARN] 有 {len(errors)} 条失败，请检查上方错误信息")


if __name__ == "__main__":
    run()
