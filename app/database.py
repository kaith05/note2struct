import os
import pymysql
from datetime import datetime

def get_db_connection():
    """MySQLデータベースへの接続を取得する"""
    return pymysql.connect(
        host=os.getenv("DB_HOST", "db"),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", "note2struct_db"),
        cursorclass=pymysql.cursors.DictCursor
    )

def init_db():
    """テーブルが存在しない場合に初期作成する"""
    try:
        conn = get_db_connection()
        with conn.cursor() as cursor:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS notes (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    title VARCHAR(255) NOT NULL,
                    mode VARCHAR(50) NOT NULL,
                    content_md TEXT NOT NULL,
                    mermaid_code TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """ )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Database initialization error: {e}")

def save_note(title: str, mode: str, content_md: str, mermaid_code: str):
    """解析結果をデータベースに保存する"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            sql = "INSERT INTO notes (title, mode, content_md, mermaid_code) VALUES (%s, %s, %s, %s)"
            cursor.execute(sql, (title, mode, content_md, mermaid_code))
        conn.commit()
    finally:
        conn.close()

def get_all_notes():
    """保存されたノートの履歴を一覧取得する"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT id, title, mode, content_md, mermaid_code, created_at FROM notes ORDER BY id DESC")
            result = cursor.fetchall()
            # 日付オブジェクトを文字列に変換
            for row in result:
                if isinstance(row.get('created_at'), datetime):
                    row['created_at'] = row['created_at'].strftime('%Y-%m-%d %H:%M')
            return result
    finally:
        conn.close()