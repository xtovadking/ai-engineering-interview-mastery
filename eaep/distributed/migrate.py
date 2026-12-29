import os
from pathlib import Path
def main():
    import psycopg
    from psycopg import sql
    with psycopg.connect(os.environ["EAEP_ADMIN_DATABASE_URL"],autocommit=True) as db:
        db.execute(Path("migrations/003_prediction_jobs.sql").read_text())
        secret=os.environ["EAEP_RUNTIME_PASSWORD"]
        if not db.execute("SELECT 1 FROM pg_roles WHERE rolname='eaep_runtime'").fetchone():
            db.execute(sql.SQL("CREATE ROLE eaep_runtime LOGIN NOSUPERUSER NOBYPASSRLS PASSWORD {}").format(sql.Literal(secret)))
        else:db.execute(sql.SQL("ALTER ROLE eaep_runtime PASSWORD {}").format(sql.Literal(secret)))
        db.execute("GRANT eaep_job_runtime TO eaep_runtime")
        if os.environ.get("EAEP_ENABLE_VECTOR")=="1":
            db.execute(Path("migrations/002_vector.sql").read_text())
            db.execute(Path("migrations/004_agent_audit.sql").read_text())
            db.execute("GRANT eaep_reader,eaep_ingest TO eaep_runtime")
            db.execute("GRANT SELECT,INSERT ON eaep_agent_effects TO eaep_runtime")
            installed=db.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0]
            if installed!="1.0.0":raise RuntimeError(f"Expected pgvector 1.0.0; image has {installed}")
if __name__=="__main__":main()
