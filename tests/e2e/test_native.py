"""Explicit opt-in native exercise. Requires disposable enterprise Compose stack."""
import os,unittest
@unittest.skipUnless(os.environ.get("EAEP_NATIVE_TEST")=="1","native infrastructure not enabled")
class NativeTests(unittest.TestCase):
    def test_release_scope(self):
        import psycopg
        from eaep.retrieval.minilm import MiniLMEmbedder
        from eaep.retrieval.native import seed
        from eaep.rag.fixture import load_fixture_release
        from eaep.rag.release import AuthorizedScope
        from eaep.retrieval.pg import search_candidates
        e=MiniLMEmbedder();release=load_fixture_release(e.model_id)
        with psycopg.connect(os.environ["EAEP_DATABASE_URL"],autocommit=True) as db:
            self.assertEqual(db.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0],"1.0.0")
            seed(db,e)
            s=AuthorizedScope("t1","T-10003",frozenset({"policy-01"}))
            d,l=search_candidates(db,s,release,"account access",e.encode(["account access"])[0],e.model_id)
            self.assertTrue(d)
            self.assertTrue(all(x[0].startswith("t1/policy-01/r1/") for x in d+l))
            self.assertEqual(search_candidates(db,AuthorizedScope("t1","T-10003",frozenset()),release,"account",e.encode(["account"])[0],e.model_id),([],[]))
            # Explicit denied scope: GUC empty => no rows through forced RLS.
            with db.transaction():
                db.execute("SELECT set_config('eaep.tenant_id','',true)")
                self.assertEqual(db.execute("SELECT count(*) FROM eaep_knowledge_chunks").fetchone()[0],0)
    def test_hnsw_vs_exact_reference(self):
        import json, psycopg
        from eaep.retrieval.minilm import MiniLMEmbedder
        from eaep.retrieval.native import seed
        from eaep.retrieval.pg import vector_literal
        e=MiniLMEmbedder()
        v=vector_literal(e.encode(["account access password reset"])[0])
        query=("SELECT chunk_id, embedding <=> %s::vector AS distance "
               "FROM eaep_knowledge_chunks WHERE tenant_id=%s "
               "ORDER BY distance LIMIT 3")
        def index_names(node):
            return ([node["Index Name"]] if "Index Name" in node else []) + [
                x for child in node.get("Plans",[]) for x in index_names(child)]
        with psycopg.connect(os.environ["EAEP_DATABASE_URL"],autocommit=True) as db:
            seed(db,e)
            seed(db,e)  # immutable replay must not duplicate rows
            with db.transaction():
                db.execute("SELECT set_config('eaep.tenant_id','t1',true)")
                db.execute("SET LOCAL enable_indexscan = off")
                db.execute("SET LOCAL enable_indexonlyscan = off")
                db.execute("SET LOCAL enable_bitmapscan = off")
                exact=db.execute(query,(v,"t1")).fetchall()
            with db.transaction():
                db.execute("SELECT set_config('eaep.tenant_id','t1',true)")
                db.execute("SET LOCAL enable_seqscan = off")
                db.execute("SET LOCAL enable_bitmapscan = off")
                db.execute("SET LOCAL enable_sort = off")
                db.execute("SET LOCAL hnsw.iterative_scan = 'strict_order'")
                plan=db.execute("EXPLAIN (FORMAT JSON) "+query,(v,"t1")).fetchone()[0][0]["Plan"]
                approx=db.execute(query,(v,"t1")).fetchall()
            self.assertIn("knowledge_vector_idx",index_names(plan))
            self.assertEqual(len(exact),3)
            self.assertEqual(len(approx),3)
            self.assertTrue(all(x[0].startswith("t1/") for x in approx))
            recall=len({x[0] for x in exact}&{x[0] for x in approx})/3
            self.assertGreaterEqual(recall,.8)
            print(json.dumps({"hnsw_recall_at_3": recall,"index": "knowledge_vector_idx",
                              "scope": "synthetic tenant t1", "forced_plan": True,
                              "production_approved": False}))
    def test_service(self):
        import httpx,time,uuid
        from eaep.generation.demo import local_ticket
        token=os.environ["EAEP_LAB_TOKEN"];headers={"Authorization":"Bearer "+token,"Idempotency-Key":uuid.uuid4().hex}
        url="http://127.0.0.1:8000/predictions"
        with httpx.Client(timeout=5) as c:
            response=c.post(url,headers=headers,json=local_ticket().model_dump());response.raise_for_status();j=response.json()
            self.assertEqual(c.post(url,headers=headers,json=local_ticket().model_dump()).json()["job_id"],j["job_id"])
            for _ in range(50):
                r=c.get(url+"/"+j["job_id"],headers=headers);r.raise_for_status()
                if r.json()["state"]=="complete":break
                time.sleep(.2)
            self.assertEqual(r.json()["state"],"complete")
