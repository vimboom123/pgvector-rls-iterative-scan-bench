#!/usr/bin/env python3
"""
Clean-room PostgreSQL Row-Level Security (RLS) + pgvector 0.8+ HNSW
iterative_scan Recall@10 vs Latency Benchmark.

Demonstrates post-filtering ef_search candidate exhaustion under skewed
multi-tenant RLS selectivity (0.5% to 50%) and measures recovery across:
  - hnsw.iterative_scan = off (ef_search=40, default pre-1.0 behavior)
  - hnsw.iterative_scan = off (ef_search=200, naive static ef_search tuning)
  - hnsw.iterative_scan = relaxed_order (ef_search=40)
  - hnsw.iterative_scan = strict_order (ef_search=40)
  - exact_seqscan (enable_indexscan=off, enable_bitmapscan=off ground truth)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psycopg


# Exact selectivity buckets matching the benchmark specification:
# Sum of benchmark tenants = 68.5%; filler tenants 101..163 contribute 31.5% (63 * 0.5%).
BENCHMARK_TENANTS: list[tuple[int, float]] = [
    (1, 0.5),
    (2, 1.0),
    (3, 2.0),
    (4, 5.0),
    (5, 10.0),
    (6, 50.0),
]

FILLER_TENANT_COUNT = 63  # 63 * 0.5% = 31.5% -> total = 100.0%


def generate_corpus(
    total_rows: int,
    dim: int,
    n_topics: int,
    noise_std: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a deterministic, L2-normalized multi-topic Gaussian mixture corpus.

    All tenants share the same `n_topics` semantic centroids so HNSW neighborhoods
    genuinely reflect semantic similarity while interleaving multiple tenants in
    every topic cluster (realistic enterprise multi-tenant RAG geometry).
    """
    rng = np.random.default_rng(seed)

    # Unit-norm semantic topic centroids
    centroids = rng.standard_normal((n_topics, dim), dtype=np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    # Assign exact row counts per tenant
    tenant_ids_list: list[np.ndarray] = []
    assigned = 0
    for tid, pct in BENCHMARK_TENANTS:
        count = int(round(total_rows * pct / 100.0))
        tenant_ids_list.append(np.full(count, tid, dtype=np.int32))
        assigned += count

    remaining = total_rows - assigned
    if remaining < 0:
        raise ValueError(f"Assigned rows ({assigned}) exceed total_rows ({total_rows})")
    if remaining > 0:
        filler_tids = np.arange(101, 101 + FILLER_TENANT_COUNT, dtype=np.int32)
        reps, rem = divmod(remaining, FILLER_TENANT_COUNT)
        for idx, ftid in enumerate(filler_tids):
            c = reps + (1 if idx < rem else 0)
            if c > 0:
                tenant_ids_list.append(np.full(c, ftid, dtype=np.int32))

    tenant_ids = np.concatenate(tenant_ids_list)
    assert len(tenant_ids) == total_rows

    # Shuffle row order so tenants are physically interleaved across heap pages
    # (prevents artificial heap clustering bias during scans).
    perm = rng.permutation(total_rows)
    tenant_ids = tenant_ids[perm]

    # Assign topics uniformly across all documents
    topic_ids = rng.integers(0, n_topics, size=total_rows, dtype=np.int16)

    # Build L2-normalized embeddings around topic centroids
    embeddings = centroids[topic_ids] + rng.normal(
        0.0, noise_std, size=(total_rows, dim)
    ).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    doc_ids = np.arange(1, total_rows + 1, dtype=np.int64)
    return doc_ids, tenant_ids, topic_ids, embeddings, centroids


def generate_queries(
    centroids: np.ndarray,
    n_queries: int,
    noise_std: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate independent L2-normalized query vectors drawn from the same topic mixture."""
    rng = np.random.default_rng(seed)
    n_topics, dim = centroids.shape
    q_topics = rng.integers(0, n_topics, size=n_queries, dtype=np.int16)
    queries = centroids[q_topics] + rng.normal(
        0.0, noise_std, size=(n_queries, dim)
    ).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return queries, q_topics


def format_vec(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec.tolist()) + "]"


def build_copy_chunk(
    doc_ids: np.ndarray,
    tenant_ids: np.ndarray,
    topic_ids: np.ndarray,
    embeddings: np.ndarray,
) -> str:
    """Fast chunk formatter for PostgreSQL text COPY."""
    buf = io.StringIO()
    np.savetxt(buf, embeddings, fmt="%.6f", delimiter=",")
    vec_lines = buf.getvalue().splitlines()
    out = [
        f"{int(did)}\t{int(tid)}\t{int(top)}\t[{vline}]\n"
        for did, tid, top, vline in zip(doc_ids, tenant_ids, topic_ids, vec_lines)
    ]
    return "".join(out)


def setup_database(
    admin_dsn: str,
    dbname: str,
    dim: int,
    m: int,
    ef_construction: int,
    doc_ids: np.ndarray,
    tenant_ids: np.ndarray,
    topic_ids: np.ndarray,
    embeddings: np.ndarray,
) -> dict[str, Any]:
    """Create fresh database, schema, RLS policy, bulk-load vectors, and build HNSW index."""
    # Connect to postgres maintenance DB to recreate target DB cleanly
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT pg_terminate_backend(pid)
                FROM pg_stat_activity
                WHERE datname = %s AND pid <> pg_backend_pid()
                """,
                (dbname,),
            )
            cur.execute(f'DROP DATABASE IF EXISTS "{dbname}"')
            cur.execute(f'CREATE DATABASE "{dbname}"')

    db_dsn = replace_dbname(admin_dsn, dbname)
    schema_sql = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")
    if dim != 384:
        schema_sql = schema_sql.replace("vector(384)", f"vector({dim})")

    t_load_start = time.perf_counter()
    with psycopg.connect(db_dsn, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute(schema_sql)
        conn.commit()

        # Bulk load via COPY in 5,000-row chunks
        chunk_size = 5000
        total = len(doc_ids)
        with conn.cursor() as cur:
            with cur.copy(
                "COPY documents (id, tenant_id, topic_id, embedding) FROM STDIN"
            ) as copy:
                for start in range(0, total, chunk_size):
                    end = min(start + chunk_size, total)
                    payload = build_copy_chunk(
                        doc_ids[start:end],
                        tenant_ids[start:end],
                        topic_ids[start:end],
                        embeddings[start:end],
                    )
                    copy.write(payload)
        conn.commit()
    load_sec = time.perf_counter() - t_load_start

    # Build HNSW index
    t_idx_start = time.perf_counter()
    with psycopg.connect(db_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE INDEX idx_documents_embedding_hnsw
                ON documents
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = {m}, ef_construction = {ef_construction})
                """
            )
            cur.execute("VACUUM ANALYZE documents")

            cur.execute("SELECT version()")
            pg_version = cur.fetchone()[0]

            cur.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            )
            pgvector_version = cur.fetchone()[0]

            cur.execute(
                """
                SELECT
                    pg_size_pretty(pg_relation_size('documents')),
                    pg_size_pretty(pg_relation_size('idx_documents_embedding_hnsw')),
                    pg_relation_size('documents'),
                    pg_relation_size('idx_documents_embedding_hnsw')
                """
            )
            table_pretty, idx_pretty, table_bytes, idx_bytes = cur.fetchone()

            # Read key PostgreSQL + pgvector runtime settings
            cur.execute("SELECT '[1,2,3]'::vector")
            cur.execute(
                """
                SELECT name, setting, unit
                FROM pg_settings
                WHERE name IN (
                    'shared_buffers', 'work_mem', 'maintenance_work_mem',
                    'effective_cache_size', 'max_parallel_workers_per_gather',
                    'random_page_cost', 'jit',
                    'hnsw.ef_search', 'hnsw.iterative_scan',
                    'hnsw.max_scan_tuples', 'hnsw.scan_mem_multiplier'
                )
                ORDER BY name
                """
            )
            pg_settings = {
                name: (f"{setting} {unit}".strip() if unit else setting)
                for name, setting, unit in cur.fetchall()
            }
    idx_sec = time.perf_counter() - t_idx_start

    return {
        "pg_version": pg_version,
        "pgvector_version": pgvector_version,
        "copy_load_seconds": round(load_sec, 3),
        "hnsw_index_build_seconds": round(idx_sec, 3),
        "table_size_pretty": table_pretty,
        "hnsw_index_size_pretty": idx_pretty,
        "table_size_bytes": int(table_bytes),
        "hnsw_index_size_bytes": int(idx_bytes),
        "pg_settings_defaults": pg_settings,
    }


def replace_dbname(dsn: str, dbname: str) -> str:
    parts = dsn.split()
    out = []
    replaced = False
    for p in parts:
        if p.startswith("dbname="):
            out.append(f"dbname={dbname}")
            replaced = True
        else:
            out.append(p)
    if not replaced:
        out.append(f"dbname={dbname}")
    return " ".join(out)


def make_app_dsn(admin_dsn: str, dbname: str) -> str:
    parts = admin_dsn.split()
    out = []
    for p in parts:
        if p.startswith("dbname=") or p.startswith("user=") or p.startswith("password="):
            continue
        out.append(p)
    out.extend([f"dbname={dbname}", "user=app_user", "password=app_user_pass"])
    return " ".join(out)


def verify_rls_and_ground_truth(
    app_dsn: str,
    total_rows: int,
    doc_ids: np.ndarray,
    tenant_ids: np.ndarray,
    embeddings: np.ndarray,
    sample_query: np.ndarray,
    k: int,
) -> dict[str, Any]:
    """Assert that RLS is strictly enforced (fail-closed) and exact ground truth matches NumPy."""
    q_str = format_vec(sample_query)
    checks: dict[str, Any] = {}

    with psycopg.connect(app_dsn, autocommit=False, prepare_threshold=None) as conn:
        with conn.cursor() as cur:
            # 1. Confirm role has NOBYPASSRLS and NOSUPERUSER
            cur.execute(
                "SELECT current_user, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user"
            )
            role, is_super, bypass = cur.fetchone()
            assert role == "app_user" and not is_super and not bypass, (
                f"Expected non-superuser NOBYPASSRLS role, got {(role, is_super, bypass)}"
            )
            checks["role"] = role
            checks["rolsuper"] = is_super
            checks["rolbypassrls"] = bypass

            # 2. Fail-closed check: without app.tenant_id, 0 rows visible
            cur.execute("SELECT COUNT(*) FROM documents")
            unset_count = cur.fetchone()[0]
            assert unset_count == 0, f"RLS leak! Unset app.tenant_id saw {unset_count} rows"
            checks["unset_tenant_visible_rows"] = int(unset_count)
        conn.commit()

        # 3. Verify exact row counts and cross-tenant isolation for every benchmark tenant
        tenant_verified: dict[str, int] = {}
        for tid, pct in BENCHMARK_TENANTS:
            expected_count = int(round(total_rows * pct / 100.0))
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL app.tenant_id = '{tid}'")
                cur.execute("SELECT COUNT(*), COUNT(DISTINCT tenant_id), MIN(tenant_id) FROM documents")
                cnt, distinct_t, min_t = cur.fetchone()
                assert cnt == expected_count and distinct_t == 1 and min_t == tid, (
                    f"RLS count mismatch for tenant {tid}: got {(cnt, distinct_t, min_t)}"
                )
                tenant_verified[str(tid)] = int(cnt)
            conn.commit()
        checks["tenant_row_counts_verified"] = tenant_verified

        # 4. Cross-check Postgres exact Seq Scan top-k vs NumPy exact cosine distance top-k
        with conn.cursor() as cur:
            cur.execute("SET LOCAL app.tenant_id = '1'")
            cur.execute("SET LOCAL enable_indexscan = off")
            cur.execute("SET LOCAL enable_bitmapscan = off")
            cur.execute(
                f"""
                SELECT id, (embedding <=> %s::vector) AS dist
                FROM documents
                ORDER BY embedding <=> %s::vector
                LIMIT {k}
                """,
                (q_str, q_str),
            )
            pg_ids = [int(r[0]) for r in cur.fetchall()]
        conn.commit()

        mask = tenant_ids == 1
        t_embs = embeddings[mask]
        t_ids = doc_ids[mask]
        # Cosine distance = 1 - dot(a, b) for unit vectors
        dists = 1.0 - (t_embs @ sample_query)
        np_top_idx = np.argsort(dists)[:k]
        np_ids = [int(t_ids[i]) for i in np_top_idx]
        overlap = len(set(pg_ids) & set(np_ids))
        assert overlap == k, f"Ground-truth mismatch vs NumPy: overlap={overlap}/{k}, pg={pg_ids}, np={np_ids}"
        checks["numpy_ground_truth_exact_match"] = f"{overlap}/{k}"

        # 5. Verify planner chooses HNSW Index Scan with RLS Filter under app_user
        with conn.cursor() as cur:
            cur.execute("SET LOCAL app.tenant_id = '1'")
            cur.execute("SET LOCAL hnsw.ef_search = 40")
            cur.execute("SET LOCAL hnsw.iterative_scan = 'off'")
            cur.execute(
                f"""
                EXPLAIN (FORMAT TEXT)
                SELECT id, (embedding <=> %s::vector) AS dist
                FROM documents
                ORDER BY embedding <=> %s::vector
                LIMIT {k}
                """,
                (q_str, q_str),
            )
            plan_text = "\n".join(r[0] for r in cur.fetchall())
            assert "Index Scan using idx_documents_embedding_hnsw" in plan_text, (
                f"Expected HNSW Index Scan in plan, got:\n{plan_text}"
            )
            assert "current_setting('app.tenant_id'" in plan_text, (
                f"Expected RLS filter in plan, got:\n{plan_text}"
            )
            checks["rls_hnsw_index_scan_verified"] = True
        conn.commit()

    return checks


def abbreviate_vector_literal(plan_text: str, dim: int) -> str:
    """Abbreviate huge inline vector literals in EXPLAIN text for readability while preserving all plan metrics."""
    def _repl(match: re.Match[str]) -> str:
        vals = match.group(1).split(",")
        if len(vals) <= 6:
            return match.group(0)
        head = ",".join(vals[:3])
        tail = ",".join(vals[-2:])
        return f"'[{head},...,{tail} /* {len(vals)}d */]'::vector"

    return re.sub(r"'\[([0-9eE.,+\-]+)\]'::vector", _repl, plan_text)


def run_explain_analyze(
    conn: psycopg.Connection,
    tenant_id: int,
    q_str: str,
    k: int,
    mode: str,
    ef_search: int,
    dim: int,
    max_scan_tuples: int | None = None,
) -> dict[str, Any]:
    """Capture both human-readable TEXT and structured JSON EXPLAIN (ANALYZE, BUFFERS)."""
    sql_body = f"""
        SELECT id, (embedding <=> %s::vector) AS dist
        FROM documents
        ORDER BY embedding <=> %s::vector
        LIMIT {k}
    """

    def apply_gucs(cur: psycopg.Cursor) -> None:
        cur.execute(f"SET LOCAL app.tenant_id = '{tenant_id}'")
        if mode == "exact_seqscan":
            cur.execute("SET LOCAL enable_indexscan = off")
            cur.execute("SET LOCAL enable_bitmapscan = off")
        else:
            cur.execute("SET LOCAL enable_indexscan = on")
            cur.execute(f"SET LOCAL hnsw.ef_search = {ef_search}")
            cur.execute(f"SET LOCAL hnsw.iterative_scan = '{mode}'")
            if max_scan_tuples is not None:
                cur.execute(f"SET LOCAL hnsw.max_scan_tuples = {max_scan_tuples}")

    with conn.cursor() as cur:
        apply_gucs(cur)
        cur.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT TEXT) " + sql_body, (q_str, q_str))
        text_plan = "\n".join(r[0] for r in cur.fetchall())
    conn.commit()

    with conn.cursor() as cur:
        apply_gucs(cur)
        cur.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + sql_body, (q_str, q_str))
        json_plan = cur.fetchone()[0][0]
    conn.commit()

    plan_node = json_plan["Plan"]

    def sum_buffers(node: dict[str, Any]) -> tuple[int, int, int]:
        sh = int(node.get("Shared Hit Blocks", 0))
        sr = int(node.get("Shared Read Blocks", 0))
        rf = int(node.get("Rows Removed by Filter", 0))
        for child in node.get("Plans", []):
            ch, cr, cf = sum_buffers(child)
            sh += ch
            sr += cr
            rf += cf
        return sh, sr, rf

    shared_hit, shared_read, rows_removed = sum_buffers(plan_node)
    return {
        "text": abbreviate_vector_literal(text_plan, dim),
        "planning_time_ms": round(float(json_plan.get("Planning Time", 0.0)), 3),
        "execution_time_ms": round(float(json_plan.get("Execution Time", 0.0)), 3),
        "actual_rows": int(plan_node.get("Actual Rows", 0)),
        "shared_hit_blocks": shared_hit,
        "shared_read_blocks": shared_read,
        "rows_removed_by_filter": rows_removed,
    }


def benchmark_mode(
    app_dsn: str,
    tenant_id: int,
    query_strs: list[str],
    warmup_strs: list[str],
    k: int,
    dim: int,
    mode: str,
    ef_search: int,
    ground_truth_sets: list[set[int]] | None,
    max_scan_tuples: int | None = None,
) -> tuple[dict[str, Any], list[list[int]]]:
    """Run warmup + timed queries for a single (tenant, mode, ef_search) configuration.

    Uses a dedicated connection with prepare_threshold=None to guarantee zero
    prepared-statement generic-plan leakage across planner/GUC modes.
    """
    sql = f"""
        SELECT id, (embedding <=> %s::vector) AS dist
        FROM documents
        ORDER BY embedding <=> %s::vector
        LIMIT {k}
    """

    with psycopg.connect(app_dsn, autocommit=False, prepare_threshold=None) as conn:
        def execute_one(q_str: str) -> tuple[list[tuple[int, float]], float]:
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL app.tenant_id = '{tenant_id}'")
                if mode == "exact_seqscan":
                    cur.execute("SET LOCAL enable_indexscan = off")
                    cur.execute("SET LOCAL enable_bitmapscan = off")
                else:
                    cur.execute("SET LOCAL enable_indexscan = on")
                    cur.execute(f"SET LOCAL hnsw.ef_search = {ef_search}")
                    cur.execute(f"SET LOCAL hnsw.iterative_scan = '{mode}'")
                    if max_scan_tuples is not None:
                        cur.execute(f"SET LOCAL hnsw.max_scan_tuples = {max_scan_tuples}")

                t0 = time.perf_counter()
                cur.execute(sql, (q_str, q_str))
                rows = cur.fetchall()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
            conn.commit()
            return [(int(r[0]), float(r[1])) for r in rows], elapsed_ms

        # Warmup
        for q_str in warmup_strs:
            execute_one(q_str)

        latencies_ms: list[float] = []
        recalls: list[float] = []
        returned_counts: list[int] = []
        order_inversions = 0
        returned_id_lists: list[list[int]] = []

        for idx, q_str in enumerate(query_strs):
            rows, elapsed_ms = execute_one(q_str)
            latencies_ms.append(elapsed_ms)
            ids = [r[0] for r in rows]
            dists = [r[1] for r in rows]
            returned_id_lists.append(ids)
            returned_counts.append(len(ids))

            # Check strict ascending distance monotonicity (with 1e-7 float tolerance)
            if any(dists[i] > dists[i + 1] + 1e-7 for i in range(len(dists) - 1)):
                order_inversions += 1

            if ground_truth_sets is not None:
                gt = ground_truth_sets[idx]
                recalls.append(len(set(ids) & gt) / float(k))

        lat_arr = np.array(latencies_ms, dtype=np.float64)
        ret_arr = np.array(returned_counts, dtype=np.float64)

        summary: dict[str, Any] = {
            "n_queries": len(query_strs),
            "ef_search": ef_search if mode != "exact_seqscan" else None,
            "max_scan_tuples": max_scan_tuples,
            "latency_ms": {
                "mean": round(float(np.mean(lat_arr)), 3),
                "p50": round(float(np.percentile(lat_arr, 50)), 3),
                "p95": round(float(np.percentile(lat_arr, 95)), 3),
                "p99": round(float(np.percentile(lat_arr, 99)), 3),
                "min": round(float(np.min(lat_arr)), 3),
                "max": round(float(np.max(lat_arr)), 3),
            },
            "avg_returned_rows": round(float(np.mean(ret_arr)), 3),
            "min_returned_rows": int(np.min(ret_arr)),
            "starved_query_rate": round(float(np.mean(ret_arr < k)), 4),
            "zero_result_rate": round(float(np.mean(ret_arr == 0)), 4),
            "order_inversion_rate": round(order_inversions / float(len(query_strs)), 4),
        }

        if recalls:
            rec_arr = np.array(recalls, dtype=np.float64)
            summary["recall_at_k"] = {
                "mean": round(float(np.mean(rec_arr)), 4),
                "p10": round(float(np.percentile(rec_arr, 10)), 4),
                "p50": round(float(np.percentile(rec_arr, 50)), 4),
                "min": round(float(np.min(rec_arr)), 4),
                "max": round(float(np.max(rec_arr)), 4),
            }
        else:
            summary["recall_at_k"] = {
                "mean": 1.0,
                "p10": 1.0,
                "p50": 1.0,
                "min": 1.0,
                "max": 1.0,
            }

        # Capture real EXPLAIN (ANALYZE, BUFFERS) on representative query #0
        summary["explain_sample"] = run_explain_analyze(
            conn, tenant_id, query_strs[0], k, mode, ef_search, dim, max_scan_tuples
        )

    return summary, returned_id_lists


def benchmark_relaxed_cte_rerank(
    app_dsn: str,
    tenant_id: int,
    query_strs: list[str],
    warmup_strs: list[str],
    k: int,
    ef_search: int,
    ground_truth_sets: list[set[int]],
    oversample_limit: int = 20,
) -> dict[str, Any]:
    """Measure the production pattern: relaxed_order inside a MATERIALIZED CTE + outer re-sort.

    Note: In PostgreSQL 17+, aliasing `(embedding <=> $1) AS dist` inside the CTE lets the
    planner propagate pathkeys through `MATERIALIZED` and elide the outer Sort. Computing the
    distance outside the CTE forces a genuine top-N quicksort over all oversampled candidates.
    """
    sql = f"""
        WITH candidates AS MATERIALIZED (
            SELECT id, embedding
            FROM documents
            ORDER BY embedding <=> %s::vector
            LIMIT {oversample_limit}
        )
        SELECT id, (embedding <=> %s::vector) AS dist
        FROM candidates
        ORDER BY dist
        LIMIT {k}
    """

    with psycopg.connect(app_dsn, autocommit=False, prepare_threshold=None) as conn:
        def execute_one(q_str: str) -> tuple[list[tuple[int, float]], float]:
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL app.tenant_id = '{tenant_id}'")
                cur.execute(f"SET LOCAL hnsw.ef_search = {ef_search}")
                cur.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
                t0 = time.perf_counter()
                cur.execute(sql, (q_str, q_str))
                rows = cur.fetchall()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
            conn.commit()
            return [(int(r[0]), float(r[1])) for r in rows], elapsed_ms

        for q_str in warmup_strs:
            execute_one(q_str)

        latencies_ms: list[float] = []
        recalls: list[float] = []
        inversions = 0
        for idx, q_str in enumerate(query_strs):
            rows, elapsed_ms = execute_one(q_str)
            latencies_ms.append(elapsed_ms)
            ids = [r[0] for r in rows]
            dists = [r[1] for r in rows]
            if any(dists[i] > dists[i + 1] + 1e-7 for i in range(len(dists) - 1)):
                inversions += 1
            recalls.append(len(set(ids) & ground_truth_sets[idx]) / float(k))

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    rec_arr = np.array(recalls, dtype=np.float64)
    return {
        "oversample_limit": oversample_limit,
        "recall_at_k_mean": round(float(np.mean(rec_arr)), 4),
        "order_inversion_rate": round(inversions / float(len(query_strs)), 4),
        "latency_ms": {
            "mean": round(float(np.mean(lat_arr)), 3),
            "p50": round(float(np.percentile(lat_arr, 50)), 3),
            "p95": round(float(np.percentile(lat_arr, 95)), 3),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean-room PostgreSQL RLS + pgvector 0.8+ HNSW iterative_scan benchmark"
    )
    parser.add_argument(
        "--admin-dsn",
        default="host=127.0.0.1 port=55432 dbname=postgres user=postgres",
        help="Superuser DSN used to create database, schema, RLS policy, and HNSW index",
    )
    parser.add_argument("--dbname", default="pgvec_rls_bench")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--topics", type=int, default=32)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=64)
    parser.add_argument("--ef-search", type=int, default=40)
    parser.add_argument("--high-ef-search", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="BENCHMARK_RESULTS.json")
    parser.add_argument("--explain-output", default="docs/EXPLAIN_PLANS.txt")
    args = parser.parse_args()

    print(
        f"[1/5] Generating synthetic multi-tenant corpus: "
        f"{args.rows:,} rows x {args.dim}d across {args.topics} semantic topics "
        f"(69 tenants, skewed 0.5%..50%)..."
    )
    doc_ids, tenant_ids, topic_ids, embeddings, centroids = generate_corpus(
        total_rows=args.rows,
        dim=args.dim,
        n_topics=args.topics,
        noise_std=args.noise_std,
        seed=args.seed,
    )
    queries, _ = generate_queries(
        centroids=centroids,
        n_queries=args.queries + args.warmup,
        noise_std=args.noise_std,
        seed=args.seed + 1000,
    )
    warmup_strs = [format_vec(queries[i]) for i in range(args.warmup)]
    query_strs = [format_vec(queries[i]) for i in range(args.warmup, args.warmup + args.queries)]

    print(
        f"[2/5] Initializing PostgreSQL DB '{args.dbname}', enabling RLS, bulk-loading, "
        f"and building HNSW (m={args.m}, ef_construction={args.ef_construction})..."
    )
    db_meta = setup_database(
        admin_dsn=args.admin_dsn,
        dbname=args.dbname,
        dim=args.dim,
        m=args.m,
        ef_construction=args.ef_construction,
        doc_ids=doc_ids,
        tenant_ids=tenant_ids,
        topic_ids=topic_ids,
        embeddings=embeddings,
    )
    print(
        f"      PostgreSQL: {db_meta['pg_version'].split(',')[0]} | "
        f"pgvector: {db_meta['pgvector_version']} | "
        f"COPY: {db_meta['copy_load_seconds']}s | "
        f"HNSW build: {db_meta['hnsw_index_build_seconds']}s | "
        f"table: {db_meta['table_size_pretty']} | index: {db_meta['hnsw_index_size_pretty']}"
    )

    app_dsn = make_app_dsn(args.admin_dsn, args.dbname)
    print("[3/5] Running fail-closed RLS & NumPy ground-truth verification assertions...")
    rls_checks = verify_rls_and_ground_truth(
        app_dsn=app_dsn,
        total_rows=args.rows,
        doc_ids=doc_ids,
        tenant_ids=tenant_ids,
        embeddings=embeddings,
        sample_query=queries[args.warmup],
        k=args.k,
    )
    print(
        f"      Verified: role={rls_checks['role']} (bypassrls={rls_checks['rolbypassrls']}), "
        f"unset_rows={rls_checks['unset_tenant_visible_rows']}, "
        f"numpy_gt_match={rls_checks['numpy_ground_truth_exact_match']}, "
        f"rls_hnsw_plan={rls_checks['rls_hnsw_index_scan_verified']}"
    )

    print(
        f"[4/5] Executing benchmark ({args.queries} queries + {args.warmup} warmup per bucket/mode)..."
    )
    buckets_results: list[dict[str, Any]] = []
    explain_lines: list[str] = [
        f"# Real PostgreSQL EXPLAIN (ANALYZE, BUFFERS) Plans",
        f"# PostgreSQL: {db_meta['pg_version']}",
        f"# pgvector:   {db_meta['pgvector_version']}",
        f"# Corpus:     {args.rows:,} rows x {args.dim}d (vector_cosine_ops, HNSW m={args.m}, ef_construction={args.ef_construction})",
        f"# RLS Policy: tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::integer (role: app_user, NOBYPASSRLS)",
        "",
    ]

    mode_specs = [
        ("off_ef40", "off", args.ef_search),
        ("off_ef200", "off", args.high_ef_search),
        ("relaxed_order", "relaxed_order", args.ef_search),
        ("strict_order", "strict_order", args.ef_search),
    ]

    for tid, pct in BENCHMARK_TENANTS:
        tenant_rows = int(round(args.rows * pct / 100.0))
        print(f"\n  --- Tenant {tid} | selectivity = {pct:.1f}% ({tenant_rows:,} rows) ---")

        # Ground truth via exact Seq Scan (enable_indexscan=off, enable_bitmapscan=off)
        gt_summary, gt_id_lists = benchmark_mode(
            app_dsn=app_dsn,
            tenant_id=tid,
            query_strs=query_strs,
            warmup_strs=warmup_strs,
            k=args.k,
            dim=args.dim,
            mode="exact_seqscan",
            ef_search=args.ef_search,
            ground_truth_sets=None,
        )
        gt_sets = [set(ids) for ids in gt_id_lists]
        print(
            f"    {'exact_seqscan':<16} | Recall@{args.k}: 1.0000 | "
            f"Rows: {gt_summary['avg_returned_rows']:5.2f} | "
            f"P50: {gt_summary['latency_ms']['p50']:7.2f} ms | "
            f"P95: {gt_summary['latency_ms']['p95']:7.2f} ms"
        )

        modes_out: dict[str, Any] = {"exact_seqscan": gt_summary}

        for label, mode_val, ef_val in mode_specs:
            res, _ = benchmark_mode(
                app_dsn=app_dsn,
                tenant_id=tid,
                query_strs=query_strs,
                warmup_strs=warmup_strs,
                k=args.k,
                dim=args.dim,
                mode=mode_val,
                ef_search=ef_val,
                ground_truth_sets=gt_sets,
            )
            modes_out[label] = res
            print(
                f"    {label:<16} | Recall@{args.k}: {res['recall_at_k']['mean']:.4f} | "
                f"Rows: {res['avg_returned_rows']:5.2f} | "
                f"Starved: {res['starved_query_rate']*100:5.1f}% | "
                f"Inv: {res['order_inversion_rate']*100:5.1f}% | "
                f"P50: {res['latency_ms']['p50']:7.2f} ms | "
                f"P95: {res['latency_ms']['p95']:7.2f} ms"
            )

        # Also test the relaxed_order + MATERIALIZED CTE re-rank pattern
        cte_res = benchmark_relaxed_cte_rerank(
            app_dsn=app_dsn,
            tenant_id=tid,
            query_strs=query_strs,
            warmup_strs=warmup_strs,
            k=args.k,
            ef_search=args.ef_search,
            ground_truth_sets=gt_sets,
            oversample_limit=20,
        )
        modes_out["relaxed_cte_rerank_20"] = cte_res
        print(
            f"    {'relaxed_cte_20':<16} | Recall@{args.k}: {cte_res['recall_at_k_mean']:.4f} | "
            f"Inv: {cte_res['order_inversion_rate']*100:5.1f}% | "
            f"P50: {cte_res['latency_ms']['p50']:7.2f} ms | "
            f"P95: {cte_res['latency_ms']['p95']:7.2f} ms"
        )

        buckets_results.append(
            {
                "tenant_id": tid,
                "selectivity_pct": pct,
                "tenant_rows": tenant_rows,
                "expected_candidates_ef40": round(args.ef_search * pct / 100.0, 2),
                "modes": modes_out,
            }
        )

        # Append EXPLAIN plans for all buckets
        explain_lines.append("=" * 88)
        explain_lines.append(
            f"TENANT {tid} | SELECTIVITY = {pct:.1f}% ({tenant_rows:,} / {args.rows:,} rows)"
        )
        explain_lines.append("=" * 88)
        for key in ["off_ef40", "off_ef200", "relaxed_order", "strict_order", "exact_seqscan"]:
            ex = modes_out[key]["explain_sample"]
            explain_lines.append(f"\n--- MODE: {key} ---")
            explain_lines.append(ex["text"])
        explain_lines.append("")

    # Serialize full JSON results (keeping explain text in EXPLAIN_PLANS.txt + compact stats in JSON)
    output_payload = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "host_platform": platform.platform(),
            "python_version": platform.python_version(),
            "psycopg_version": psycopg.__version__,
            "numpy_version": np.__version__,
            "config": {
                "total_rows": args.rows,
                "dimensions": args.dim,
                "n_topics": args.topics,
                "noise_std": args.noise_std,
                "n_tenants_total": len(BENCHMARK_TENANTS) + FILLER_TENANT_COUNT,
                "benchmark_selectivities_pct": [p for _, p in BENCHMARK_TENANTS],
                "k": args.k,
                "queries_per_bucket": args.queries,
                "warmup_per_bucket": args.warmup,
                "hnsw_m": args.m,
                "hnsw_ef_construction": args.ef_construction,
                "hnsw_ef_search_default": args.ef_search,
                "hnsw_ef_search_high": args.high_ef_search,
                "seed": args.seed,
            },
            "database": db_meta,
            "rls_verification": rls_checks,
        },
        "results": buckets_results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")

    explain_path = Path(args.explain_output)
    explain_path.parent.mkdir(parents=True, exist_ok=True)
    explain_path.write_text("\n".join(explain_lines), encoding="utf-8")

    print(f"\n[5/5] Saved real benchmark results to {out_path} and EXPLAIN plans to {explain_path}.")


if __name__ == "__main__":
    main()
