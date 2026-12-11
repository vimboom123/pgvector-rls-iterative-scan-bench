# pgvector RLS `iterative_scan` Benchmark

Clean-room, reproducible PostgreSQL **Row-Level Security (RLS)** + `pgvector` (`>= 0.8` / `1.0`) HNSW benchmark measuring post-filtering `ef_search` candidate exhaustion and `hnsw.iterative_scan` recovery across skewed multi-tenant selectivity (`0.5%` to `50%`).

![PostgreSQL RLS + pgvector HNSW iterative_scan Recall@10 vs Latency](docs/rls_recall_latency.svg)

---

## Why This Benchmark Exists

In multi-tenant SaaS / enterprise RAG systems backed by PostgreSQL + `pgvector`, tenant isolation is commonly enforced at the database layer with **Row-Level Security (RLS)** over a single shared HNSW index:

```sql
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;

CREATE POLICY tenant_isolation ON documents
    FOR SELECT TO app_user
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::integer);
```

Because RLS injects `tenant_id = ...` as a **post-filter** on the HNSW `Index Scan`, non-iterative HNSW (`hnsw.iterative_scan = off`, the default across pgvector `0.8.x`) traverses the graph **once**, pulls at most `hnsw.ef_search` candidates (default `40`) across *all* tenants, and discards every row belonging to other tenants.

For a tenant holding fraction $s$ of the corpus, expected surviving rows are:

$$\mathbb{E}[\text{rows returned}] \approx s \times \text{hnsw.ef\_search}$$

At `0.5%` tenant selectivity and `ef_search = 40`, $\mathbb{E}[\text{rows}] = 0.20$. Queries silently return **0 or 1 rows instead of 10** (`100%` starved), collapsing Recall@10 to **1.9%**.

`pgvector 0.8.0` introduced `hnsw.iterative_scan` (`relaxed_order` and `strict_order`), which dynamically resumes HNSW traversal in batches whenever post-filtering depletes candidates, up to `hnsw.max_scan_tuples` (default `20000`). *(Note: In `pgvector 1.0.0`, measured here on PostgreSQL 17.12, the default GUC flipped from `off` to `strict_order` specifically to prevent this failure mode; all three modes remain explicitly selectable via `SET LOCAL hnsw.iterative_scan`.)*

---

## Measured Results (100,000 × 384d, Real PostgreSQL 17.12 + pgvector 1.0.0)

All numbers below come directly from [`BENCHMARK_RESULTS.json`](BENCHMARK_RESULTS.json) executed live against PostgreSQL 17.12 (`app_user` with `NOSUPERUSER NOBYPASSRLS`, fail-closed RLS verified, exact ground truth cross-checked 10/10 against NumPy cosine distance).

### Recall@10, Result Starvation & Latency (P50 / P95)

| Selectivity (Rows) | Mode | Recall@10 | Avg Rows (/10) | Starved (<10) | Order Inv. | P50 (ms) | P95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| **0.5%** (500) | `iterative_scan = off` (`ef=40`) | **1.9%** | 0.19 | 100.0% | 0.0% | 1.84 | 2.16 |
| | `iterative_scan = off` (`ef=200`) | **9.8%** | 1.03 | 100.0% | 0.0% | 3.81 | 4.91 |
| | `relaxed_order` (`ef=40`) | **97.3%** | 10.00 | 0.0% | 9.0% | 9.73 | 13.41 |
| | `strict_order` (`ef=40`) | **92.8%** | 10.00 | 0.0% | 0.0% | 10.31 | 15.96 |
| | `relaxed_order` + CTE re-rank (20) | **98.9%** | 10.00 | 0.0% | 0.0% | 22.68 | 43.84 |
| | `exact_seqscan` (ground truth) | 100.0% | 10.00 | 0.0% | 0.0% | 11.51 | 12.83 |
| **1.0%** (1,000) | `iterative_scan = off` (`ef=40`) | **2.7%** | 0.27 | 100.0% | 0.0% | 2.14 | 2.80 |
| | `iterative_scan = off` (`ef=200`) | **14.9%** | 1.52 | 100.0% | 0.0% | 3.52 | 4.35 |
| | `relaxed_order` (`ef=40`) | **96.4%** | 10.00 | 0.0% | 25.0% | 8.81 | 12.11 |
| | `strict_order` (`ef=40`) | **90.3%** | 10.00 | 0.0% | 0.0% | 7.57 | 15.11 |
| | `relaxed_order` + CTE re-rank (20) | **97.2%** | 10.00 | 0.0% | 0.0% | 11.66 | 14.81 |
| | `exact_seqscan` (ground truth) | 100.0% | 10.00 | 0.0% | 0.0% | 11.21 | 12.66 |
| **2.0%** (2,000) | `iterative_scan = off` (`ef=40`) | **7.8%** | 0.78 | 100.0% | 0.0% | 1.78 | 2.45 |
| | `iterative_scan = off` (`ef=200`) | **39.1%** | 3.96 | 98.0% | 0.0% | 3.30 | 3.94 |
| | `relaxed_order` (`ef=40`) | **96.8%** | 10.00 | 0.0% | 35.0% | 6.31 | 8.85 |
| | `strict_order` (`ef=40`) | **88.0%** | 10.00 | 0.0% | 0.0% | 5.95 | 8.54 |
| | `relaxed_order` + CTE re-rank (20) | **98.3%** | 10.00 | 0.0% | 0.0% | 7.89 | 10.08 |
| | `exact_seqscan` (ground truth) | 100.0% | 10.00 | 0.0% | 0.0% | 11.45 | 13.65 |
| **5.0%** (5,000) | `iterative_scan = off` (`ef=40`) | **18.4%** | 1.95 | 100.0% | 0.0% | 2.44 | 3.01 |
| | `iterative_scan = off` (`ef=200`) | **81.4%** | 8.58 | 52.0% | 0.0% | 3.23 | 3.87 |
| | `relaxed_order` (`ef=40`) | **92.4%** | 10.00 | 0.0% | 55.0% | 3.63 | 4.69 |
| | `strict_order` (`ef=40`) | **80.3%** | 10.00 | 0.0% | 0.0% | 4.28 | 5.57 |
| | `relaxed_order` + CTE re-rank (20) | **96.2%** | 10.00 | 0.0% | 0.0% | 4.49 | 5.32 |
| | `exact_seqscan` (ground truth) | 100.0% | 10.00 | 0.0% | 0.0% | 14.26 | 22.16 |
| **10.0%** (10,000) | `iterative_scan = off` (`ef=40`) | **38.9%** | 3.96 | 100.0% | 0.0% | 1.42 | 1.76 |
| | `iterative_scan = off` (`ef=200`) | **94.0%** | 10.00 | 0.0% | 0.0% | 3.92 | 5.41 |
| | `relaxed_order` (`ef=40`) | **89.4%** | 10.00 | 0.0% | 67.0% | 3.41 | 4.56 |
| | `strict_order` (`ef=40`) | **75.9%** | 10.00 | 0.0% | 0.0% | 2.83 | 4.70 |
| | `relaxed_order` + CTE re-rank (20) | **94.5%** | 10.00 | 0.0% | 0.0% | 3.17 | 3.62 |
| | `exact_seqscan` (ground truth) | 100.0% | 10.00 | 0.0% | 0.0% | 12.50 | 14.11 |
| **50.0%** (50,000) | `iterative_scan = off` (`ef=40`) | **72.9%** | 10.00 | 0.0% | 0.0% | 1.52 | 1.92 |
| | `iterative_scan = off` (`ef=200`) | **94.4%** | 10.00 | 0.0% | 0.0% | 3.39 | 4.08 |
| | `relaxed_order` (`ef=40`) | **72.9%** | 10.00 | 0.0% | 0.0% | 1.57 | 2.18 |
| | `strict_order` (`ef=40`) | **72.9%** | 10.00 | 0.0% | 0.0% | 1.37 | 1.59 |
| | `relaxed_order` + CTE re-rank (20) | **79.7%** | 10.00 | 0.0% | 0.0% | 1.88 | 2.65 |
| | `exact_seqscan` (ground truth) | 100.0% | 10.00 | 0.0% | 0.0% | 16.57 | 23.83 |

---

## Real `EXPLAIN (ANALYZE, BUFFERS)` Proof

Full plans for all six selectivity buckets are saved in [`docs/EXPLAIN_PLANS.txt`](docs/EXPLAIN_PLANS.txt). Below are verbatim excerpts for **Tenant 1 (`0.5%`, 500 rows)** on the same query vector:

### 1. `hnsw.iterative_scan = off` (`ef_search = 40`) — 40 Candidates Exhausted, **0 Rows Returned**

```text
Limit  (cost=194.21..1315.08 rows=10 width=24) (actual time=1.082..1.083 rows=0 loops=1)
  Buffers: shared hit=1038
  ->  Index Scan using idx_documents_embedding_hnsw on documents  (cost=194.21..52538.64 rows=467 width=24) (actual time=1.081..1.081 rows=0 loops=1)
        Order By: (embedding <=> '[0.002994,-0.00997,0.020803,...,0.013238,0.06305 /* 384d */]'::vector)
        Filter: (tenant_id = (NULLIF(current_setting('app.tenant_id'::text, true), ''::text))::integer)
        Rows Removed by Filter: 40
        Buffers: shared hit=1038
Planning Time: 0.087 ms
Execution Time: 1.098 ms
```

### 2. `hnsw.iterative_scan = relaxed_order` (`ef_search = 40`) — Iteratively Scans 1,656 Candidates, **10 Rows Returned**

```text
Limit  (cost=194.21..1315.08 rows=10 width=24) (actual time=2.479..9.187 rows=10 loops=1)
  Buffers: shared hit=6719
  ->  Index Scan using idx_documents_embedding_hnsw on documents  (cost=194.21..52538.64 rows=467 width=24) (actual time=2.476..9.181 rows=10 loops=1)
        Order By: (embedding <=> '[0.002994,-0.00997,0.020803,...,0.013238,0.06305 /* 384d */]'::vector)
        Filter: (tenant_id = (NULLIF(current_setting('app.tenant_id'::text, true), ''::text))::integer)
        Rows Removed by Filter: 1646
        Buffers: shared hit=6719
Planning Time: 0.072 ms
Execution Time: 9.208 ms
```

### 3. `hnsw.iterative_scan = strict_order` (`ef_search = 40`) — Monotonic Distance Order, **10 Rows Returned**

```text
Limit  (cost=194.21..1315.08 rows=10 width=24) (actual time=2.064..7.697 rows=10 loops=1)
  Buffers: shared hit=6675
  ->  Index Scan using idx_documents_embedding_hnsw on documents  (cost=194.21..52538.64 rows=467 width=24) (actual time=2.063..7.693 rows=10 loops=1)
        Order By: (embedding <=> '[0.002994,-0.00997,0.020803,...,0.013238,0.06305 /* 384d */]'::vector)
        Filter: (tenant_id = (NULLIF(current_setting('app.tenant_id'::text, true), ''::text))::integer)
        Rows Removed by Filter: 1602
        Buffers: shared hit=6675
Planning Time: 0.061 ms
Execution Time: 7.713 ms
```

### 4. High-Selectivity Zero-Overhead Proof (`50.0%` Tenant)

At `50.0%` selectivity (Tenant 6), the initial `ef_search = 40` pass already produces 10 matching rows (`Rows Removed by Filter: 20`). Consequently, `off (ef=40)`, `relaxed_order`, and `strict_order` all touch **identically `1,028` shared buffers** (`~1.4–1.6 ms` P50, **~10× faster than `exact_seqscan`** at `20,143` buffers / `16.57 ms` P50). In contrast, statically raising `ef_search = 200` forces **`2,526` buffers (`2.46×` more)** on every 50%-tenant query while still leaving `0.5%` tenants `100%` starved.

---

## Key Engineering Takeaways

1. **Static `ef_search` tuning cannot solve skewed multi-tenant RLS.**
   Increasing `hnsw.ef_search` by 5× (40 → 200) still yields only `1.03 / 10` rows (`9.8%` Recall@10) at `0.5%` selectivity and `8.58 / 10` rows (`52%` starved) at `5%`, while permanently penalizing high-selectivity tenants by ~2.2× latency. `hnsw.iterative_scan` adapts automatically per query: zero overhead when selectivity is high, deep expansion only when RLS rejects candidates.

2. **`relaxed_order` beats `strict_order` on Recall@10 at low-to-medium selectivity, at the cost of distance monotonicity.**
   At `0.5%–10%` selectivity, `relaxed_order` reaches **89.4%–97.3% Recall@10** vs. **75.9%–92.8%** for `strict_order`. Because `strict_order` must preserve strict ascending cosine distance across iterative batches, it discards newly discovered neighbors whose distance is smaller than a tuple already yielded to PostgreSQL (`0.0%` inversions). `relaxed_order` emits those closer neighbors as soon as found (`9%–67%` queries show non-monotonic distance order).

3. **PostgreSQL 17+ CTE PathKey Gotcha when Re-Sorting `relaxed_order`:**
   If you combine `relaxed_order` with an oversampled `MATERIALIZED` CTE to restore exact ascending order, **do not alias `(embedding <=> $1) AS dist` inside the CTE and `ORDER BY dist` outside**: PostgreSQL 17 propagates the inner `ORDER BY` pathkey through `AS MATERIALIZED` and **elides the outer `Sort`**, silently preserving distance inversions! Instead, project `embedding` out of the CTE and compute the sort expression outside:
   ```sql
   WITH candidates AS MATERIALIZED (
       SELECT id, embedding
       FROM documents
       ORDER BY embedding <=> $1
       LIMIT 20
   )
   SELECT id, (embedding <=> $1) AS dist
   FROM candidates
   ORDER BY dist
   LIMIT 10;
   ```
   Verified with `EXPLAIN (ANALYZE)`: this forces `Sort Method: quicksort` over all 20 candidates, delivering **0.0% order inversions** and **94.5%–98.9% Recall@10** across `0.5%–10%` selectivity.

4. **Always test RLS with `NOBYPASSRLS` and watch `psycopg3` prepared-statement caching across planner modes.**
   - Superusers and `BYPASSRLS` roles silently ignore RLS policies even with `FORCE ROW LEVEL SECURITY`. Always connect as a restricted application role (`NOSUPERUSER NOBYPASSRLS`) and verify fail-closed behavior (`0` rows when `app.tenant_id` is unset).
   - `psycopg3` auto-prepares statements after 5 executions (`prepare_threshold=5`). Benchmarks that toggle `enable_indexscan` on a shared connection without isolating sessions or disabling auto-prepare (`prepare_threshold=None`) can inadvertently reuse a cached `Parallel Seq Scan` generic plan across HNSW runs.

5. **Know the crossover to tenant partitioning / partial indexes.**
   On this 100k × 384d corpus, `relaxed_order` beats `Parallel Seq Scan` (`exact_seqscan`) from `50%` all the way down to `0.5%` selectivity (`9.73 ms` vs `11.51 ms` P50). For extreme long-tail tenants (`< 0.1%` selectivity on multi-million-row tables) where iterative scan hits `hnsw.max_scan_tuples`, combine `hnsw.iterative_scan` with `LIST`/`HASH` partitioning by `tenant_id` or a B-tree index on `tenant_id` for ultra-small tenants.

---

## Benchmark Environment & Methodology

| Parameter | Value |
|---|---|
| **PostgreSQL** | `17.12` (`Ubuntu 17.12-1.pgdg22.04+1`, x86_64) |
| **pgvector** | `1.0.0` (testing `hnsw.iterative_scan` engine introduced in `0.8.0`) |
| **Host Hardware** | Intel Core i9-13980HX (32 logical CPUs), 15 GiB RAM (WSL2 Ubuntu 22.04) |
| **Postgres Config** | `shared_buffers=2GB`, `effective_cache_size=8GB`, `maintenance_work_mem=2GB`, `work_mem=64MB`, `random_page_cost=1.1`, `jit=off` |
| **Synthetic Corpus** | `100,000` L2-normalized `384d` vectors across `32` shared semantic Gaussian-mixture topics (`noise_std=0.05`, `seed=42`, zero proprietary data) |
| **Tenant Skew** | `69` tenants total: benchmark targets `0.5%`, `1.0%`, `2.0%`, `5.0%`, `10.0%`, `50.0%` + 63 filler tenants (`0.5%` each), rows randomly shuffled across heap pages |
| **HNSW Index** | `vector_cosine_ops`, `m = 16`, `ef_construction = 64` (build time `8.64s`, table `157 MB`, index `195 MB`) |
| **Query Workload** | `10` warmup + `100` timed independent topic-mixture queries per `(tenant, mode)`, `k = 10`, isolated transactions (`SET LOCAL app.tenant_id`), `prepare_threshold=None` |

---

## Reproduce Locally

```bash
# 1. Start PostgreSQL 17 + pgvector (>= 0.8) via Docker Compose
docker compose up -d

# 2. Install minimal Python client dependencies (psycopg3 + numpy)
pip install -r requirements.txt

# 3. Run the full clean-room benchmark (writes BENCHMARK_RESULTS.json + docs/EXPLAIN_PLANS.txt)
python bench.py \
  --admin-dsn "host=127.0.0.1 port=55432 dbname=postgres user=postgres password=bench_password"

# 4. Regenerate the SVG chart directly from BENCHMARK_RESULTS.json (stdlib only)
python plot_results.py
```

---

## Repository Layout

- [`schema.sql`](schema.sql) — Fail-closed PostgreSQL RLS policy + `app_user` (`NOBYPASSRLS`) role + `documents` table
- [`bench.py`](bench.py) — Deterministic corpus generator, RLS/ground-truth verification assertions, multi-mode benchmark runner, and `EXPLAIN (ANALYZE, BUFFERS)` collector
- [`plot_results.py`](plot_results.py) — Zero-dependency SVG chart generator from `BENCHMARK_RESULTS.json`
- [`BENCHMARK_RESULTS.json`](BENCHMARK_RESULTS.json) — Complete raw measured metrics and metadata
- [`docs/EXPLAIN_PLANS.txt`](docs/EXPLAIN_PLANS.txt) — Verbatim `EXPLAIN (ANALYZE, BUFFERS)` plans for all 6 selectivity buckets
- [`docs/rls_recall_latency.svg`](docs/rls_recall_latency.svg) — Measured Recall@10 & P50/P95 latency chart
- [`docker-compose.yml`](docker-compose.yml) — Reproducible `pgvector/pgvector:pg17` container definition

## License

MIT License — see [`LICENSE`](LICENSE).
