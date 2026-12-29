package rrf

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
)

// Hit represents one ranked document hit from either a lexical (BM25) or dense vector retriever.
type Hit struct {
	DocID string  `json:"doc_id"`
	Score float64 `json:"score"`
}

// QueryRecord models one retrieval evaluation query with gold relevant doc IDs and two candidate lists.
type QueryRecord struct {
	QueryID     string   `json:"query_id"`
	Query       string   `json:"query,omitempty"`
	RelevantIDs []string `json:"relevant_ids"`
	BM25Hits    []Hit    `json:"bm25_hits"`
	DenseHits   []Hit    `json:"dense_hits"`
}

// StrategyMetrics aggregates standard IR ranking metrics at cutoff K.
type StrategyMetrics struct {
	Name       string  `json:"name"`
	Kind       string  `json:"kind"` // bm25, dense, rrf, linear
	KParam     float64 `json:"k_param,omitempty"`
	AlphaDense float64 `json:"alpha_dense,omitempty"`
	Cutoff     int     `json:"cutoff"`
	RecallAtK  float64 `json:"recall_at_k"`
	MRRAtK     float64 `json:"mrr_at_k"`
	NDCGAtK    float64 `json:"ndcg_at_k"`
	HitRateAtK float64 `json:"hit_rate_at_k"`
}

// QueryShift highlights where the best hybrid strategy rescued or regressed a query vs best single retriever.
type QueryShift struct {
	QueryID    string `json:"query_id"`
	Query      string `json:"query,omitempty"`
	BM25Rank   int    `json:"bm25_rank"`   // 0 if missed in top-K
	DenseRank  int    `json:"dense_rank"`  // 0 if missed in top-K
	HybridRank int    `json:"hybrid_rank"` // 0 if missed in top-K
	Outcome    string `json:"outcome"`     // RESCUED, IMPROVED, REGRESSED
}

// Report compares single-modal retrievers, RRF grid search, and min-max linear fusion.
type Report struct {
	Source         string            `json:"source"`
	Queries        int               `json:"queries"`
	Cutoff         int               `json:"cutoff"`
	Winner         StrategyMetrics   `json:"winner"`
	BestSingleName string            `json:"best_single_name"`
	NDCGLiftPP     float64           `json:"ndcg_lift_pp"`
	RecallLiftPP   float64           `json:"recall_lift_pp"`
	Strategies     []StrategyMetrics `json:"strategies"`
	Shifts         []QueryShift      `json:"shifts,omitempty"`
}

// LoadJSONL reads retrieval query evaluation records from JSONL.
func LoadJSONL(path string) ([]QueryRecord, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", path, err)
	}
	defer f.Close()

	var out []QueryRecord
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	lineNum := 0
	for sc.Scan() {
		lineNum++
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var q QueryRecord
		if err := json.Unmarshal([]byte(line), &q); err != nil {
			return nil, fmt.Errorf("%s line %d: invalid json: %w", path, lineNum, err)
		}
		if len(q.RelevantIDs) == 0 {
			return nil, fmt.Errorf("%s line %d: missing relevant_ids", path, lineNum)
		}
		out = append(out, q)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("%s contains 0 queries", path)
	}
	return out, nil
}

// FuseRRF merges BM25 and Dense hit lists using weighted Reciprocal Rank Fusion:
// score(d) = (1-alphaDense)/(k + rank_bm25) + alphaDense/(k + rank_dense).
func FuseRRF(bm25, dense []Hit, k, alphaDense float64) []string {
	scores := make(map[string]float64)
	wBM25 := 1.0 - alphaDense
	for i, h := range bm25 {
		scores[h.DocID] += wBM25 / (k + float64(i+1))
	}
	for i, h := range dense {
		scores[h.DocID] += alphaDense / (k + float64(i+1))
	}
	return sortDocsByScore(scores)
}

// FuseMinMaxLinear normalizes BM25 and Dense scores into [0,1] per query and blends them linearly.
func FuseMinMaxLinear(bm25, dense []Hit, alphaDense float64) []string {
	nb := minMaxNormalize(bm25)
	nd := minMaxNormalize(dense)
	scores := make(map[string]float64)
	wBM25 := 1.0 - alphaDense
	for id, s := range nb {
		scores[id] += wBM25 * s
	}
	for id, s := range nd {
		scores[id] += alphaDense * s
	}
	return sortDocsByScore(scores)
}

func minMaxNormalize(hits []Hit) map[string]float64 {
	out := make(map[string]float64, len(hits))
	if len(hits) == 0 {
		return out
	}
	minS, maxS := hits[0].Score, hits[0].Score
	for _, h := range hits[1:] {
		if h.Score < minS {
			minS = h.Score
		}
		if h.Score > maxS {
			maxS = h.Score
		}
	}
	span := maxS - minS
	for _, h := range hits {
		if span == 0 {
			out[h.DocID] = 1.0
		} else {
			out[h.DocID] = (h.Score - minS) / span
		}
	}
	return out
}

func sortDocsByScore(scores map[string]float64) []string {
	type kv struct {
		id    string
		score float64
	}
	arr := make([]kv, 0, len(scores))
	for id, s := range scores {
		arr = append(arr, kv{id: id, score: s})
	}
	sort.Slice(arr, func(i, j int) bool {
		if math.Abs(arr[i].score-arr[j].score) > 1e-12 {
			return arr[i].score > arr[j].score
		}
		return arr[i].id < arr[j].id
	})
	docs := make([]string, len(arr))
	for i, x := range arr {
		docs[i] = x.id
	}
	return docs
}

func hitIDs(hits []Hit) []string {
	out := make([]string, len(hits))
	for i, h := range hits {
		out[i] = h.DocID
	}
	return out
}

func evaluateRanking(ranked []string, relSet map[string]bool, cutoff int) (recall, mrr, ndcg, hitRate float64, firstRank int) {
	limit := cutoff
	if limit > len(ranked) {
		limit = len(ranked)
	}
	hits := 0
	dcg := 0.0
	for i := 0; i < limit; i++ {
		if relSet[ranked[i]] {
			hits++
			if firstRank == 0 {
				firstRank = i + 1
				mrr = 1.0 / float64(firstRank)
			}
			dcg += 1.0 / math.Log2(float64(i+2))
		}
	}
	if hits > 0 {
		hitRate = 1.0
	}
	recall = float64(hits) / float64(len(relSet))

	idealHits := len(relSet)
	if idealHits > cutoff {
		idealHits = cutoff
	}
	idcg := 0.0
	for i := 0; i < idealHits; i++ {
		idcg += 1.0 / math.Log2(float64(i+2))
	}
	if idcg > 0 {
		ndcg = dcg / idcg
	}
	return recall, mrr, ndcg, hitRate, firstRank
}

// Optimize evaluates BM25-only, Dense-only, an RRF (k, alpha) grid, and Min-Max linear fusion at cutoff K.
func Optimize(source string, queries []QueryRecord, cutoff int) *Report {
	if cutoff <= 0 {
		cutoff = 5
	}

	type strategySpec struct {
		name  string
		kind  string
		k     float64
		alpha float64
		rank  func(q QueryRecord) []string
	}

	specs := []strategySpec{
		{name: "bm25-only", kind: "bm25", rank: func(q QueryRecord) []string { return hitIDs(q.BM25Hits) }},
		{name: "dense-only", kind: "dense", rank: func(q QueryRecord) []string { return hitIDs(q.DenseHits) }},
	}

	for _, k := range []float64{10, 30, 60} {
		for _, a := range []float64{0.35, 0.50, 0.65} {
			kv, av := k, a
			specs = append(specs, strategySpec{
				name:  fmt.Sprintf("rrf(k=%.0f,a=%.2f)", kv, av),
				kind:  "rrf",
				k:     kv,
				alpha: av,
				rank:  func(q QueryRecord) []string { return FuseRRF(q.BM25Hits, q.DenseHits, kv, av) },
			})
		}
	}
	for _, a := range []float64{0.35, 0.50, 0.65} {
		av := a
		specs = append(specs, strategySpec{
			name:  fmt.Sprintf("linear(a=%.2f)", av),
			kind:  "linear",
			alpha: av,
			rank:  func(q QueryRecord) []string { return FuseMinMaxLinear(q.BM25Hits, q.DenseHits, av) },
		})
	}

	relSets := make([]map[string]bool, len(queries))
	for i, q := range queries {
		m := make(map[string]bool, len(q.RelevantIDs))
		for _, id := range q.RelevantIDs {
			m[id] = true
		}
		relSets[i] = m
	}

	results := make([]StrategyMetrics, 0, len(specs))
	firstRanksByStrategy := make(map[string][]int, len(specs))
	n := float64(len(queries))

	for _, sp := range specs {
		var rSum, mSum, nSum, hSum float64
		ranks := make([]int, len(queries))
		for qi, q := range queries {
			rec, mrr, ndcg, hr, fr := evaluateRanking(sp.rank(q), relSets[qi], cutoff)
			rSum += rec
			mSum += mrr
			nSum += ndcg
			hSum += hr
			ranks[qi] = fr
		}
		firstRanksByStrategy[sp.name] = ranks
		results = append(results, StrategyMetrics{
			Name:       sp.name,
			Kind:       sp.kind,
			KParam:     sp.k,
			AlphaDense: sp.alpha,
			Cutoff:     cutoff,
			RecallAtK:  rSum / n,
			MRRAtK:     mSum / n,
			NDCGAtK:    nSum / n,
			HitRateAtK: hSum / n,
		})
	}

	// Best single retriever
	bestSingle := results[0]
	if results[1].NDCGAtK > bestSingle.NDCGAtK {
		bestSingle = results[1]
	}

	// Sort all strategies descending by nDCG@K, then MRR@K, then Recall@K
	sort.Slice(results, func(i, j int) bool {
		if math.Abs(results[i].NDCGAtK-results[j].NDCGAtK) > 1e-9 {
			return results[i].NDCGAtK > results[j].NDCGAtK
		}
		if math.Abs(results[i].MRRAtK-results[j].MRRAtK) > 1e-9 {
			return results[i].MRRAtK > results[j].MRRAtK
		}
		return results[i].RecallAtK > results[j].RecallAtK
	})

	winner := results[0]
	bm25Ranks := firstRanksByStrategy["bm25-only"]
	denseRanks := firstRanksByStrategy["dense-only"]
	winRanks := firstRanksByStrategy[winner.Name]

	var shifts []QueryShift
	for qi, q := range queries {
		br, dr, wr := bm25Ranks[qi], denseRanks[qi], winRanks[qi]
		bestSingleR := bestRank(br, dr)
		if wr > 0 && bestSingleR == 0 {
			shifts = append(shifts, QueryShift{QueryID: q.QueryID, Query: q.Query, BM25Rank: br, DenseRank: dr, HybridRank: wr, Outcome: "RESCUED"})
		} else if wr > 0 && (br == 0 || dr == 0 || wr < bestSingleR) {
			shifts = append(shifts, QueryShift{QueryID: q.QueryID, Query: q.Query, BM25Rank: br, DenseRank: dr, HybridRank: wr, Outcome: "IMPROVED"})
		} else if (wr == 0 && bestSingleR > 0) || (wr > bestSingleR && bestSingleR > 0) {
			shifts = append(shifts, QueryShift{QueryID: q.QueryID, Query: q.Query, BM25Rank: br, DenseRank: dr, HybridRank: wr, Outcome: "REGRESSED"})
		}
	}

	return &Report{
		Source:         source,
		Queries:        len(queries),
		Cutoff:         cutoff,
		Winner:         winner,
		BestSingleName: bestSingle.Name,
		NDCGLiftPP:     (winner.NDCGAtK - bestSingle.NDCGAtK) * 100.0,
		RecallLiftPP:   (winner.RecallAtK - bestSingle.RecallAtK) * 100.0,
		Strategies:     results,
		Shifts:         shifts,
	}
}

func bestRank(a, b int) int {
	if a == 0 {
		return b
	}
	if b == 0 {
		return a
	}
	if a < b {
		return a
	}
	return b
}

// DemoQueries returns a realistic 6-query RAG benchmark mixing exact error-code queries (BM25 wins)
// and conceptual semantic queries (Dense wins) where Hybrid RRF beats both single retrievers.
func DemoQueries() []QueryRecord {
	return []QueryRecord{
		{
			QueryID:     "q1",
			Query:       "ERR_PG_40001 serialization failure retry policy",
			RelevantIDs: []string{"doc_pg_retry"},
			BM25Hits:    []Hit{{DocID: "doc_pg_retry", Score: 14.2}, {DocID: "doc_pg_pool", Score: 6.1}, {DocID: "doc_sql_gen", Score: 3.4}},
			DenseHits:   []Hit{{DocID: "doc_tx_intro", Score: 0.86}, {DocID: "doc_pg_pool", Score: 0.84}, {DocID: "doc_db_lock", Score: 0.81}, {DocID: "doc_pg_retry", Score: 0.77}},
		},
		{
			QueryID:     "q2",
			Query:       "how to prevent agent from deleting production files",
			RelevantIDs: []string{"doc_hook_guard"},
			BM25Hits:    []Hit{{DocID: "doc_rm_faq", Score: 8.5}, {DocID: "doc_backup", Score: 7.2}, {DocID: "doc_prod_ops", Score: 5.9}, {DocID: "doc_hook_guard", Score: 2.1}},
			DenseHits:   []Hit{{DocID: "doc_hook_guard", Score: 0.93}, {DocID: "doc_sandbox", Score: 0.87}, {DocID: "doc_prod_ops", Score: 0.79}},
		},
		{
			QueryID:     "q3",
			Query:       "CVE-2026-1042 JWT kid header bypass patch",
			RelevantIDs: []string{"doc_jwt_cve"},
			BM25Hits:    []Hit{{DocID: "doc_jwt_cve", Score: 18.6}, {DocID: "doc_oauth", Score: 5.0}, {DocID: "doc_tls", Score: 2.4}},
			DenseHits:   []Hit{{DocID: "doc_auth_guide", Score: 0.85}, {DocID: "doc_oauth", Score: 0.83}, {DocID: "doc_jwt_cve", Score: 0.80}},
		},
		{
			QueryID:     "q4",
			Query:       "why does prompt caching miss after inserting timestamps",
			RelevantIDs: []string{"doc_cache_prefix"},
			BM25Hits:    []Hit{{DocID: "doc_time_fmt", Score: 7.8}, {DocID: "doc_redis", Score: 6.4}, {DocID: "doc_cache_prefix", Score: 4.5}},
			DenseHits:   []Hit{{DocID: "doc_cache_prefix", Score: 0.92}, {DocID: "doc_kv_cache", Score: 0.84}, {DocID: "doc_redis", Score: 0.75}},
		},
		{
			QueryID:     "q5",
			Query:       "vllm --enable-prefix-caching KV memory overhead",
			RelevantIDs: []string{"doc_vllm_kv", "doc_vllm_apc"},
			BM25Hits:    []Hit{{DocID: "doc_vllm_apc", Score: 15.1}, {DocID: "doc_cuda_oom", Score: 7.1}, {DocID: "doc_vllm_kv", Score: 5.5}},
			DenseHits:   []Hit{{DocID: "doc_vllm_kv", Score: 0.91}, {DocID: "doc_gpu_sizing", Score: 0.85}, {DocID: "doc_vllm_apc", Score: 0.84}},
		},
		{
			QueryID:     "q6",
			Query:       "reduce LLM JSON tool response token spend losslessly",
			RelevantIDs: []string{"doc_tabular_json"},
			BM25Hits:    []Hit{{DocID: "doc_json_schema", Score: 9.0}, {DocID: "doc_tabular_json", Score: 8.6}, {DocID: "doc_pricing", Score: 5.1}},
			DenseHits:   []Hit{{DocID: "doc_tabular_json", Score: 0.90}, {DocID: "doc_compression", Score: 0.88}, {DocID: "doc_pricing", Score: 0.80}},
		},
	}
}
