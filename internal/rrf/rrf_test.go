package rrf

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestOptimizeDemoHybridBeatsSingleRetrievers(t *testing.T) {
	rep := Optimize("demo.jsonl", DemoQueries(), 3)
	if rep.Queries != 6 {
		t.Fatalf("expected 6 queries, got %d", rep.Queries)
	}
	if rep.Winner.Kind != "rrf" && rep.Winner.Kind != "linear" {
		t.Fatalf("expected hybrid winner to beat single retrievers, got %+v", rep.Winner)
	}
	if rep.NDCGLiftPP <= 0 {
		t.Errorf("expected positive nDCG lift over best single retriever, got %.2fpp", rep.NDCGLiftPP)
	}
	if len(rep.Shifts) == 0 {
		t.Errorf("expected per-query rank forensics")
	}

	tbl := FormatTable(rep)
	htmlOut := FormatHTML(rep)
	js, err := FormatJSON(rep)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(tbl, "Winner") || !strings.Contains(htmlOut, "<svg") || !strings.Contains(string(js), `"ndcg_lift_pp"`) {
		t.Errorf("render outputs incomplete")
	}
}

func TestFusePrimitivesAndLoadJSONL(t *testing.T) {
	b := []Hit{{DocID: "d1", Score: 10}, {DocID: "d2", Score: 5}, {DocID: "d4", Score: 1}}
	d := []Hit{{DocID: "d2", Score: 0.9}, {DocID: "d3", Score: 0.5}}
	rrfDocs := FuseRRF(b, d, 60, 0.5)
	if len(rrfDocs) != 4 || rrfDocs[0] != "d2" {
		t.Fatalf("expected d2 ranked first by RRF, got %v", rrfDocs)
	}
	linDocs := FuseMinMaxLinear(b, d, 0.5)
	if len(linDocs) != 4 || linDocs[0] != "d2" {
		t.Fatalf("expected d2 ranked first by linear fusion, got %v", linDocs)
	}

	dir := t.TempDir()
	p := filepath.Join(dir, "q.jsonl")
	var sb strings.Builder
	for _, q := range DemoQueries() {
		jb, _ := json.Marshal(q)
		sb.Write(jb)
		sb.WriteByte('\n')
	}
	_ = os.WriteFile(p, []byte(sb.String()), 0o644)
	loaded, err := LoadJSONL(p)
	if err != nil || len(loaded) != 6 {
		t.Fatalf("LoadJSONL failed: err=%v len=%d", err, len(loaded))
	}
	if _, err := LoadJSONL("/nonexistent/q.jsonl"); err == nil {
		t.Error("expected missing file error")
	}
}
