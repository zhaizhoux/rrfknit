package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/zhaizhoux/rrfknit/internal/rrf"
)

func TestCLIDemoVersionHelp(t *testing.T) {
	dir := t.TempDir()
	htmlPath := filepath.Join(dir, "rrf.html")
	var out, errBuf bytes.Buffer

	if code := run([]string{"version"}, &out, &errBuf); code != 0 || !strings.Contains(out.String(), "rrfknit v") {
		t.Fatalf("version failed: code=%d", code)
	}
	out.Reset()
	if code := run([]string{"--help"}, &out, &errBuf); code != 0 || !strings.Contains(out.String(), "rrfknit eval") {
		t.Fatalf("help failed: code=%d", code)
	}
	out.Reset()
	if code := run([]string{"demo", "--html", htmlPath}, &out, &errBuf); code != 0 {
		t.Fatalf("demo failed: code=%d err=%q", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "Winner") || !strings.Contains(out.String(), "Lift vs Best") {
		t.Errorf("unexpected demo output:\n%s", out.String())
	}
	if b, err := os.ReadFile(htmlPath); err != nil || !strings.Contains(string(b), "<svg") {
		t.Errorf("expected SVG html dashboard, err=%v", err)
	}
}

func TestCLIEvalFormatsAndGate(t *testing.T) {
	dir := t.TempDir()
	qPath := filepath.Join(dir, "queries.jsonl")
	var sb strings.Builder
	for _, q := range rrf.DemoQueries() {
		b, _ := json.Marshal(q)
		sb.Write(b)
		sb.WriteByte('\n')
	}
	_ = os.WriteFile(qPath, []byte(sb.String()), 0o644)

	var out, errBuf bytes.Buffer
	if code := run([]string{"eval", qPath, "--k", "3", "--format", "json", "--min-ndcg", "0.80"}, &out, &errBuf); code != 0 {
		t.Fatalf("eval json failed: code=%d err=%q", code, errBuf.String())
	}
	if !strings.Contains(out.String(), `"winner"`) {
		t.Errorf("unexpected json:\n%s", out.String())
	}

	lowPath := filepath.Join(dir, "low.jsonl")
	_ = os.WriteFile(lowPath, []byte(`{"query_id":"q_miss","relevant_ids":["gold"],"bm25_hits":[{"doc_id":"other","score":5},{"doc_id":"gold","score":2}],"dense_hits":[{"doc_id":"other","score":0.9},{"doc_id":"gold","score":0.5}]}`+"\n"), 0o644)
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"eval", lowPath, "--k", "3", "--min-ndcg", "0.90"}, &out, &errBuf); code != 1 {
		t.Fatalf("expected exit 1 on strict nDCG gate, got %d", code)
	}
	if code := run(nil, &out, &errBuf); code != 2 {
		t.Fatalf("expected exit 2 on empty args, got %d", code)
	}
	if code := run([]string{"eval"}, &out, &errBuf); code != 2 {
		t.Fatalf("expected exit 2 on missing file, got %d", code)
	}
}
