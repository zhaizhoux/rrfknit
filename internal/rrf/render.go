package rrf

import (
	"encoding/json"
	"fmt"
	"html"
	"strings"
)

// FormatTable renders a crisp leaderboard comparing single retrievers, RRF, and linear fusion.
func FormatTable(r *Report) string {
	var b strings.Builder
	fmt.Fprintf(&b, "rrfknit — Hybrid Search RRF & Fusion Optimizer\n")
	fmt.Fprintf(&b, "======================================================================\n")
	fmt.Fprintf(&b, "Dataset       : %s (%d queries | cutoff K=%d)\n", r.Source, r.Queries, r.Cutoff)
	fmt.Fprintf(&b, "Winner        : %s (nDCG@%d=%.3f | MRR=%.3f | Recall=%.1f%%)\n",
		r.Winner.Name, r.Cutoff, r.Winner.NDCGAtK, r.Winner.MRRAtK, r.Winner.RecallAtK*100)
	fmt.Fprintf(&b, "Lift vs Best  : %+.1fpp nDCG@%d | %+.1fpp Recall@%d (vs %s)\n",
		r.NDCGLiftPP, r.Cutoff, r.RecallLiftPP, r.Cutoff, r.BestSingleName)

	b.WriteString("\nLeaderboard (Top 8 Strategies)\n----------------------------------------------------------------------\n")
	fmt.Fprintf(&b, "  %-20s %-9s %-9s %-10s %-9s\n", "Strategy", fmt.Sprintf("nDCG@%d", r.Cutoff), fmt.Sprintf("MRR@%d", r.Cutoff), fmt.Sprintf("Recall@%d", r.Cutoff), "HitRate")
	limit := 8
	if len(r.Strategies) < limit {
		limit = len(r.Strategies)
	}
	for i := 0; i < limit; i++ {
		s := r.Strategies[i]
		fmt.Fprintf(&b, "  %-20s %-9.3f %-9.3f %6.1f%%    %6.1f%%\n",
			s.Name, s.NDCGAtK, s.MRRAtK, s.RecallAtK*100, s.HitRateAtK*100)
	}

	// Ensure single retrievers are always visible if outside top 8
	for _, s := range r.Strategies[limit:] {
		if s.Kind == "bm25" || s.Kind == "dense" {
			fmt.Fprintf(&b, "  %-20s %-9.3f %-9.3f %6.1f%%    %6.1f%%  (baseline)\n",
				s.Name, s.NDCGAtK, s.MRRAtK, s.RecallAtK*100, s.HitRateAtK*100)
		}
	}

	if len(r.Shifts) > 0 {
		b.WriteString("\nPer-Query Rank Forensics (BM25 / Dense -> Winner)\n----------------------------------------------------------------------\n")
		for _, sh := range r.Shifts {
			fmt.Fprintf(&b, "  [%-9s] %-4s bm25=#%-2d dense=#%-2d -> hybrid=#%-2d  %s\n",
				sh.Outcome, sh.QueryID, sh.BM25Rank, sh.DenseRank, sh.HybridRank, sh.Query)
		}
	}
	return b.String()
}

// FormatHTML renders a zero-CDN SVG bar chart comparing top fusion strategies vs single retrievers.
func FormatHTML(r *Report) string {
	var b strings.Builder
	b.WriteString(`<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>rrfknit Hybrid Search Report</title><style>`)
	b.WriteString(`body{font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:28px;line-height:1.5}`)
	b.WriteString(`.wrap{max-width:920px;margin:0 auto}.card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:18px;margin-bottom:16px}`)
	b.WriteString(`table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:8px;border-bottom:1px solid #334155;font-size:13px}`)
	b.WriteString(`</style></head><body><div class="wrap">`)
	fmt.Fprintf(&b, `<h1>rrfknit Hybrid Search Optimizer</h1><p>Dataset: <code>%s</code> (%d queries, K=%d) — Winner: <b>%s</b> (%+.1fpp nDCG vs %s)</p>`,
		html.EscapeString(r.Source), r.Queries, r.Cutoff, html.EscapeString(r.Winner.Name), r.NDCGLiftPP, html.EscapeString(r.BestSingleName))

	top := r.Strategies
	if len(top) > 6 {
		top = top[:6]
	}
	b.WriteString(`<div class="card"><h3>nDCG@K Strategy Comparison</h3><svg viewBox="0 0 640 215" width="100%" height="215" xmlns="http://www.w3.org/2000/svg">`)
	for i, s := range top {
		y := 10 + i*34
		w := s.NDCGAtK * 360.0
		col := "#38bdf8"
		if i == 0 {
			col = "#34d399"
		} else if s.Kind == "bm25" || s.Kind == "dense" {
			col = "#fbbf24"
		}
		fmt.Fprintf(&b, `<text x="6" y="%d" fill="#cbd5e1" font-size="13">%s</text>`, y+16, html.EscapeString(s.Name))
		fmt.Fprintf(&b, `<rect x="190" y="%d" width="360" height="20" rx="5" fill="#0f172a"/>`, y)
		fmt.Fprintf(&b, `<rect x="190" y="%d" width="%.1f" height="20" rx="5" fill="%s"/>`, y, w, col)
		fmt.Fprintf(&b, `<text x="560" y="%d" fill="#f8fafc" font-size="13">%.3f</text>`, y+16, s.NDCGAtK)
	}
	b.WriteString(`</svg></div><div class="card"><h3>All Strategies</h3><table><tr><th>Strategy</th><th>nDCG@K</th><th>MRR@K</th><th>Recall@K</th><th>HitRate</th></tr>`)
	for _, s := range r.Strategies {
		fmt.Fprintf(&b, `<tr><td><code>%s</code></td><td>%.3f</td><td>%.3f</td><td>%.1f%%</td><td>%.1f%%</td></tr>`,
			html.EscapeString(s.Name), s.NDCGAtK, s.MRRAtK, s.RecallAtK*100, s.HitRateAtK*100)
	}
	b.WriteString(`</table></div></div></body></html>`)
	return b.String()
}

// FormatJSON marshals any struct to indented JSON.
func FormatJSON(v any) ([]byte, error) {
	return json.MarshalIndent(v, "", "  ")
}
