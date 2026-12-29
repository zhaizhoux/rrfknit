package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/zhaizhoux/rrfknit/internal/rrf"
)

const version = "0.1.0"

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printUsage(stderr)
		return 2
	}
	switch args[0] {
	case "eval":
		return runEval(args[1:], stdout, stderr)
	case "demo":
		return runDemo(args[1:], stdout, stderr)
	case "version", "--version", "-v":
		fmt.Fprintf(stdout, "rrfknit v%s\n", version)
		return 0
	case "help", "-h", "--help":
		printUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "rrfknit: unknown subcommand %q\n\n", args[0])
		printUsage(stderr)
		return 2
	}
}

func printUsage(w io.Writer) {
	fmt.Fprint(w, `rrfknit — Hybrid Search (BM25 + Dense Vector) RRF & linear fusion optimizer

Usage:
  rrfknit eval <queries.jsonl> [--k 5] [--min-ndcg 0] [--format table|json|html] [--out file]
  rrfknit demo [--k 3] [--html report.html]
  rrfknit version
`)
}

func splitFlagsAndPositional(args []string, valueFlags map[string]bool) ([]string, []string) {
	var flags, pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			pos = append(pos, args[i+1:]...)
			break
		}
		if strings.HasPrefix(a, "-") && len(a) > 1 {
			flags = append(flags, a)
			if !strings.Contains(a, "=") && valueFlags[a] && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
		} else {
			pos = append(pos, a)
		}
	}
	return flags, pos
}

func runEval(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("eval", flag.ContinueOnError)
	fs.SetOutput(stderr)
	cutoff := fs.Int("k", 5, "evaluation cutoff K for nDCG@K, MRR@K, Recall@K")
	minNDCG := fs.Float64("min-ndcg", 0, "optional CI gate minimum winning nDCG@K (0..1)")
	format := fs.String("format", "table", "output format: table, json, or html")
	outPath := fs.String("out", "", "optional output file path")

	flagArgs, posArgs := splitFlagsAndPositional(args, map[string]bool{
		"--k": true, "-k": true,
		"--min-ndcg": true, "-min-ndcg": true,
		"--format": true, "-format": true,
		"--out": true, "-out": true,
	})
	if err := fs.Parse(flagArgs); err != nil {
		return 2
	}
	if len(posArgs) == 0 {
		fmt.Fprintln(stderr, "rrfknit eval: missing queries.jsonl path")
		return 2
	}

	queries, err := rrf.LoadJSONL(posArgs[0])
	if err != nil {
		fmt.Fprintf(stderr, "rrfknit eval: %v\n", err)
		return 2
	}
	rep := rrf.Optimize(posArgs[0], queries, *cutoff)

	var rendered string
	switch strings.ToLower(*format) {
	case "table":
		rendered = rrf.FormatTable(rep)
	case "html":
		rendered = rrf.FormatHTML(rep)
	case "json":
		b, err := rrf.FormatJSON(rep)
		if err != nil {
			fmt.Fprintf(stderr, "rrfknit eval: marshal json: %v\n", err)
			return 2
		}
		rendered = string(b) + "\n"
	default:
		fmt.Fprintf(stderr, "rrfknit eval: unsupported format %q\n", *format)
		return 2
	}

	if *outPath != "" {
		if err := os.WriteFile(*outPath, []byte(rendered), 0o644); err != nil {
			fmt.Fprintf(stderr, "rrfknit eval: write %s: %v\n", *outPath, err)
			return 2
		}
		fmt.Fprintf(stdout, "Wrote %s report (winner=%s nDCG@%d=%.3f) -> %s\n",
			*format, rep.Winner.Name, rep.Cutoff, rep.Winner.NDCGAtK, *outPath)
	} else {
		fmt.Fprint(stdout, rendered)
	}

	if *minNDCG > 0 && rep.Winner.NDCGAtK < *minNDCG {
		fmt.Fprintf(stderr, "GATE FAIL: winning nDCG@%d %.3f < --min-ndcg %.3f\n", rep.Cutoff, rep.Winner.NDCGAtK, *minNDCG)
		return 1
	}
	return 0
}

func runDemo(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("demo", flag.ContinueOnError)
	fs.SetOutput(stderr)
	cutoff := fs.Int("k", 3, "cutoff K")
	htmlPath := fs.String("html", "", "optional path to save zero-CDN SVG comparison HTML")
	if err := fs.Parse(args); err != nil {
		return 2
	}

	rep := rrf.Optimize("demo/hybrid-rag-eval.jsonl", rrf.DemoQueries(), *cutoff)
	fmt.Fprint(stdout, rrf.FormatTable(rep))
	if *htmlPath != "" {
		if err := os.WriteFile(*htmlPath, []byte(rrf.FormatHTML(rep)), 0o644); err != nil {
			fmt.Fprintf(stderr, "rrfknit demo: write html: %v\n", err)
			return 2
		}
		fmt.Fprintf(stdout, "\nSaved zero-CDN SVG report -> %s\n", *htmlPath)
	}
	return 0
}
