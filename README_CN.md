# rrfknit

**纯 Go 零依赖 Hybrid Search（BM25 + Dense 向量）倒数秩融合（RRF）与线性融合调优 CLI —— 网格搜索最优 `(k, alpha)` 参数，精准核算 nDCG@K / MRR@K / Recall@K 并输出逐条查询排位取证与零 CDN SVG 报表。**

## 快速开始

```bash
go install github.com/zhaizhoux/rrfknit/cmd/rrfknit@latest

# 1) 100% 离线体验 14 策略混合检索排行榜与 SVG 报表
rrfknit demo --html rrf-report.html

# 2) 基于自有检索评测 JSONL 自动寻找最优融合参数并设置 CI 门禁
rrfknit eval retrieval_eval.jsonl --k 10 --min-ndcg 0.85
```

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
