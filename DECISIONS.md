# Architecture Decision Records

## ADR-001: BERT via ONNX Runtime on LKE GPU Nodes
**Date:** 2026-01-20 (backfilled)
**Status:** Accepted
**Context:** Need to demonstrate ML inference on Akamai/Linode infrastructure with GPU acceleration. NLP workloads (document processing, text classification) benefit from GPU-accelerated inference at the edge.
**Decision:** Use google-bert/bert-base-uncased exported to ONNX format, served via ONNX Runtime with CUDA execution provider on LKE GPU nodes (g2-gpu-rtx4000a1-s).
**Alternatives Considered:**
- TensorRT: Higher performance but more complex build pipeline and less portable
- PyTorch native serving (TorchServe): Heavier runtime, slower cold starts
- Triton Inference Server: More capable but overkill for a Tier 2 reference arch
**Consequences:** ONNX Runtime provides good balance of performance and simplicity. Model export adds a build step but decouples from training framework. RTX 4000 Ada is cost-effective for inference demos.

## ADR-002: FastAPI + Prometheus for Inference Server
**Date:** 2026-01-20 (backfilled)
**Status:** Accepted
**Context:** Need an HTTP inference endpoint with built-in metrics for latency reporting and GPU observability.
**Decision:** FastAPI server with prometheus_client instrumentation, exposing /metrics endpoint for Prometheus scraping.
**Alternatives Considered:**
- Flask + gunicorn: Simpler but no async, no automatic OpenAPI docs
- gRPC: Better throughput but harder to demo and debug
- Ray Serve: More scalable but adds significant infrastructure complexity
**Consequences:** FastAPI gives us async support, automatic docs at /docs, and clean Prometheus integration. Latency histograms with custom buckets provide the exact latency reporting needed for GPU inference benchmarking.

## ADR-003: Kustomize for K8s Manifest Management
**Date:** 2026-01-20 (backfilled)
**Status:** Accepted
**Context:** Need to manage multiple Kubernetes resources (deployment, service, HPA, monitoring stack, ingress) without introducing Helm complexity.
**Decision:** Use Kustomize with a base kustomization.yaml and separate directories for monitoring and ingress overlays.
**Alternatives Considered:**
- Helm charts: More powerful templating but overkill for a reference arch
- Raw kubectl apply: No resource grouping or overlay capability
**Consequences:** Simple, built into kubectl, easy to understand. Trade-off is less flexibility than Helm for parameterization across environments.

## ADR-004: Personalization via Embedding Cosine Similarity (Zero-Shot)
**Date:** 2026-03-03
**Status:** Accepted
**Context:** Need personalized product recommendations and profile matching as a concrete example use case. Want to add classification and matching without training a custom model or adding model complexity.
**Decision:** Use BERT's existing pooler_output (768-dim CLS token embedding) with cosine similarity for both features. Pre-compute anchor embeddings for 5 mortgage products and 25 borrower profiles at startup. At request time, embed user text and compute cosine similarity against pre-computed vectors. Softmax-normalize for confidence scores.
**Alternatives Considered:**
- Fine-tuned classification head: Better accuracy but requires training data and pipeline
- Separate classification model (e.g., DistilBERT + linear head): More accurate but adds model management complexity
- Retrieval-augmented generation (RAG): More flexible but requires vector DB and LLM, overkill for 5 categories
**Consequences:** Zero-shot approach works well for a demo with 5 clearly separated categories. No training required. Accuracy is sufficient for reference architecture purposes. Trade-off is that cosine similarity between BERT embeddings clusters in a narrow range (0.6-0.9), so temperature-scaled softmax is needed for visually distinct confidence scores.

---
*Add new ADRs above this line. Use the next sequential number (ADR-005, etc.).*
