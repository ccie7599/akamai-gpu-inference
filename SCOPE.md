# SCOPE — GPU Inference on LKE

## Project
- **Name**: akamai-gpu-inference
- **Created**: 2026-03-03

## Problem Statement
Demonstrate that Linode Kubernetes Engine (LKE) GPU nodes can serve ML model inference at latencies acceptable for production NLP workflows, with full observability into request latency, GPU utilization, and scaling behavior. Includes a mortgage personalization example as a concrete use case.

## Tier Classification
- [ ] Tier 1 — Demo/POC (1-2 days, throwaway OK)
- [x] Tier 2 — Reference Architecture (1-2 weeks, reusable)
- [ ] Tier 3 — Production Candidate (2-6 weeks, hardened)

## In Scope
- BERT model inference via ONNX Runtime on LKE GPU nodes
- FastAPI inference server with Prometheus metrics instrumentation
- Terraform-provisioned LKE cluster with GPU node pools
- Kubernetes manifests: deployment, HPA, service, ingress with TLS
- Observability stack: Prometheus, Grafana dashboards, DCGM GPU metrics
- Latency reporting: p50/p90/p95/p99 at the HTTP and server-processing layers
- Load testing harness to validate throughput and latency under concurrency
- Interactive demo UI for live inference testing
- Example personalization layer (mortgage product classification + borrower matching)

## Explicit Non-Goals
- [ ] NOT building a model training or fine-tuning pipeline
- [ ] NOT implementing multi-region or multi-cluster failover
- [ ] NOT optimizing inference cost (right-sizing GPU SKUs, spot instances)
- [ ] NOT integrating with customer-specific internal systems or data
- [ ] NOT building a production-grade CI/CD pipeline for model deployment
- [ ] NOT implementing authentication/authorization beyond demo-level token auth

## Scale Commitments

| Metric | Target | Tested | Evidence |
|--------|--------|--------|----------|
| Inference latency (p95) | < 100ms | [ ] | |
| Concurrent requests | 20+ | [ ] | |
| GPU utilization under load | > 60% | [ ] | |
| HPA scale-up time | < 60s | [ ] | |

## Exit Criteria
- [ ] Live demo showing BERT inference on LKE GPU with latency dashboard
- [ ] Load test results proving latency targets under concurrent load
- [ ] Grafana dashboard showing GPU utilization, request latency, and HPA behavior
- [ ] HANDOFF.md complete enough for another engineer to redeploy independently

## Tech Debt Register
| Item | Severity | Notes |
|------|----------|-------|
| Kubernetes secrets for Grafana password | Low | Move to Vault for Tier 3 |
| Docker image ~10GB | Medium | Multi-stage build or model download at init |
| No query-string token auth on endpoints | Low | Add before exposing externally |
