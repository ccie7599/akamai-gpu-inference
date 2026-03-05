# HANDOFF — GPU Inference on LKE

> This document should enable a competent engineer to redeploy and operate this project without the original author present.

## Quick Context
- **What**: BERT model inference on LKE GPU nodes with latency observability
- **Why**: Reference architecture proving LKE can serve ML inference at <100ms p95 with full GPU/latency dashboards
- **Tier**: 2 (Reference Architecture)

## Prerequisites
- Linode API token with full access
- `terraform` >= 1.0.0
- `kubectl` configured
- Docker (for building custom inference images)
- Python 3.10+ (for tests)

## Architecture Overview

```
Internet → [NGINX Ingress + TLS] → [FastAPI Inference Server] → [ONNX Runtime + CUDA]
                                          ↓
                                   [Prometheus] → [Grafana Dashboards]
                                          ↑
                                   [DCGM Exporter (GPU metrics)]
```

### Key Components
| Component | Location | Purpose |
|-----------|----------|---------|
| Terraform | `terraform/` | LKE cluster with GPU node pool |
| Inference server | `app/` | FastAPI + ONNX Runtime + Prometheus metrics |
| K8s manifests | `k8s/` | Deployment, HPA, services |
| Monitoring | `k8s/monitoring/` | Prometheus, Grafana, DCGM |
| Ingress/TLS | `k8s/ingress/` | NGINX Ingress + cert-manager |
| Demo UI | `demo/` | Browser-based inference tester |
| Tests | `tests/` | Smoke, functional, and load tests |

## Deployment Steps

### From Scratch
1. `cd terraform && terraform init && terraform apply`
2. Export kubeconfig from Terraform output
3. `kubectl apply -f k8s/nvidia-device-plugin.yaml`
4. Label GPU nodes: `kubectl label node <name> nvidia.com/gpu.present=true`
5. `kubectl apply -k k8s/`
6. `kubectl apply -k k8s/monitoring/`
7. (Optional) Configure TLS: see `k8s/ingress/configure-domains.sh`

### Redeployment
If the cluster already exists:
1. Export kubeconfig: `export KUBECONFIG=terraform/kubeconfig.yaml`
2. `kubectl apply -k k8s/`
3. `kubectl apply -k k8s/monitoring/`

## Configuration Reference

### Environment Variables (ConfigMap)
| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_SEQUENCE_LENGTH` | 128 | Max input token length |
| `BATCH_SIZE` | 4 | Inference batch size |
| `ONNX_EXECUTION_PROVIDER` | CUDA | ONNX Runtime provider |

### Terraform Variables
See `terraform/variables.tf` — key ones: `linode_token`, `region` (default: us-ord), `gpu_node_type`, `gpu_node_count`.

## Known Issues & Gotchas
- Docker image is ~10GB due to CUDA + model weights — first pull is slow
- LKE cluster deletion leaves orphaned NodeBalancers and Volumes — clean up manually
- GPU node labeling (`nvidia.com/gpu.present=true`) is manual after cluster creation
- Grafana default password is in plaintext in k8s manifests (acceptable for Tier 2)

## Monitoring & Alerting
- **Grafana**: Pre-configured dashboard at Dashboards > BERT Inference
- **Prometheus**: Scrapes inference server `/metrics` and DCGM exporter
- **Key metrics**: `inference_request_duration_seconds`, `DCGM_FI_DEV_GPU_UTIL`
- **Alerting**: [TODO] — No alerting rules configured yet

## Runbook Reference
See [docs/runbook.md](./docs/runbook.md) for operational procedures.

## Demo Notes
- Latency reporting is the key differentiator — show p50/p90/p95/p99 in Grafana
- Demo should emphasize: GPU utilization visibility, HPA scaling, TLS/production-readiness
- The mortgage personalization endpoints (`/v1/classify`, `/v1/match`) demonstrate how to build domain-specific features on the inference layer

## Cleanup
```bash
kubectl delete -k k8s/monitoring/
kubectl delete -k k8s/
cd terraform && terraform destroy
# Then clean up orphaned NodeBalancers and Volumes (see LKE deletion note above)
```
