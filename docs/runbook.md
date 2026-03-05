# Runbook — Distributed Inference on LKE

## Service Overview
BERT inference API running on LKE GPU nodes, fronted by NGINX Ingress with TLS.

## Health Checks

```bash
# Inference service health
curl https://inference.yourdomain.com/health

# Pod status
kubectl -n bert-inference get pods

# GPU node status
kubectl get nodes -l nvidia.com/gpu.present=true

# Grafana health
curl https://grafana.yourdomain.com/api/health
```

## Common Procedures

### Restart inference pods
```bash
kubectl -n bert-inference rollout restart deployment bert-inference
kubectl -n bert-inference rollout status deployment bert-inference
```

### Scale manually
```bash
kubectl -n bert-inference scale deployment bert-inference --replicas=<N>
```

### Check GPU availability
```bash
kubectl get nodes -o json | jq '.items[].status.capacity["nvidia.com/gpu"]'
```

### View inference logs
```bash
kubectl -n bert-inference logs -l app=bert-inference --tail=100 -f
```

## Troubleshooting

### Pods stuck in Pending
- Check GPU node label: `kubectl get nodes --show-labels | grep nvidia`
- Check NVIDIA device plugin: `kubectl -n kube-system get pods -l app=nvidia-device-plugin`
- Check GPU capacity: `kubectl describe node <gpu-node>`

### High latency
- Check GPU utilization in Grafana (DCGM_FI_DEV_GPU_UTIL)
- Check if HPA is scaling: `kubectl -n bert-inference get hpa`
- Check for OOM: `kubectl -n bert-inference describe pod <pod>`

### Certificates not issuing
- Check cert-manager logs: `kubectl -n cert-manager logs -l app=cert-manager`
- Check certificate status: `kubectl get certificates -A`
- Check challenges: `kubectl get challenges -A`

## Escalation
[TODO] — Define escalation contacts and paths.
