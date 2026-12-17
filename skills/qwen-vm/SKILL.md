---
name: qwen-vm
description: "Manage the GCP Spot GPU VM hosting Qwen4-35B-A3B inference over a local SSH tunnel via ~/bin/qwen-vm. Use when starting, stopping, checking status, tunneling, diagnosing, or calling the self-hosted Qwen4-35B-A3B OpenAI-compatible API on localhost:8080/v1 (including LLM-as-a-Judge evaluation or synthetic data generation)."
---

# Qwen4-35B-A3B GCP Spot VM (`~/bin/qwen-vm`)

Operate the GCP Spot GPU instance (`instance-20261216-044118`, `us-central1-b`, `g4-standard-24`, 48 GB RTX PRO 6000) exclusively through `~/bin/qwen-vm`. Never assemble raw `gcloud compute instances` write commands by hand.

## Quick Start Workflow

```bash
# 1. Inspect current VM, tunnel, and API health
~/bin/qwen-vm status

# 2. Boot VM, refresh ephemeral IP SSH config, and wait for remote 127.0.0.1:8080
~/bin/qwen-vm start

# 3. Open detached background SSH tunnel (maps local 127.0.0.1:8080 -> remote 127.0.0.1:8080)
~/bin/qwen-vm tunnel

# 4. Call OpenAI-compatible endpoint locally (bypass HTTP proxy for localhost)
curl --noproxy '*' -fsS http://127.0.0.1:8080/v1/models

# 5. Always shut down when finished and confirm vm_status=TERMINATED
~/bin/qwen-vm stop
```

## Five Permitted Actions

- `~/bin/qwen-vm status`: Report `vm_status`, internal/external IP, background SSH tunnel PID, and local `http://127.0.0.1:8080/v1` readiness.
- `~/bin/qwen-vm start`: Boot the Spot VM, auto-refresh `~/.config/qwen-vm/ssh_config` for the new ephemeral IP, verify non-interactive SSH, and check `qwen4-llama.service` health on remote `127.0.0.1:8080`.
- `~/bin/qwen-vm tunnel`: Idempotently start a detached background SSH port-forward (`127.0.0.1:8080 -> 127.0.0.1:8080`) without blocking the terminal.
- `~/bin/qwen-vm exec "<cmd>"`: Run a non-interactive diagnostic command on the VM (e.g., `~/bin/qwen-vm exec "nvidia-smi"` or `~/bin/qwen-vm exec "journalctl -u qwen4-llama -n 50 --no-pager"`).
- `~/bin/qwen-vm stop`: Kill the local SSH tunnel, stop the GCP VM, and verify `vm_status=TERMINATED` so GPU/CPU billing stops.

## Hard Guardrails

- **Never delete**: `delete` on the VM or its 150 GB persistent disk is strictly forbidden. Always use `~/bin/qwen-vm stop`.
- **Never alter billing config**: Do not change machine type, resize disks, reserve static external IPs, or enable automatic snapshots.
- **Never expose public inference ports**: `llama-server` must bind only to `127.0.0.1:8080` on the VM; never open HTTP/HTTPS firewall rules.
- **Keep ADC isolated**: Never pass `--update-adc` to `gcloud auth login`, preserving `~/.config/gcloud/application_default_credentials.json` for `colab --auth=adc`.
- **Bypass local proxy for tunnel calls**: Always pass `--noproxy '*'` (or ensure `NO_PROXY` includes `localhost,127.0.0.1`) when calling `http://127.0.0.1:8080/v1`.
