#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:/snap/bin:$HOME/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"

MODEL_DIR="/opt/models/Qwen4-35B-A3B-GGUF"
LLAMA_DIR="/opt/llama.cpp"
MAIN_GGUF="${MODEL_DIR}/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
ENGRAM_GGUF="${MODEL_DIR}/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
MMPROJ_GGUF="${MODEL_DIR}/mmproj-BF16.gguf"

install_g4_vgpu_driver() {
  echo "=== [1/4] Checking NVIDIA G4 fractional vGPU driver ==="
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -y
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
    "linux-headers-$(uname -r)" build-essential gcc g++ make dkms \
    cmake ninja-build pkg-config libcurl4-openssl-dev pciutils \
    bison flex libxml2 python3-pip python3-venv jq

  if nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA driver already active."
    nvidia-smi
    return 0
  fi

  # g4-standard-24 挂载的是 1/2 RTX PRO 6000 vGPU (10de:2bb5)，镜像预装的 open nvidia.ko 不支持 vGPU，必须替换为 GCP G4 GRID 驱动
  sudo DEBIAN_FRONTEND=noninteractive apt-get purge -y 'linux-modules-nvidia-*' '*nvidia*-580*' || true
  sudo DEBIAN_FRONTEND=noninteractive apt-get autoremove -y || true

  for ver in "580.159.03" "580.126.09"; do
    echo "Installing GCP G4 vGPU driver ${ver}-grid-gcp..."
    if command -v gcloud >/dev/null 2>&1; then
      gcloud storage cp "gs://gce-nvidia-vgpu-drivers/G4_VGPU/NVIDIA-Linux-x86_64-${ver}-grid-gcp.run" /tmp/nvidia-grid.run
    else
      curl -fSL "https://storage.googleapis.com/gce-nvidia-vgpu-drivers/G4_VGPU/NVIDIA-Linux-x86_64-${ver}-grid-gcp.run" -o /tmp/nvidia-grid.run
    fi
    chmod +x /tmp/nvidia-grid.run
    if sudo /tmp/nvidia-grid.run -s --dkms --no-cc-version-check; then
      rm -f /tmp/nvidia-grid.run
      if nvidia-smi >/dev/null 2>&1; then
        echo "G4 vGPU driver ${ver} initialized."
        nvidia-smi
        return 0
      fi
    fi
    rm -f /tmp/nvidia-grid.run
  done

  echo "ERROR: G4 vGPU driver failed to initialize nvidia-smi" >&2
  dmesg | tail -n 30 >&2 || true
  exit 1
}

build_llama_cpp() {
  echo "=== [2/4] Building llama.cpp (CUDA 12.9 sm_120 Blackwell) ==="
  if [[ -x "${LLAMA_DIR}/build/bin/llama-server" ]]; then
    echo "llama-server binary already built at ${LLAMA_DIR}/build/bin/llama-server"
    return 0
  fi

  sudo rm -rf "${LLAMA_DIR}"
  sudo mkdir -p "${LLAMA_DIR}"
  sudo chown -R "$(id -u):$(id -g)" "${LLAMA_DIR}"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"

  cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DLLAMA_CURL=ON
  cmake --build "${LLAMA_DIR}/build" --target llama-server llama-cli -j "$(nproc)"
  "${LLAMA_DIR}/build/bin/llama-server" --version
}

download_qwen4_gguf() {
  echo "=== [3/4] Downloading unsloth/Qwen4-35B-A3B-GGUF (UD-Q4_K_XL + mmproj-BF16) ==="
  sudo mkdir -p "${MODEL_DIR}"
  sudo chown -R "$(id -u):$(id -g)" "/opt/models"

  if [[ -s "${MAIN_GGUF}" && -s "${ENGRAM_GGUF}" && -s "${MMPROJ_GGUF}" ]]; then
    echo "GGUF model files already present."
    ls -lh "${MAIN_GGUF}" "${ENGRAM_GGUF}" "${MMPROJ_GGUF}"
    return 0
  fi

  if [[ ! -x /opt/hf-venv/bin/hf ]]; then
    sudo mkdir -p /opt/hf-venv
    sudo chown -R "$(id -u):$(id -g)" /opt/hf-venv
    python3 -m venv /opt/hf-venv
    /opt/hf-venv/bin/pip install -q --upgrade pip "huggingface_hub[cli,hf_transfer]"
  fi

  HF_XET_HIGH_PERFORMANCE=1 /opt/hf-venv/bin/hf download \
    unsloth/Qwen4-35B-A3B-GGUF \
    UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
    mmproj-BF16.gguf \
    --local-dir "${MODEL_DIR}"

  ls -lh "${MAIN_GGUF}" "${ENGRAM_GGUF}" "${MMPROJ_GGUF}"
  df -h /
}

configure_systemd_service() {
  echo "=== [4/4] Configuring systemd service qwen4-llama.service (127.0.0.1:8080 only) ==="
  local server_bin="${LLAMA_DIR}/build/bin/llama-server"
  local help_out
  help_out="$("$server_bin" --help 2>&1 || true)"

  # llama-server 默认启用单槽位 Prefix KV Cache + 线性注意力状态快照；不传 --cache-reuse 以免对混合线性注意力层做非前缀 KV RoPE 平移报错
  local extra_flags=()

  local mtp_flags=()
  if grep -q -- "draft-mtp" <<<"$help_out" || grep -q -- "--spec-type" <<<"$help_out"; then
    mtp_flags+=("--spec-type" "draft-mtp")
    if grep -q -- "--spec-draft-n-max" <<<"$help_out"; then
      mtp_flags+=("--spec-draft-n-max" "2")
    elif grep -q -- "--draft-max" <<<"$help_out"; then
      mtp_flags+=("--draft-max" "2")
    fi
  fi

  echo "Detected extra flags: ${extra_flags[*]:-none} | MTP flags: ${mtp_flags[*]:-none}"

  # 先探测 --mmproj 与 MTP 同时开启是否兼容；若新版 llama-server 在多模态模式下互斥 MTP，则优先保留 Coding Agent 主力所需的 MTP + Prefix Cache
  local use_mmproj=1
  write_unit() {
    local with_mmproj="$1"
    local with_mtp="$2"
    local cmd="${server_bin} --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B -m ${MAIN_GGUF} -ngl 999 -fa on --jinja -np 1 -c 65536 --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0"
    if [[ "$with_mmproj" -eq 1 ]]; then
      cmd="${cmd} --mmproj ${MMPROJ_GGUF}"
    fi
    if [[ "$with_mtp" -eq 1 && ${#mtp_flags[@]} -gt 0 ]]; then
      cmd="${cmd} ${mtp_flags[*]}"
    fi
    if [[ ${#extra_flags[@]} -gt 0 ]]; then
      cmd="${cmd} ${extra_flags[*]}"
    fi

    sudo tee /etc/systemd/system/qwen4-llama.service >/dev/null <<EOF
[Unit]
Description=Qwen4-35B-A3B llama.cpp Inference Server (Localhost Only)
After=network.target

[Service]
Type=simple
User=$(id -un)
Group=$(id -gn)
Environment="CUDA_VISIBLE_DEVICES=0"
Environment="LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu"
ExecStart=${cmd}
Restart=on-failure
RestartSec=5
LimitMEMLOCK=infinity

[Install]
WantedBy=multi-user.target
EOF
    sudo systemctl daemon-reload
    sudo systemctl enable qwen4-llama.service
    sudo systemctl restart qwen4-llama.service
  }

  wait_for_health() {
    local tries="$1"
    for ((i = 1; i <= tries; i++)); do
      if ! systemctl is-active --quiet qwen4-llama.service; then
        return 1
      fi
      if curl -fsS --max-time 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"ok"'; then
        return 0
      fi
      sleep 2
    done
    return 1
  }

  write_unit 1 1
  if ! wait_for_health 75; then
    echo "WARN: combined (--mmproj + MTP) failed or timed out; inspecting journal and retrying with MTP-first config..."
    sudo journalctl -u qwen4-llama.service -n 30 --no-pager || true
    write_unit 0 1
    if ! wait_for_health 75; then
      echo "WARN: MTP flag combination failed; falling back to baseline full-VRAM + mmproj + Prefix Cache..."
      sudo journalctl -u qwen4-llama.service -n 30 --no-pager || true
      write_unit 1 0
      wait_for_health 75
    fi
  fi

  echo "=== LISTENING SOCKET AUDIT ==="
  ss -tlnp | grep 8080
  echo "=== GPU VRAM AUDIT ==="
  nvidia-smi
  echo "=== ACTIVE SERVICE UNIT ==="
  systemctl cat qwen4-llama.service
}

install_g4_vgpu_driver
build_llama_cpp
download_qwen4_gguf
configure_systemd_service
echo "=== ALL REMOTE PROVISIONING STAGES COMPLETE ==="
