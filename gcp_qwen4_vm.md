# Handoff: GCP Spot GPU 实例（Qwen4-35B-A3B）自动化管理与推理接入

## 1. 目标（Objective）
将已创建好的 GCP Spot GPU 虚拟机接入本地开发与 Coding Agent 工作流，实现 **`Qwen4-35B-A3B` 推理服务的按需启停、安全隧道调用与低成本运维**。核心诉求是：操作收口、零交互阻塞、严控成本、防止 Agent 误删资源。

---

## 2. 当前基础设施现状（Current State）
* **云平台**：Google Cloud Platform (Compute Engine)
* **实例规格**：`g4-standard-24`（1/2 NVIDIA RTX PRO 6000 Blackwell 48GB GDDR7 显存 + 24 vCPU + 90GB RAM）
* **预配模式**：`Spot`（抢占式折扣，终止动作已设为 `STOP`，已配置单次运行自动停机倒计时）
* **系统与存储**：150 GB Hyperdisk Balanced 持久化盘，镜像为 `Deep Learning VM with CUDA + Pytorch M132`（Ubuntu 24.04, CUDA 12.9, Python 3.12），未开启快照备份
* **网络策略**：默认临时公网 IP（关机不收费），未开放 HTTP/HTTPS 公网防火墙端口
* **实例标识**：默认参考名为 `instance-20261216-044118`（开始前请先通过 `gcloud compute instances list` 确认实际的实例名与 Zone）

---

## 3. 需要完成的任务（Tasks）

### 任务 1：打通本地 `gcloud` CLI 与非交互 SSH
* **目的**：让本地终端和 Coding Agent 能够免确认、无弹窗地操控实例及执行远端命令。
* **要做的事**：
  1. 检查/安装本地 `gcloud` CLI，确认已登录对应账号并锁定默认 Project 与 Zone。
  2. 跑通非交互 SSH 连接；解决 Spot 实例每次重启后临时公网 IP 变更的问题（开机后自动刷新本地 SSH 配置或动态寻址）。

### 任务 2：封装本地控制脚本 + 编写极简 `SKILL.md`
* **目的**：避免 Agent 每次自由拼装 `gcloud` 参数出错或消耗多余上下文 Token，并在工具层隔离破坏性命令。
* **要做的事**：
  1. 在本地封装一个统一入口脚本（例如 `~/bin/qwen-vm`），仅暴露 5 个幂等动作：
     * `status`：查看实例状态与当前 IP
     * `start`：开机 $\rightarrow$ 等待 SSH 就绪 $\rightarrow$ 刷新 SSH 配置 $\rightarrow$ 检查推理端口健康
     * `tunnel`：后台静默建立 SSH 端口转发（将远端 `8080` 映射到本地 `127.0.0.1:8080`，严禁前台阻塞 Agent 终端）
     * `exec "<cmd>"`：非交互执行远端诊断命令（如 `nvidia-smi`、查日志）
     * `stop`：清理本地隧道并安全停机
  2. 编写一份极简 `SKILL.md` 放入 Agent 的 skills 目录，明确该脚本的调用时机、标准工作流及操作禁令。

### 任务 3：远端部署 `Qwen4-35B-A3B` 开机自启推理服务
* **目的**：实现“开机即用”，省去每次手动登机拉服务的步骤；充分利用 48GB 显存全量加载权重，免去内存卸载开销。
* **要做的事**：
  1. 在 150GB 持久化系统盘中部署推理后端（推荐 `llama.cpp` / `llama-server`，或根据需要选 `vLLM`），拉取 `Qwen4-35B-A3B` 4-bit 动态量化权重（如 `UD-Q4_K_XL` / `Q4_K_M`）。
  2. 针对单路 Coding Agent 场景做基础调优（全显存加载、开启 Prefix Cache 复用与 MTP 草稿加速）。
  3. 将推理服务注册为 `systemd` 开机自启服务，**仅绑定监听 `127.0.0.1:8080`**，不暴露公网。

### 任务 4（可选加固）：配置云端 IAM 最小权限隔离
* **目的**：即使 Agent 绕过本地封装脚本直接调用 `gcloud`，云端权限层也能直接拒绝危险操作。
* **要做的事**：
  * 创建仅限该 VM 实例的最小权限自定义角色（仅含 `get / start / stop` 等启停与只读权限，不含 `delete / create`），通过 Service Account Impersonation（不落盘静态 JSON 密钥）配置独立的 `gcloud` profile 供 Agent 使用。

---

## 4. 约束与红线（Constraints & Guardrails）
* **严禁 `delete` 实例或硬盘**：系统环境与模型权重都在持久化盘中，停用一律用 `stop`。
* **严禁变更计费配置**：不得私自升级机型、扩容磁盘、申请静态公网 IP 或开启自动快照备份（需严控每月 `$100` 赠金消耗）。
* **严禁开放公网推理端口**：所有模型 API 访问必须走本地 SSH 加密隧道（`http://localhost:8080/v1`）。
* **架构克制**：单机运维优先采用 `CLI + 封装脚本 + 极简 Skill`，不要引入重型 GCP MCP Server 占用上下文。

---

## 5. 验收标准（Definition of Done）
1. 本地执行启动与隧道命令后，本地 Coding Agent 可直接通过 `http://localhost:8080/v1` 稳定调用 `Qwen4-35B-A3B`。
2. Coding Agent 能够依据 `SKILL.md` 自主完成“查状态 $\rightarrow$ 开机并建隧道 $\rightarrow$ 诊断排查 $\rightarrow$ 用完关机”的完整闭环，全程无交互卡死、无后台进程阻塞。
3. 关机后确认实例状态为 `TERMINATED`，GPU/CPU 停止计费。