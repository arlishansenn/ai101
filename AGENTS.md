# Colab Remote GPU Rules for Pi Agent
1. 本机 Herdr 会话一律使用 `--auth=adc` 调用 Colab CLI：`colab --auth=adc <subcommand>`。
2. 优先使用 `L4` GPU 创建持久会话：`colab --auth=adc new -s <name> --gpu L4`（若 L4 库存不足再回退 `T4`）。
3. 利用 `colab --auth=adc exec -s <name> -f <script.py>` 跨文件保留远程 GPU 显存状态，严禁在后续步骤重复加载基础模型。
4. 严禁运行需要人工输入确认的交互式命令（如 `huggingface_hub.login()` 弹窗）；认证统一通过 `colab --auth=adc upload -s <name> ~/.cache/huggingface/token /content/.hf_token` 上传并在脚本首部读入 `os.environ["HF_TOKEN"]` 后立即 `unlink()` 删除（严禁用 `--env` 或代码字面量传入密钥，防止 `colab log` 导出的 `.ipynb` 留存明文 Token）。
5. **权重云端直传优先（免本机 VPN 慢传）**：每次训练完成后，直接在 Colab VM 内通过 `huggingface_hub.HfApi(token=os.environ["HF_TOKEN"]).upload_folder(..., private=True)` 推送到 Hugging Face Hub 私有仓库 `huangdehua75/<model-or-unit>-lora`（云端内网直传秒级完成，跨机器/跨会话直接 `from_pretrained` 复用）；仅在用户明确要求本地备份时才用 `colab --auth=adc download` 拉回大体积权重。
6. 执行 `colab --auth=adc stop -s <name>` 销毁实例停表前，必须先运行 `colab --auth=adc log -s <name> -o ./artifacts/<name>_history.ipynb` 导出轻量执行记录（几十 KB），随后用 `colab --auth=adc sessions` 复核无残留计费实例（含浏览器附着意外派生出的 `[?]` 孤儿实例）。
7. **Herdr 右侧分屏实时监控 Colab 进展**：长耗时 Colab 任务通过后台 `bash`（`run_in_background=true`，日志落盘 `/tmp/pi-bg-tasks/<taskId>.log`）启动后，在当前 Pi 窗格右侧拆出无焦点监控 pane 并跟踪实时输出：
   - 创建右侧 pane 并等待 zsh 就绪：`MON_PANE=$(herdr pane split --pane "$HERDR_PANE_ID" --direction right --cwd "$PWD" --no-focus | jq -r '.result.pane.pane_id') && herdr pane wait-output "$MON_PANE" --match "%" --timeout 5000`
   - 启动日志流：`herdr pane run "$MON_PANE" "tail -n 60 -f /tmp/pi-bg-tasks/<taskId>.log"`（显式绑定 `--pane "$HERDR_PANE_ID"`，避免多客户端焦点漂移到其他 workspace）。
   - 任务结束清理：`herdr pane send-keys "$MON_PANE" ctrl+c` 停止 `tail`，仅关闭本次新建的临时 `$MON_PANE`（`herdr pane close "$MON_PANE"`，严禁关闭用户原有 pane）。
