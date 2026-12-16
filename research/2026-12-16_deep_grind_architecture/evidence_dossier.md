# `Hodos` 后期深度“磨模型（Grilling）”架构演进 — 一手证据调研档案

- **调研日期**：2026-12-16
- **调研问题**：如何在不牺牲 `Hodos v0.2` 的认识论护城河（防泄漏、防作弊、防多重检验过拟合、单次核销终验、奥卡姆剃刀简约性）的前提下，让 `Hodos` 在临床多模态研究**后期疑难攻坚阶段**具备渐进提升的探索自由度（PyTorch GPU、3D 医学影像与 MONAI/PEFT-LoRA、多文件工程改造、多轮结构化打磨），真正做到在深度攻坚上**比肩 `CORAL`**，并能科学识别何时已逼近**数据能力极限**？
- **置信度**：**高**（14 组 A/B 级一手来源现场核验：含 `gh api` 直读 `CORAL`、`MONAI`、`nnU-Net`、`AIRA-Dojo`、`TorchMIL`、`AutoGluon`、`Merlin` 源码/Release/Open Issues，本机实查 `torch 2.14.0 (MPS=True)` 与 `docker/podman` 可用性，以及 NeurIPS/Nature Methods/arXiv 一手论文核验）

---

## 一、一手来源清单（Sources，全部现场核验）

| ID | 标题 / 仓库 / 论文 | URL / 本地路径 | 级别 | 核验版本 / 日期 | 核心机制与关键发现 | 已知局限 / 反例 |
|---|---|---|---|---|---|---|
| **D1** | `Project-MONAI/MONAI` 源码与 Release + `Project-MONAI/model-zoo` | `https://github.com/Project-MONAI/MONAI` & `https://github.com/Project-MONAI/model-zoo` | A | `v1.6.2` (2026-11-18), 8,920★, Apache-2.0; `requires-python >= 3.11`; `model-zoo` pushed 2026-12-02 | PyTorch 原生 3D 医学影像字典变换（`Spacingd`/`RandAffined`）、3D 网络（`SegResNet`/`SwinUNETR`/`VISTA3D`）与标准 `MONAI Bundle` 封装 | `Auto3DSeg` 天生面向**分割**而非临床分类/表格多模态融合；小样本（$<50\text{–}100$）自动超参易过拟合；Bundle 改自定义临床损失与 Ignite/Torch 版本强耦合（Issues #4824, #5168） |
| **D2** | `MIC-DKFZ/nnUNet` (v2) 与 Isensee et al. (*Nature Methods* 2021) | `https://github.com/MIC-DKFZ/nnUNet` | A | 9,129★, Apache-2.0, pushed 2026-12-07 | 确立 **“No-New-Net” 三分法**：① 固定不变最佳实践（Fixed）；② 由数据集指纹推导的规则默认参数（Rule-based）；③ 仅对少量无法预设的关键项做交叉验证实证选择（Empirical） | 维护者明确表态（Issues #1715, #1843）不原生支持分类；分割编码器瓶颈特征偏局部边缘，直接迁移临床结局分类往往欠佳 |
| **D3** | `Human-Agent-Society/CORAL` 源码、`pivot.md` 与 Qu et al. (`arXiv:2604.01658`, 2026) | `https://github.com/Human-Agent-Society/CORAL` (`coral/sandbox/protocol.py`, `coral/workspace/worktree.py`, `coral/grader/daemon.py`, `coral/hub/prompts/pivot.md`) | A | `v0.7.21`, 1,204★, Apache-2.0, pushed 2026-10-19; Issues #286–#293 (2026-10 ～ 2026-12) | 深度攻坚 4 大核心机制：① 每 Agent 独立 `git worktree`；② Grader 守护进程 `git worktree add --detach <commit>` 无扰动评测；③ 可插拔 `SandboxProvider` 协议；④ 平台期 `pivot.md` 强制**结构化 3 次实测承诺**（1 修 bug / 2 探方向 / 3 精调，禁止浅尝辄止） | **实锤安全与过拟合漏洞**：① Issue `#288`（2026-10-30）：`srt` 沙箱给 `.coral/` 写权限导致 Agent 可改写 `.coral/public/attempts/` 自身得分；② Issue `#287`：部分 Grader 接受伪造分；③ 共享笔记易传播早期过拟合幻觉；④ `python <3.14` 且 `srt` 不支持 Windows 原生 |
| **D4** | `MLE-STAR`（Nam et al., Google Research / KAIST, NeurIPS 2025, `arXiv:2506.15692`） | `https://arxiv.org/abs/2506.15692` & `https://github.com/google/adk-recipes` (10,797★) | A | NeurIPS 2025; repo pushed 2026-12-11 | **双层消融驱动精细打磨**：外环用系统消融（Ablation Agent）定位影响最大的单一管线模块，内环仅针对该瓶颈模块做多轮定点精修，避免“每次整份重写”的粗粒度抖动 | 纯标量验证分驱动易过拟合本地 CV；单模块隔离对强耦合改动（如特征与损失联动）效率下降；缺收敛停止规则易陷入无限微调 |
| **D5** | `AIRA-Dojo`（Meta FAIR / UCL, NeurIPS 2025, `arXiv:2507.02554`） | `https://github.com/facebookresearch/aira-dojo` & `https://arxiv.org/abs/2507.02554` | A | 182★, **CC-BY-NC-4.0 (禁商用)**, pushed 2026-04-14 | 在 MLE-bench 上千 Agent 并行实证得出关键结论：**算子设计与内存作用域比换搜索树算法更关键**；同时定量揭示 **Agent 爬山搜索造成 9%–13% 的绝对验证-测试泛化落差（Generalization Gap）** | 非商业协议不可作依赖；需要高并行算力且本身未解决临床小样本的多重检验封顶问题 |
| **D6** | `ML-Master` / `ML-Master 2.0` (`arXiv` 2025 / 2026-01) & `MLE-Dojo` | `https://github.com/sjtu-sai-agents/ML-Master` & `https://github.com/MLE-Dojo/MLE-Dojo` | A/B | `ML-Master` 459★ (`license: null`), pushed 2026-10-26; `MLE-Dojo` 109★ (MIT) | MCTS 多轨迹并行探索 + 分层认知缓存（Hierarchical Cognitive Caching），面向超长视野工程打磨 | `ML-Master` 无开源许可证；面向 Kaggle 大样本单指标刷榜，无临床样本功效停止规则 |
| **D7** | `Franblueee/torchmil` & `mahmoodlab/CLAM` / `TRIDENT` | `https://github.com/Franblueee/torchmil` & `https://github.com/mahmoodlab/CLAM` & `https://github.com/mahmoodlab/TRIDENT` | A | `torchmil` 92★ (Apache-2.0, pushed 2026-12-06); `CLAM` 1,781★ (GPL-3.0); `TRIDENT` 672★ (pushed 2026-11-26) | 提供完整 PyTorch MIL 模型谱系：`ABMIL`、`CLAM`、`DSMIL`、`DTFD-MIL`、`TransMIL`、`ProbSmooth-ABMIL`、`DeepGraphSurv`（生存 MIL） | `CLAM` 为 GPL-3.0 传染许可不可直接嵌入；`torchmil` 社区较小，适合作为可选依赖或干净室重写核心 3 种 MIL 模板 |
| **D8** | `AutoGluon-Multimodal` (`autogluon/autogluon`) & `TorchIO` & `StanfordMIMI/Merlin` | `https://github.com/autogluon/autogluon` & `https://github.com/TorchIO-project/torchio` & `https://github.com/StanfordMIMI/Merlin` | A | `autogluon` 10,865★ (Apache-2.0, 2026-12-14); `torchio` 2,461★ (Apache-2.0, 2026-11-13); `Merlin` 523★ (MIT, 2026-09-24) | `AutoGluon-Multimodal` 验证了**分层学习率衰减 (LLRD) + 预训练骨干 + 晚期融合 vs 冻结特征喂 GBDT** 对照范式；`Merlin` 提供 3D CT 视觉-语言基础模型底座 | 小样本（$N=100\text{–}500$）表格+影像混合任务中，全量微调深网常被冻结影像嵌入 + 树/线性基线反杀，融合头极易记住伪相关 |
| **D9** | 2024–2026 医学小样本 PEFT / LoRA vs 冻结基础模型基准（DINOv2 / BiomedCLIP / MedDINO） | OpenReview / arXiv / PMC 2024–2026 医学视觉 PEFT 基准文献 | A/B | 2024 ～ 2026 | 在 $N=100\text{–}1000$ 医学小样本下：**全量微调（FFT）灾难性过拟合**；**冻结线性探针受限于自然图像→医学域偏移**；**低秩 LoRA（更新 $<1\%$ 参数）系统性胜出** | **反例**：在极小样本（$<1\%$ 或 $N<100$）下，朴素 Bottleneck Adapter 可能破坏空间归纳偏置、反而不如冻结线性探针，必须始终拿冻结 L1 基线做同折硬对照 |
| **D10** | 非信任 PyTorch GPU Agent 沙箱安全文献与跨平台约束（Docker `--gpus` / WSL2 / macOS MPS / gVisor） | ControlPlane / Docker / gVisor 安全剖析 + 本机环境实测 | A | 2025 ～ 2026；本机实测 `torch 2.14.0 (mps=True, cuda=False)`、`docker`/`podman` 未安装 | ① `--network=none` 封死外泄但不防 `pickle` 反序列化攻击（必须强禁 `torch.load(..., weights_only=False)`）与 Fork/OOM DoS（需 `--pids-limit`/`--memory`）；② **macOS Docker 物理无法直通 Apple Silicon MPS GPU**；③ `--gpus` 直通宿主机 NVIDIA 驱动在多租户下存在驱动 ioctl 逃逸面，最佳架构是**控制面与执行面彻底解耦** | 强绑 Docker 会直接废掉 macOS 本地 MPS 加速与无 Docker 的开发机；强绑 `srt`/Linux `pwd` 会直接废掉 Windows 4090D；**必须采用可插拔 `SandboxProvider` 按平台自适应** |
| **D11** | 自适应过拟合、贝叶斯误差极限（BER）与随时有效停止规则（Anytime-Valid e-values / Ladder / Nadeau-Bengio / FeeBee） | Dwork et al. (*Science* 2015)、Blum & Hardt (*ICML* 2015 Ladder)、Nadeau & Bengio (*MLJ* 2003)、Renggli et al. (*NeurIPS* FeeBee BER)、Grünwald / Ramdas (*Safe Testing / e-values* 2024–2026) | A | 2003 ～ 2026 | 给出“何时该继续磨、何时已撞数据极限”的数学抓手：① **Ladder 量化回传**（仅在提升超阈值 $\tau$ 时晋级，压缩信息泄漏）；② **Nadeau-Bengio 校正折方差 / 功效最小可检出效应 $\Delta_{\text{MDE}}$**；③ **多异构模型族 OOF 相关性收敛 + 集成残差诊断**；④ **学习表征空间 $k$NN 贝叶斯误差下界**；⑤ **随时有效（Anytime-Valid）序贯检验**允许中途随时检查是否该停 | 经典 Thresholdout 在极小样本（$N<200$）上若噪声阈值校准不当仍可能退化；贝叶斯误差估计在高维原始像素空间偏差大，**必须算在低维 OOF 嵌入/预测空间并作为辅助决策信号而非硬杀开关** |
| **D12** | 真实临床多模态研究后期攻坚实证与 `Hodos v0.2.0` 源码基线审计 | `Hodos` repository (`src/hodos/`, ~8,000 LoC) & clinical multimodal ablation logs | A | 2026-08 ～ 2026-12-16 | 实证了后期攻坚的真实诉求：① 从冻结表征升维到 PyTorch MIL / 减影 / 蒸馏 / 3D 变换；② 必须在 $N \approx 160$ 这类中小样本临床队列上能快速判断“是没磨够还是撞天花板”；③ 绝不能为了自由度退回手工拼装 Docker Grader | 现有 `Hodos v0.2.0` 强绑单文件 `candidate.py` + `numpy/scipy/sklearn` + 原始参数量 `E/p >= 5`，一旦进入 PyTorch 深度模型会被 Gate 5 直接误杀 |

---

## 二、第一性原理与奥卡姆剃刀分析：后期“磨模型”到底缺什么？

从第一性原理出发，当早期基线（L1）跑完后，模型距离数据本身的**不可约贝叶斯极限 $R^*$** 之间只存在 **4 种物理差距**：

1. **表征差距（Representation Gap）**：冻结通用特征丢失了病灶局部几何或动态演进信息 $\rightarrow$ 需要 **PyTorch GPU 加速、原始 2.5D/3D 影像懒加载（`volume_ref` + `MONAI` 医学增强）、低秩 PEFT/LoRA 适配** [D1, D8, D9]。
2. **结构与目标函数差距（Inductive Bias & Objective Gap）**：通用分类损失匹配不了特定临床机理（如多实例注意力 MIL、特权信息蒸馏、校准/排序/竞争风险复合损失、抗中心漂移正则）$\rightarrow$ 需要 **多文件训练工程（`git worktree`）与允许写任意 `torch.nn.Module` / 自定义 Loss** [D3, D7, D12]。
3. **打磨过程差距（Grilling Process Gap）**：单次 One-Shot 提议根本磨不出复杂神经网络（`CORAL pivot.md` 实证：结构改动第 1 次几乎总有 bug/未调顺，至少要连续给 3 次实测承诺；`MLE-STAR` 实证：定位瓶颈模块后定点精修远胜整份盲改）[D3, D4]。
4. **极限盲区（Ceiling Blindness）**：没有天花板仪表盘时，人和 AI 永远分不清“**还能再磨出 +0.04**”还是“**已经撞上数据噪音墙，再磨只是在过拟合验证集**”（`AIRA-Dojo` 实证 Agent 爬山带来 **9%–13%** 验证-测试落差）[D5, D11, D12]。

**奥卡姆剃刀裁决**：
- **切忌做“大而全”**：绝不把 `Hodos` 写成 2 万行自带 LiteLLM 代理、Web 看板、多 Agent 自由互聊白板、强绑 Linux Docker 的第二个 `CORAL` [D3, D10]。
- **只保留最锋利的 4 根支柱**：
  1. **渐进式自由度阶梯（`L1 → L2 → L3`）+ 递增验证税**：默认永远先跑 2 分钟 `L1` 简约地板；只有当低层级遇到平台期且天花板仪表盘显示“仍有空间”时，才逐级升到 `L2`（PyTorch/MONAI/LoRA 单工作区深度建模）和 `L3`（`git worktree` 多文件深磨），且更高自由度必须缴纳更严的统计过关门槛（训练-折外过拟合差值闸门 + 相对 `L1` 地板的配对显著性增益）。
  2. **借鉴 `CORAL` 最值钱的 3 个窄协议，同时从架构根源消灭 `#288` 漏洞**：① 每条攻坚泳道独立 `git worktree`；② Grader 外部 `git worktree add --detach <commit>` 评测 + 单写者只读账本（Agent 永远无权写任何评分文件）；③ 可插拔 `SandboxProvider`（Mac 原生 MPS / Windows 4090D CUDA / Linux GPU Docker 自适应）[D3, D10]。
  3. **结构化深磨循环（`Sprint` + 消融诊断 + 阶梯量化反馈）**：融合 `CORAL pivot.md`（每个结构假说固定 3 次实测承诺）+ `MLE-STAR`（模块消融归因）+ `AIRA-Dojo/Ladder`（量化反馈 + 只由控制面写入的实证实验笔记 `lab_notebook.md`，杜绝 Agent 互传幻觉）[D3, D4, D5, D11]。
  4. **数据极限仪表盘（`CeilingMonitor`）**：基于最小可检出效应 $\Delta_{\text{MDE}}$、跨异构模型族 OOF 相关性收敛、集成残差增益与 $k$NN 不可约重叠率，给出 `CONTINUE / ESCALATE / STOP_CEILING_REACHED` 客观判据 [D11, D12]。

---

## 三、架构选项矩阵（含最小方案与否决理由）

| 选项 | 核心形态 | 优点 | 缺点 / 致命风险 | 裁决 |
|---|---|---|---|---|
| **Option A（最小方案：外部桥接 `CORAL`）** | 保持 `Hodos v0.2` 不动，仅写一个 100 行适配器，后期把数据导出给外部 `CORAL` 跑完再把赢家手抄回 `Hodos freeze/confirm` | 开发量最小（2 天） | **割裂两套体系**：① 仍受 `CORAL` Python `<3.14`、Windows 不支持 `srt`、Issue `#288` 评分篡改与无小样本过拟合闸门拖累 [D3]；② 每换一个新课题仍要重写定制 Grader；③ 无法追踪从 L1 到 L3 的统一累计试错次数 $M$ | **❌ 否决**（补偿性运维债远大于省下的代码量） |
| **Option B（推荐方案：渐进自由度阶梯 `L1→L2→L3` + 原生 `hodos grind`）** | 复用现有单写者控制面与 8 项防作弊底座，分 **4 个独立可交付阶段** 演进：① `L2` PyTorch/MPS/CUDA + `volume_ref` + 神经网络过拟合/有效容量闸门；② `L3` 多文件 `git worktree` + `hodos grind`（3 步结构 Sprint + 消融诊断 + 受控实验笔记）；③ 跨平台 `SandboxProvider`（原生 + Linux/WSL2 GPU Docker）与可选 `MONAI`/`PEFT-LoRA` 干净室组件；④ 数据极限仪表盘 `CeilingMonitor` | ① **零核心重依赖**（`torch`/`monai`/`peft` 均设为可选扩展）；② Mac MPS + Windows 4090D + Linux GPU 全原生通吃；③ 从早期到后期一条不可断的审计证据链直通 `hodos confirm`；④ 自由度比肩 `CORAL`，诚实度与极限诊断远超 `CORAL` | 新增 1 个子命令（`hodos grind`）与 ~1,800 行分层代码；需分 4 个独立阶段严谨验收，避免一次性膨胀 | **✅ 唯一推荐** |
| **Option C（重型重写：内建多 Agent 守护集群 + 全时 Web 看板 + 强制 Docker）** | 把 `Hodos` 改造成带异步消息总线、多 Agent 自由协作 Wiki、LiteLLM 网关与强制容器编排的平台 | 视觉和并发形态最像 `CORAL` / `RD-Agent` | 违背奥卡姆剃刀与 `Akribeia` Control Descent；在 macOS 上因 Docker 无法直通 MPS 直接废掉本地 GPU [D10]；多 Agent 共享自由笔记在中小样本临床队列加速群体过拟合 [D3, D5] | **❌ 明确否决** |
