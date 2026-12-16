<p align="center">
  <img src="docs/assets/banner.svg" alt="Hodos — 渐进式临床多模态探索、L1-L3 深度打磨与单次核销终验引擎" width="100%"/>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

<p align="center">
  <a href="https://github.com/iridyne/hodos/actions/workflows/ci.yml"><img src="https://github.com/iridyne/hodos/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://colab.research.google.com/github/iridyne/hodos/blob/main/examples/hodos_60s_demo.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%E2%80%933.14-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11-3.14"/></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/%E6%A0%B8%E5%BF%83%E4%BE%9D%E8%B5%96-%E7%8B%AC%E7%AB%8B%E5%8F%AF%E8%B7%91%EF%BC%88%E9%9B%B6%E9%87%8D%E4%BE%9D%E8%B5%96%EF%BC%89-2ea44f?style=flat-square" alt="独立可跑"/></a>
  <a href="dsh-plugin.js"><img src="https://img.shields.io/badge/DSH%20%E6%8F%92%E4%BB%B6-dsh--hodos-0969da?style=flat-square" alt="DSH 插件"/></a>
  <a href="skills/hodos/SKILL.md"><img src="https://img.shields.io/badge/AgentSkills-Claude%20Code%20%7C%20Codex%20%7C%20DSH-6f42c1?style=flat-square" alt="AgentSkills"/></a>
  <a href="research/2026-12-16_validation_erosion_and_epistemic_defense/README.md"><img src="https://img.shields.io/badge/%E6%96%87%E7%8C%AE%E5%BA%95%E5%BA%A7-22%20%E7%AF%87%E4%B8%80%E6%89%8B%E8%AE%BA%E6%96%87-d29922?style=flat-square" alt="22篇论文底座"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0"/></a>
</p>

<p align="center">
  <a href="#为什么需要-hodos">为什么需要 Hodos</a> ·
  <a href="#30-秒快速上手">30 秒上手</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="#渐进式自由度阶梯l1--l2--l3">L1→L3 阶梯</a> ·
  <a href="#和同类工具差在哪里">横向对比</a> ·
  <a href="#五层运行时防线与-22-篇文献底座">文献底座</a> ·
  <a href="#hodos-不做什么">能力边界</a> ·
  <a href="#引用">引用</a>
</p>

---

## 为什么需要 Hodos

**ImageNet 扛住了几千次公开刷榜；但一个 200 例临床预测队列，连 50 轮无约束调参都扛不住。**

Feldman、Frostig 与 Hardt（*ICML* 2019）从理论上证明：反复复用验证集/测试集做自适应选模时，最坏情况过拟合偏差按 $\tilde{O}(k / (m \cdot n))$ 膨胀（$k$ 为自适应试错次数，$m$ 为类别数，$n$ 为评估样本量）：

| 场景 | 类别数 ($m$) | 评估样本量 ($n$) | $m \cdot n$ | 自适应试错次数 ($k$) | 典型后果 |
|---|---:|---:|---:|---:|---|
| **ImageNet**（Recht / Roelofs, *ICML/NeurIPS* 2019） | $1{,}000$ | $50{,}000$ | $5 \times 10^7$ | $\sim 10^3$ | 容错空间极大，分布漂移主导而非自适应过拟合 |
| **临床医学队列**（二分类 / 生存 / 竞争风险） | $2$ | $120\text{–}350$ | $2.4\times 10^2 \text{–} 7\times 10^2$ | $50\text{–}200$（人工或 AI Agent） | **$m \cdot n$ 缩小 10 万倍（$10^5\times$）**——AUC 虚高、校准塌方、外部验证掉点 |

把普通 AutoML 或无护栏的 AI Coding Agent 直接放进临床小样本里“刷交叉验证”，结果已被大量顶刊实证：
- **9%–13% 的绝对验证-测试泛化落差**：自主 Agent 爬山刷分直接导致验证集大涨、测试集大跌（AIRA-Dojo, *NeurIPS* 2025）。
- **17 个学科 294 篇论文因数据泄漏失效**：修掉泄漏后，复杂机器学习模型集体退回几十年前的逻辑回归（Kapoor & Narayanan, *Patterns* 2023）。
- **62 篇深度审计的 COVID-19 影像 AI 论文中，0 个模型可临床部署**（Roberts et al., *Nature Machine Intelligence* 2021）。
- **130 款 FDA 获批医疗 AI 设备的审计**暴露出多中心外部验证的普遍短板（Wu et al., *Nature Medicine* 2021）。

**Hodos（ὁδός，意为“经验证的路径”）** 解决的就是这个两难：
- **研究早期**给你 2 分钟跑通的零泄漏临床基线与模态价值测绘（`L1`）；
- **研究后期疑难攻坚**给你放开手脚的 PyTorch GPU / 3D 医学影像 MONAI / LoRA（`L2`）以及多文件 `git worktree` 深磨能力（`L3`）；
- **全过程**用单写者防篡改控制面、Blum-Hardt Ladder 量化回传、MLE-STAR 模块消融、数据极限雷达（`CeilingMonitor`）和**不可逆单次核销锁箱（Single-Reveal Confirmation）**兜底——让你既能把模型磨到数据极限，又绝不把验证集和外部测试集刷烂。

---

## 30 秒快速上手

### 方式一：DeepSeek Harness（DSH）插件 / Coding Agent Skill（推荐）

```bash
# DeepSeek Harness (dsh) 一行安装（零构建 ESM 插件）
dsh plugin add https://github.com/iridyne/hodos

# 或安装到任意支持 AgentSkills 的编码助手（Claude Code / Codex / Cursor）
npx skills add https://github.com/iridyne/hodos
```

装好后，直接把下面这句话发给你的 Agent 即可开跑：

> `请调用 hodos 技能，先对这个临床队列做防泄漏自检并跑出 L1 基线与模态价值对比；观察 CeilingMonitor 确认仍有空间后，再升级到 L2/L3 深度打磨。`

### 方式二：独立 Python CLI 与代码库

`Hodos` 核心开箱即跑，**无需任何私有依赖**，仅依赖 `numpy`、`scipy`、`scikit-learn`、`pyyaml`（实测兼容 Python 3.11–3.14）；深度学习与 3D 医学影像库设为纯可选扩展：

```bash
# 核心版（L1 探索、8 项反作弊红队、数据极限雷达、冻结与单次终验，零重依赖）
pip install git+https://github.com/iridyne/hodos.git

# 可选深度攻坚版（PyTorch MPS/CUDA + MONAI 3D 医学影像 + PEFT/LoRA + timm + nibabel）
pip install "hodos[deep] @ git+https://github.com/iridyne/hodos.git"

# 本地 60 秒一键体验全流程（无需外部数据，含单次核销二次拒访实演）
python examples/quickstart_demo.py
```

### 60 秒真实运行演示（8/8 红队自检 → L1 探索 → 数据极限雷达 → 单次核销与二次拦截）

<p align="center">
  <img src="docs/assets/demo.gif" alt="Hodos 60 秒实跑演示：8/8 反作弊自检、L1 基线探索、CeilingMonitor 数据极限雷达、单次核销终验与永久拦截第二次解封" width="88%"/>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/iridyne/hodos/blob/main/examples/hodos_60s_demo.ipynb"><b>▶ 在 Google Colab 中一键免安装运行这份 60 秒实演</b></a> ·
  <a href="examples/quickstart_demo.py">查看演示源码</a>
</p>

---

## 系统架构

```mermaid
flowchart LR
    DATA["Discovery 探索池 (.npz) + 只读 3D 影像清单 volume_ref"] --> INIT["init 与 redteam（8 项防泄漏/反作弊红队）"]
    INIT --> L1["L1 快速地板（CPU · 严守 EPV >= 5 · 模态性价比）"]
    L1 --> L2["L2 深度建模（PyTorch MPS/CUDA · MIL · MONAI · LoRA）"]
    L2 --> L3["L3 多文件 Worktree 深磨（check-local 0 预算预检 · 分离提交评测）"]
    L3 --> FEEDBACK["抗验证侵蚀反馈（Blum-Hardt Ladder 分档 + MLE-STAR 模块消融）"]
    FEEDBACK -. "单写者只读账本（AUDIT_TRAIL.json）" .-> RADAR["CeilingMonitor 数据极限雷达（Delta-MDE · 跨族收敛 · kNN BER · 随时有效检验）"]
    RADAR -- "绿灯继续 / 黄灯升档" --> L3
    RADAR -- "红灯：已触及数据极限" --> FREEZE["freeze 预冻结（Merkle SHA-256 · CONTRACT.json · DECISION_BRIEF.md）"]
    FREEZE --> CONFIRM["confirm 单次核销终验（1 次性不可逆锁箱 · Romano-Wolf Max-T）"]
```

从 `L1` 到 `L3` 的每一次真实评估（包括 `--fast-screen-folds` 快筛淘汰和单折消融），都由 Agent 无权触碰的**单写者控制面** 1:1 写入 `frontier.sqlite` 与 `AUDIT_TRAIL.json`，从架构根源杜绝类似 `CORAL #288` 的评分文件篡改漏洞。

---

## 渐进式自由度阶梯（`L1 → L2 → L3`）

临床建模在早期最怕过度复杂，在后期最怕束手束脚。`Hodos` 用三级阶梯配**递增认识论税（Escalating Epistemic Toll）**覆盖全程：

| 级别 | 探索自由度 | 硬件与技术栈 | 复杂度与防过拟合闸门 | 适用阶段 |
|---|---|---|---|---|
| **`L1` 快速地板** | 单文件表格 / 3D 切片袋 MIL（`hodos run`） | 纯 CPU（`numpy` / `scipy` / `sklearn`，零重依赖） | Harrell / Riley 精确 EPV 下限（$E/p \ge 5$）+ 校准斜率 + 临床成本收益 | 几分钟摸清纯临床基线与各影像/化验模态到底值不值钱 |
| **`L2` 深度建模** | 单工作区 PyTorch MIL / 纵向 Siamese-Delta / `volume_ref`（`TorchMILWorker`） | 原生支持 **Apple Silicon MPS**、**Windows CUDA** 与 Linux CUDA（可选 `hodos[deep]`） | **三合一神经网络闸门**：冻结/可训练参数分离审计 + 训练-折外过拟合差值闸门 + 校准闸门 + **相对 `L1` 地板的显著增益税** | 解锁 GPU 神经表征、MONAI 3D 变换与 PEFT/LoRA，同时避免 EPV 误杀冻结大模型 |
| **`L3` 多文件深磨** | 多文件 `git worktree` 泳道（`hodos grind` + `hodos check-local`） | 30 行统一 `SandboxProvider`（Mac MPS / Win CUDA 原生执行 + Linux/WSL2 `--network=none --read-only --gpus` Docker 容器） | 分离提交评测 + `hodos_entry.py` SHA-256 校验 + 全目录 AST 安全扫描 + **MLE-STAR 消融** + **Blum-Hardt Ladder** + **`CeilingMonitor`** | 后期冲刺数据上限：自由度比肩 `CORAL`，诚实度与极限诊断远超通用搜索框架 |

---

## 和同类工具差在哪里

| 核心能力 | 手工脚本交叉验证 | 通用 AutoML | 开放式 Agent 搜索（`CORAL` / `MLE-STAR`） | **`Hodos v1.0`** |
|---|---:|---:|---:|---:|
| **不可逆单次核销终验 + Merkle 代码树校验** | 手动 | 无 | 无 | **内置硬锁** |
| **单写者防篡改账本（免疫 `CORAL #288`）** | 无 | 本地 | Agent 可写状态目录 | **架构级免疫** |
| **零预算合成数据预检（`hodos check-local`）** | 手动 | 无 | 调试即消耗真实评估 | **内置（0 预算）** |
| **面向 PROBAST+AI / TRIPOD+AI 的 1:1 试错总账（$M$）** | 极少记录 | 部分 | 分散 | **原生 `AUDIT_TRAIL.json`** |
| **抗验证集侵蚀反馈（Ladder 分档 + 模块消融）** | 裸 6 位小数 | 裸小数 | 裸小数（9–13% 泛化落差） | **内置** |
| **数据极限雷达与随时有效停止判据（`CeilingMonitor`）** | 拍脑袋 | 靠超时 | 容易陷入无限过拟合爬山 | **内置（红黄绿三态灯）** |
| **跨平台 GPU（Mac MPS + Windows CUDA + Linux Docker）** | 手动 | 部分 | `srt` 不支持 Windows | **统一 `SandboxProvider`** |

---

## 五层运行时防线与 22 篇文献底座

> **独立子研究目录**：[`research/2026-12-16_validation_erosion_and_epistemic_defense/`](./research/2026-12-16_validation_erosion_and_epistemic_defense/README.md) — 收录 **22 篇一手核心文献（28 条可直接用于论文写作的 BibTeX）**（[`literature_matrix.md`](./research/2026-12-16_validation_erosion_and_epistemic_defense/literature_matrix.md)、[`mechanisms_and_hodos_mapping.md`](./research/2026-12-16_validation_erosion_and_epistemic_defense/mechanisms_and_hodos_mapping.md)、[`bibliography.bib`](./research/2026-12-16_validation_erosion_and_epistemic_defense/bibliography.bib)）。

`Hodos` 把 **TRIPOD+AI (2024)**（*BMJ*）、**CLAIM (2024)**（*Radiology: AI*）、**PROBAST+AI (2025)**（*BMJ*）和 **FDA GMLP 原则 4** 编译为**可执行代码闸门**，而不是靠自觉勾选的纸面清单：

| 运行时防线 | 一手理论与监管依据 | `Hodos` 落地机制 |
|---|---|---|
| **1. 物理锁箱与单次核销防火墙** | FDA GMLP Principle 4, PROBAST+AI (2025), Romano & Wolf (*JASA* 2005) | `hodos confirm` 在读取锁箱标签**之前**完成 Merkle SHA-256 双源核验并落盘不可逆消费回执，输出患者聚类自助法置信区间与 Studentized Romano-Wolf Max-$T$ 多重检验校正 $p$ 值。 |
| **2. 患者级嵌套隔离与反作弊免疫** | Varma & Simon (*BMC Bioinf.* 2006), Cawley & Talbot (*JMLR* 2010), CLAIM (2024) | 患者/中心分组内外嵌套折、标签盲化数据包、折级只读 `load_volume`、8 项红队探针（AST 禁外网与 `torch.load(..., weights_only=False)`、确定性复现、批不变性、模态消融）与单写者控制面。 |
| **3. 分层容量、过拟合与校准闸门** | Riley et al. (*BMJ* 2020), Van Calster et al. (*BMC Med.* 2019), Feng et al. (*Biometrics* 2021) | `L1` 严守精确 EPV；`L2`/`L3` 区分冻结骨干与可训练参数，叠加 **Train-vs-OOF 过拟合差值闸门**、校准斜率闸门与相对 `L1` 的递增认识论税。 |
| **4. 抗侵蚀量化反馈与 1:1 透明记账** | Dwork et al. (*Science* 2015), Blum & Hardt (*ICML* 2015), Gossmann (*SIAM* 2021), MLE-STAR (*NeurIPS* 2025) | 改代码先跑 0 预算 `check-local`；真实探索池每次触摸（含快筛淘汰）1:1 记入 `AUDIT_TRAIL.json`；向 Agent 回传 **Ladder 分档 + 模块消融归因**而非精确小数。 |
| **5. 数据极限雷达与随时有效停止尺** | Nadeau & Bengio (*MLJ* 2003), Renggli et al. (*NeurIPS* 2021 FeeBee), Ramdas (*Stat. Sci.* 2023), Grünwald (*JRSS-B* 2024) | `CeilingMonitor` 综合 80% 功效最小可检出效应 $\Delta_{\text{MDE}}$、跨模型族 OOF 相关性收敛、集成残差增益、患者分组 $k$NN 贝叶斯误差下界与随时有效无效性 e-process，亮出红黄绿灯。 |

---

## 完整 7 步实战工作流

```bash
# 1. 初始化工作区并校验证据池与锁定终验池的哈希 / 患者分组 / volume_ref 零重叠
hodos init --spec search_spec.yaml --workdir ./runs/my_study

# 2. 运行 8 项反作弊、AST、自由度偷渡、weights_only 与环境变量清洗红队自检
hodos redteam --workdir ./runs/my_study

# 3. 早期快速探索（L1 纯 CPU 基线与多模态增量价值定位）
hodos run --workdir ./runs/my_study --worker template --max-evals 16

# 4. 查看探索树、双轨帕累托冠军与 CeilingMonitor 数据极限红绿灯
hodos tree --workdir ./runs/my_study

# 5. 后期深度打磨（先 0 预算合成预检，再启 L3 多文件 git worktree 冲刺）
hodos check-local --workdir ./runs/my_study --lane lane_repr
hodos grind --workdir ./runs/my_study --lanes 2 --sprints 1 --sprint-budget 3 --worker builtin --sandbox auto

# 6. 终验前预冻结（导出 CONTRACT.json、DECISION_BRIEF.md、AUDIT_TRAIL.json 与 Merkle 代码快照）
hodos freeze --workdir ./runs/my_study --node <selected_node_id> --out ./containers/frozen_candidate

# 7. 单次核销锁定终验（全课题仅执行 1 次；读标签前先落盘不可逆核销回执）
hodos confirm --workdir ./runs/my_study --container ./containers/frozen_candidate --n-boot 2000
```

> 在仓库源码目录或 `dsh` 插件目录直接运行且未 `pip install` 时，把上面的 `hodos` 替换为 `python3 skills/hodos/scripts/hodos_run.py` 即可，无需手动设置 `PYTHONPATH`。

---

## Hodos 不做什么

把边界说透，比夸大宣传更有用：

- **救不了本身没有生物学信号的队列**：如果特征和影像里本来就缺乏预测信号，`CeilingMonitor` 会早早亮起红灯，明确提醒你补数据或换模态，而不是陪你硬刷验证集。
- **不允许第二次打开锁定测试集**：`hodos confirm` 一旦写入不可逆核销回执，对同一锁箱测试池的二次调用会被永久拒绝。
- **不替代独立的外部多中心/前瞻临床验证**：`Hodos` 守住的是建模探索期与单次内部/外部锁箱确认期的统计纪律；真正进入临床部署仍需符合 TRIPOD+AI 与监管审批的独立验证。

---

## 研究档案与 `iridyne` 生态

- [`research/2026-12-16_validation_erosion_and_epistemic_defense/`](./research/2026-12-16_validation_erosion_and_epistemic_defense/README.md) — 临床验证集侵蚀与防过拟合 22 篇一手文献综述与论文级 `bibliography.bib`。
- [`research/2026-12-16_deep_grind_architecture/evidence_dossier.md`](./research/2026-12-16_deep_grind_architecture/evidence_dossier.md) — `L1 → L2 → L3` 深度打磨架构一手调研档案（对标 `MONAI 1.6.2`、`nnU-Net v2`、`CORAL v0.7.21`、`MLE-STAR`、`AIRA-Dojo`、`TorchMIL`）。

隶属 **`iridyne`** 古希腊认识论工程工具系列：
- **`Akribeia`（ἀκρίβεια）** — Agent Harness 实证科学与控制下沉（Control Descent）
- **`Hodos`（ὁδός）** — 临床多模态渐进探索、后期深磨、数据极限雷达与单次核销终验
- **`Kanon`（κανών）** — 配套临床方法学规范与发表治理库（检测到时自动协同，不装也可 100% 独立运行 `Hodos`）

---

## 引用

如果 `Hodos` 或本仓库的验证集侵蚀文献综述帮助了你的临床 AI 研究或论文，欢迎引用：

```bibtex
@software{hodos2026,
  title   = {Hodos: Evidence-Gated Multimodal Discovery, Progressive L1--L3 Deep Grinding, and Single-Reveal Confirmation for Clinical Prediction},
  author  = {{Hodos Contributors}},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/iridyne/hodos},
  license = {Apache-2.0}
}
```

---

## 参与贡献与开源协议

欢迎提交 Issue、临床新配方（`L2`/`L3`）或 PR，详见 [CONTRIBUTING.md](./CONTRIBUTING.md) 与 [CHANGELOG.md](./CHANGELOG.md)。提交前请运行独立模式完整测试：

```bash
PYTHONPATH=src pytest tests/ -q
```

本项目基于 [Apache License 2.0](./LICENSE) 开源。

<details>
<summary>Star History</summary>
<p align="center">
  <a href="https://star-history.com/#iridyne/hodos&Date">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=iridyne/hodos&type=Date&theme=dark" />
      <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=iridyne/hodos&type=Date" />
      <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=iridyne/hodos&type=Date" />
    </picture>
  </a>
</p>
</details>
