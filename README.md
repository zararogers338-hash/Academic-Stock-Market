# 🧠📈 Academic Stock Market v5.1 / 学术股市 v5.1

![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![UI](https://img.shields.io/badge/UI-Streamlit-red.svg)
![Status](https://img.shields.io/badge/Status-Open%20Source%20Preview-orange.svg)
![Language](https://img.shields.io/badge/Language-ZH%20%7C%20EN-purple.svg)

**Academic Stock Market** is a cross-disciplinary research-field observation platform. It treats academic fields as complex market-like systems and converts bibliometric signals - papers, citations, review ratios, empirical ratios, author turnover, citation concentration, social buzz, and field duration - into interpretable composite indices, charts, forecasts, counterfactual analyses, and epistemic-audit reports.

**学术股市** 是一个跨学科的学术场观测平台。它把学术研究领域理解为一种类似金融市场的复杂系统，并将论文数量、引用量、综述比例、实证比例、作者流动、引用集中度、社会热度、领域持续时间等文献计量信号转化为可解释的综合指数、图表、预测、反事实分析与认识论审计报告。

> **核心判断 / Core Judgment**  
> **我的判断就是，从技术上来看，学术场本质上就是华尔街。**  
> My judgment is that, from a technical perspective, the academic field is essentially Wall Street.

This sentence is the philosophical and technical metaphor behind the project: research areas can accumulate hype, liquidity, bubbles, volatility, momentum, fragility, herd behavior, delayed correction, and structural risk. The system does not claim that academia is literally a stock exchange; it uses market mechanics as a model for observing knowledge production.

这句话是本项目的哲学隐喻和技术出发点：一个研究领域同样会出现热度、流动性、泡沫、波动、动量、脆弱性、羊群效应、滞后修正和结构性风险。系统并不是说学术界字面意义上等于股票交易所，而是用金融市场的技术语言来观察知识生产系统。

---

## What is this? / 这是什么？

Academic Stock Market is **not** a normal stock market app, and it is **not** a tool for buying financial assets. It is a research analytics workbench for asking questions such as:

学术股市 **不是普通股票软件**，也 **不是投资工具**。它是一个研究分析工作台，用来回答类似下面的问题：

- Is a research field growing through real innovation or through citation/social hype?
- Is a discipline becoming robust, or only becoming louder?
- Are citations concentrated in a small elite cluster?
- Does a field show bubble-like behavior?
- Which time points are structurally fragile?
- Would the conclusion change if a key node were removed?
- Are the system's own conclusions supported by evidence, or should it refuse to answer?

中文理解：

- 一个研究领域是在真实创新，还是在靠引用和舆论热度膨胀？
- 一个学科是在变得扎实，还是只是在变得更热闹？
- 引用是否集中在少数核心群体手里？
- 一个方向是否出现了类似泡沫的现象？
- 哪些时间节点最脆弱？
- 如果移除某个关键节点，结论会不会被推翻？
- 系统自己的结论是否有足够证据支撑，还是应该拒答？

---

## Core Idea / 核心思想

The project maps academic-field dynamics into financial-market-style indices:

本项目把学术场的动态映射为类似金融市场的指数：

| Index | Meaning | 中文含义 |
|---|---|---|
| **NQ** | Innovation Vitality Index, analogous to NASDAQ | 创新活力指数，类似纳斯达克 |
| **DJ** | Research Robustness Index, analogous to Dow Jones | 研究稳健性指数，类似道琼斯 |
| **CPH** | Copy-Paste-Hype Index, a bubble / herd-behavior gauge | 复制粘贴与炒作指数，用于观察泡沫和羊群效应 |
| **AVI** | Academic Volatility Index | 学术波动率指数 |
| **AMI** | Academic Momentum Index | 学术动量指数 |
| **AFGI** | Academic Fear & Greed Index | 学术恐惧与贪婪指数 |
| **Total** | Weighted composite academic market index | 综合学术市场指数 |

The system then applies technical indicators, prediction methods, AI interpretation, counterfactual testing, and epistemic-integrity checks.

系统随后会叠加技术指标、预测方法、AI 解读、反事实测试，以及认识论完整性审计。

---

## Major Features / 主要功能

### 1. Multi-format data ingestion / 多格式数据导入

Supported input types include CSV, Excel, JSON, JSONL, TXT, BibTeX, Web of Science-style text, PDF, DOCX, and ZIP archives.

支持 CSV、Excel、JSON、JSONL、TXT、BibTeX、Web of Science 风格文本、PDF、DOCX 和 ZIP 压缩包。

### 2. Academic market indices / 学术市场指数

The system converts normalized bibliometric fields into NQ, DJ, CPH, AVI, AMI, AFGI, and a total composite index.

系统会把标准化后的文献计量数据转换为 NQ、DJ、CPH、AVI、AMI、AFGI 和综合指数。

### 3. K-line and advanced charts / K 线与高级图表

Built with Plotly and Streamlit. It includes candlestick-like charts, distributions, radar charts, correlation heatmaps, treemaps, waterfall charts, volatility cones, drawdown charts, and more.

基于 Plotly 和 Streamlit，支持类 K 线图、分布图、雷达图、相关热力图、树图、瀑布图、波动锥、回撤图等多种可视化。

### 4. Prediction and forecasting / 预测与趋势推演

Includes exponential smoothing, linear trend, momentum-based forecast, ARIMA-like forecast, ensemble prediction, Monte Carlo simulation, grey prediction, Markov-style prediction, and more.

包括指数平滑、线性趋势、动量预测、类 ARIMA 预测、集成预测、蒙特卡洛模拟、灰色预测、马尔可夫式预测等。

### 5. AI-native interpretation / AI 原生解读

Every major tab can call an AI backend to explain patterns and risks. Supported modes include:

每个主要页面都可以调用 AI 后端解释趋势和风险。支持：

- Ollama local models
- OpenAI-compatible APIs
- Local GGUF-style workflows

### 6. Counterfactual engine / 反事实引擎

The system can remove or perturb time-series nodes and observe how the academic market indices change. This helps reveal structural dependency, hidden fragility, and key turning points.

系统可以移除或扰动时间序列节点，然后观察学术市场指数如何变化。这可以帮助识别结构依赖、隐藏脆弱点和关键转折节点。

### 7. Epistemic integrity layer / 认识论完整性层

The platform is designed not only to output conclusions, but also to audit whether those conclusions deserve to exist.

这个平台不仅输出结论，还审计“这个结论是否配存在”。

It includes:

它包括：

- Unknowns panel / 不确定性面板
- Evidence strength scoring / 证据强度评分
- Model disagreement radar / 模型分歧雷达
- Metric fatigue detection / 指标疲劳检测
- Adversarial mode / 反对者模式
- Refusal engine / 拒答引擎
- Meta-consistency check / 跨模块一致性审计
- Time-rewind blind testing / 时间回放盲测
- System fragility map / 系统脆弱性地图
- Reasoning snapshot / 推理快照
- Self-check gate / 自检门控

---

## Architecture / 架构

```text
Input files
  ↓
data_parser.py
  ↓
indices_calculator.py
  ↓
Plotly charts + prediction engines + AI prompts
  ↓
Counterfactual engine + epistemic audit modules
  ↓
Streamlit dashboards + exportable reports
```

Main modules:

主要模块：

| Module | Purpose / 用途 |
|---|---|
| `main.py` | Streamlit UI entry / Streamlit 主界面 |
| `data_parser.py` | Multi-format file parsing / 多格式数据解析 |
| `indices_calculator.py` | Academic index computation / 学术指数计算 |
| `predictor.py` | Basic prediction methods / 基础预测方法 |
| `advanced_predictor.py` | Advanced prediction algorithms / 高级预测算法 |
| `ai_engine.py` | Ollama/API/GGUF backend abstraction / AI 后端抽象 |
| `ai_native.py` | Prompt builders and AI analysis helpers / AI 分析与提示词构造 |
| `counterfactual_engine.py` | What-if simulation / 反事实模拟 |
| `counterfactual_interpreter.py` | Natural language interpretation / 反事实自然语言解释 |
| `unified_output.py` | Epistemic audit orchestrator / 认识论审计编排器 |
| `system_health.py` | Meta-monitoring and self-check / 系统健康与自检 |
| `epistemic_ui.py` | Audit result UI rendering / 审计结果界面渲染 |

---

## Quick Start / 快速开始

Recommended Python version: **Python 3.9 - 3.11**.

推荐 Python 版本：**Python 3.9 - 3.11**。

```bash
pip install -r requirements.txt
streamlit run main.py
```

Windows users can also run:

Windows 用户也可以运行：

```bat
start.bat
```

Optional desktop-style launcher:

可选桌面窗口启动：

```bash
python launcher.py
```

---

## Example Data / 示例数据

A minimal sample dataset is included:

项目内置一个最小示例数据集：

```text
examples/sample_academic_field.csv
```

Required or inferred columns:

需要或可推断的列：

| Column | Meaning | 中文含义 |
|---|---|---|
| `date` | Time point | 时间点 |
| `p` | Paper count | 论文数量 |
| `c` | Citation count | 引用数量 |
| `r` | Review ratio | 综述比例 |
| `e` | Empirical ratio | 实证研究比例 |
| `g` | Citation concentration / Gini-like coefficient | 引用集中度 / 类 Gini 系数 |
| `n_new` | New author count | 新作者数量 |
| `x` | Social/media buzz | 社会或媒体热度 |
| `d` | Field duration or maturity duration | 领域持续时间或成熟度时间 |

---

## What this project is not / 本项目不是什么

This project is **not**:

本项目 **不是**：

- financial investment software / 金融投资软件
- a stock trading bot / 股票交易机器人
- a tool for ranking individual researchers / 个人学者排名工具
- a replacement for expert peer review / 专家同行评议的替代品
- a causal inference engine / 因果推断引擎
- a truth machine / 真理机器

It is an observation, modeling, visualization, and epistemic-audit platform.

它是一个观察、建模、可视化和认识论审计平台。

---

## Safety and Interpretation / 安全与解释边界

Academic Stock Market uses market metaphors to analyze research-field dynamics. All outputs should be treated as analytical signals, not final judgments.

学术股市使用金融市场隐喻来分析研究领域动态。所有输出都应该被视为分析信号，而不是最终裁决。

Important limitations:

重要限制：

- Index weights are heuristic.
- Input data quality strongly affects conclusions.
- The system does not prove causality.
- AI interpretations may be wrong.
- A high bubble-like score does not automatically mean a field is fake.
- A low robustness score does not automatically mean a field is useless.
- The system should not be used to attack individuals, institutions, or research communities.

---

## Documentation / 文档

- `docs/academic_stock_market_v5_manual.pdf` - original technical manual / 原始技术手册
- `docs/ARCHITECTURE.md` - system architecture / 系统架构
- `docs/METHODOLOGY.md` - methodology and formulas / 方法论与公式
- `docs/DATA_FORMATS.md` - input data format / 输入数据格式
- `docs/EPISTEMIC_INTEGRITY.md` - refusal, uncertainty, and audit logic / 拒答、不确定性与审计逻辑
- `docs/AI_BACKENDS.md` - Ollama, API, and GGUF notes / AI 后端说明
- `docs/SAFETY.md` - safe interpretation guide / 安全解释指南
- `docs/ROADMAP.md` - future improvements / 后续路线图

---

## License / 许可证

MIT License. See `LICENSE`.

MIT 许可证，见 `LICENSE`。

---

## Project Status / 项目状态

This is an open-source preview release. The system is intended for research, learning, exploratory analytics, and cross-disciplinary modeling. It has been cleaned for public release, but advanced AI features may require local models, Ollama, API keys, or additional setup.

这是一个开源预览版本。系统面向研究、学习、探索性分析和跨学科建模。项目已经过公开发布清理，但高级 AI 功能可能需要本地模型、Ollama、API Key 或额外配置。
