# Architecture / 系统架构

## English

Academic Stock Market is organized as a Streamlit application with independent analytic modules.

Data flow:

```text
Uploaded files
  -> data_parser.py
  -> indices_calculator.py
  -> charts / predictors / AI prompts
  -> counterfactual engine
  -> epistemic integrity layer
  -> UI and export reports
```

The core app is `main.py`. It manages Streamlit session state, sidebar controls, file upload, data parsing, visualization options, prediction options, AI backend selection, and tab rendering.

## 中文

Academic Stock Market 是一个由多个独立分析模块组成的 Streamlit 应用。

数据流：

```text
上传文件
  -> data_parser.py
  -> indices_calculator.py
  -> 图表 / 预测器 / AI 提示词
  -> 反事实引擎
  -> 认识论完整性层
  -> UI 和导出报告
```

核心入口是 `main.py`。它负责 Streamlit 会话状态、侧边栏、文件上传、数据解析、可视化选项、预测选项、AI 后端选择和页面渲染。
