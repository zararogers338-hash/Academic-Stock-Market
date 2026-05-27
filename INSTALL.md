# Installation / 安装说明

## English

Recommended environment:

- Python 3.9 - 3.11
- Windows, Linux, or macOS
- A modern browser
- Optional: Ollama, OpenAI-compatible API, or local GGUF backend for AI interpretation

Install:

```bash
git clone https://github.com/zararogers338-hash/Academic-Stock-Market.git
cd Academic-Stock-Market
python -m venv .venv
```

Windows:

```bat
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run main.py
```

Linux/macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run main.py
```

Then open the local Streamlit URL in your browser.

## 中文

推荐环境：

- Python 3.9 - 3.11
- Windows、Linux 或 macOS
- 现代浏览器
- 可选：Ollama、OpenAI-compatible API 或本地 GGUF 后端，用于 AI 解读

安装：

```bash
git clone https://github.com/zararogers338-hash/Academic-Stock-Market.git
cd Academic-Stock-Market
python -m venv .venv
```

Windows：

```bat
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run main.py
```

Linux/macOS：

```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run main.py
```

随后在浏览器打开 Streamlit 输出的本地地址。

## Optional AI Backends / 可选 AI 后端

- Ollama: run `ollama serve`, pull a model, then select Ollama mode in the sidebar.
- API: enter API key and OpenAI-compatible base URL in the sidebar.
- GGUF: configure a local GGUF / llama.cpp style environment if available.

## Basic verification / 基础检查

```bash
python selfcheck.py
python smoke_test.py
```
