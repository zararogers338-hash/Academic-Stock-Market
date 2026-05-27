# ai_engine.py
# Academic Stock Market System v4 - AI Analysis Engine
# 支持: OpenAI API / 本地GGUF / Ollama

import tempfile
import os
import json
import subprocess
import platform
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    import streamlit as st
    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False

try:
    from llama_cpp import Llama
    HAS_LLAMA = True
except ImportError:
    HAS_LLAMA = False
    Llama = None

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    OpenAI = None


# ==================== Ollama 集成 ====================

@dataclass
class OllamaModel:
    """Ollama 模型信息"""
    name: str
    size: str
    modified: str
    digest: str
    
    def __str__(self):
        return f"{self.name} ({self.size})"


class OllamaClient:
    """
    Ollama 客户端
    
    用于与本地 Ollama 服务交互，支持：
    - 检查服务状态
    - 列出已安装模型
    - 拉取新模型
    - 删除模型
    - 聊天/生成
    """
    
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url.rstrip("/")
        self.timeout = 300  # 5分钟超时（用于长生成）
    
    def is_available(self) -> bool:
        """检查 Ollama 服务是否可用"""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except:
            return False
    
    def get_version(self) -> Optional[str]:
        """获取 Ollama 版本"""
        try:
            resp = requests.get(f"{self.base_url}/api/version", timeout=5)
            if resp.status_code == 200:
                return resp.json().get("version", "未知")
        except:
            pass
        return None
    
    def list_models(self) -> List[OllamaModel]:
        """列出所有已安装的模型"""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                models = []
                for m in data.get("models", []):
                    models.append(OllamaModel(
                        name=m.get("name", ""),
                        size=self._format_size(m.get("size", 0)),
                        modified=m.get("modified_at", "")[:10],
                        digest=m.get("digest", "")[:12]
                    ))
                return models
        except Exception as e:
            print(f"列出模型失败: {e}")
        return []
    
    def _format_size(self, size_bytes: int) -> str:
        """格式化文件大小"""
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if size_bytes < 1024:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024
        return f"{size_bytes:.1f} PB"
    
    def pull_model(self, model_name: str, progress_callback=None) -> Tuple[bool, str]:
        """
        拉取模型
        
        Args:
            model_name: 模型名称（如 llama3.2, qwen2.5, deepseek-r1 等）
            progress_callback: 进度回调函数 callback(status, progress)
        
        Returns:
            (成功与否, 消息)
        """
        try:
            resp = requests.post(
                f"{self.base_url}/api/pull",
                json={"name": model_name, "stream": True},
                stream=True,
                timeout=self.timeout
            )
            
            if resp.status_code != 200:
                return False, f"请求失败: HTTP {resp.status_code}"
            
            last_status = ""
            for line in resp.iter_lines():
                if line:
                    try:
                        data = json.loads(line)
                        status = data.get("status", "")
                        
                        if "completed" in data and "total" in data:
                            progress = data["completed"] / data["total"] * 100
                            if progress_callback:
                                progress_callback(status, progress)
                        elif progress_callback:
                            progress_callback(status, -1)
                        
                        last_status = status
                        
                        if data.get("error"):
                            return False, data["error"]
                    except json.JSONDecodeError:
                        continue
            
            return True, f"模型 {model_name} 拉取成功"
            
        except requests.exceptions.Timeout:
            return False, "拉取超时，请检查网络"
        except Exception as e:
            return False, f"拉取失败: {str(e)}"
    
    def delete_model(self, model_name: str) -> Tuple[bool, str]:
        """删除模型"""
        try:
            resp = requests.delete(
                f"{self.base_url}/api/delete",
                json={"name": model_name},
                timeout=30
            )
            if resp.status_code == 200:
                return True, f"模型 {model_name} 已删除"
            else:
                return False, f"删除失败: HTTP {resp.status_code}"
        except Exception as e:
            return False, f"删除失败: {str(e)}"
    
    def chat(self, model: str, messages: List[Dict], 
             temperature: float = 0.7, 
             max_tokens: int = 2048,
             stream: bool = False) -> str:
        """
        聊天接口
        
        Args:
            model: 模型名称
            messages: 消息列表 [{"role": "user", "content": "..."}]
            temperature: 温度参数
            max_tokens: 最大生成token数
            stream: 是否流式输出
        
        Returns:
            模型响应文本
        """
        try:
            payload = {
                "model": model,
                "messages": messages,
                "stream": stream,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            }
            
            if stream:
                return self._chat_stream(payload)
            else:
                resp = requests.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=self.timeout
                )
                
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("message", {}).get("content", "")
                else:
                    return f"错误: HTTP {resp.status_code}"
                    
        except requests.exceptions.Timeout:
            return "错误: 请求超时"
        except Exception as e:
            return f"错误: {str(e)}"
    
    def _chat_stream(self, payload: dict):
        """流式聊天（生成器）"""
        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                stream=True,
                timeout=self.timeout
            )
            
            for line in resp.iter_lines():
                if line:
                    try:
                        data = json.loads(line)
                        content = data.get("message", {}).get("content", "")
                        if content:
                            yield content
                        if data.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            yield f"\n错误: {str(e)}"
    
    def generate(self, model: str, prompt: str, 
                 temperature: float = 0.7,
                 max_tokens: int = 2048) -> str:
        """
        生成接口（非对话模式）
        """
        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens
                    }
                },
                timeout=self.timeout
            )
            
            if resp.status_code == 200:
                return resp.json().get("response", "")
            else:
                return f"错误: HTTP {resp.status_code}"
                
        except Exception as e:
            return f"错误: {str(e)}"


# ==================== 推荐模型列表 ====================

RECOMMENDED_OLLAMA_MODELS = {
    "通用对话": [
        ("llama3.2:3b", "Meta Llama 3.2 3B - 轻量快速"),
        ("llama3.2:1b", "Meta Llama 3.2 1B - 极速响应"),
        ("llama3.1:8b", "Meta Llama 3.1 8B - 平衡性能"),
        ("gemma2:9b", "Google Gemma 2 9B - 高质量"),
        ("mistral:7b", "Mistral 7B - 经典模型"),
        ("phi3:3.8b", "Microsoft Phi-3 3.8B - 小而强"),
    ],
    "中文优化": [
        ("qwen2.5:7b", "阿里通义千问 2.5 7B - 中文强"),
        ("qwen2.5:3b", "阿里通义千问 2.5 3B - 中文轻量"),
        ("qwen2.5:14b", "阿里通义千问 2.5 14B - 中文旗舰"),
        ("yi:6b", "零一万物 Yi 6B - 中文优秀"),
        ("glm4:9b", "智谱 GLM-4 9B - 中文专业"),
    ],
    "代码/推理": [
        ("deepseek-r1:7b", "DeepSeek R1 7B - 推理增强"),
        ("deepseek-r1:14b", "DeepSeek R1 14B - 推理旗舰"),
        ("deepseek-coder:6.7b", "DeepSeek Coder 6.7B - 代码专精"),
        ("codellama:7b", "Code Llama 7B - Meta代码"),
        ("qwen2.5-coder:7b", "通义千问 Coder 7B - 代码中文"),
    ],
    "大型模型 (需要较多显存)": [
        ("llama3.1:70b", "Meta Llama 3.1 70B - 顶级性能"),
        ("qwen2.5:72b", "通义千问 2.5 72B - 中文顶级"),
        ("deepseek-r1:70b", "DeepSeek R1 70B - 推理顶级"),
        ("mixtral:8x7b", "Mixtral 8x7B MoE - 专家混合"),
    ]
}


def get_ollama_install_instructions() -> str:
    """获取 Ollama 安装说明"""
    system = platform.system()
    
    if system == "Windows":
        return """
## Windows 安装 Ollama

1. **下载安装包**
   访问 https://ollama.com/download/windows
   
2. **运行安装程序**
   双击下载的 OllamaSetup.exe

3. **验证安装**
   打开命令提示符，输入: `ollama --version`

4. **启动服务**
   安装后服务会自动启动，也可以运行: `ollama serve`
"""
    elif system == "Darwin":  # macOS
        return """
## macOS 安装 Ollama

1. **使用 Homebrew 安装（推荐）**
   ```bash
   brew install ollama
   ```
   
   或下载安装包: https://ollama.com/download/mac

2. **启动服务**
   ```bash
   ollama serve
   ```

3. **验证安装**
   ```bash
   ollama --version
   ```
"""
    else:  # Linux
        return """
## Linux 安装 Ollama

1. **一键安装**
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ```

2. **启动服务**
   ```bash
   ollama serve
   ```
   
   或使用 systemd:
   ```bash
   sudo systemctl start ollama
   ```

3. **验证安装**
   ```bash
   ollama --version
   ```
"""


# ==================== 本地 GGUF 支持 ====================

def load_local_llama(path: str, n_ctx: int, n_gpu_layers: int):
    """加载本地GGUF模型"""
    if not HAS_LLAMA:
        raise ImportError("llama-cpp-python 未安装")
    
    if HAS_STREAMLIT:
        @st.cache_resource
        def _load(path, n_ctx, n_gpu_layers):
            return Llama(model_path=path, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, verbose=False)
        return _load(path, n_ctx, n_gpu_layers)
    else:
        return Llama(model_path=path, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, verbose=False)


# ==================== 统一调用接口 ====================

def call_ai(prompt: str, mode: str = "api", **kwargs) -> str:
    """
    统一 AI 调用接口
    
    Args:
        prompt: 输入提示词
        mode: 模式 ("api", "local", "ollama")
        **kwargs: 其他参数
    
    Returns:
        AI 响应文本
    """
    temperature = kwargs.get("temperature", 0.7)
    
    # ===== Ollama 模式 =====
    if mode == "ollama":
        if not HAS_REQUESTS:
            return "错误：requests 库未安装。请运行 pip install requests"
        
        ollama_url = kwargs.get("ollama_url", "http://localhost:11434")
        ollama_model = kwargs.get("ollama_model")
        
        if not ollama_model:
            return "错误：请选择 Ollama 模型"
        
        client = OllamaClient(ollama_url)
        
        if not client.is_available():
            return f"错误：无法连接到 Ollama 服务 ({ollama_url})。请确保 Ollama 正在运行。"
        
        messages = [{"role": "user", "content": prompt}]
        return client.chat(
            model=ollama_model,
            messages=messages,
            temperature=temperature,
            max_tokens=kwargs.get("max_tokens", 2048)
        )
    
    # ===== 本地 GGUF 模式 =====
    elif mode == "local":
        if not HAS_LLAMA:
            return "错误：llama-cpp-python 未安装。请运行 pip install llama-cpp-python"
        
        gguf_file = kwargs.get("gguf_file")
        model_path = None
        
        if gguf_file:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".gguf") as tmp:
                tmp.write(gguf_file.getvalue())
                model_path = tmp.name
        else:
            model_path = kwargs.get("gguf_path")
        
        if not model_path:
            return "错误：请提供 GGUF 模型文件或路径"

        try:
            llm = load_local_llama(
                model_path, 
                kwargs.get("n_ctx", 2048), 
                kwargs.get("n_gpu_layers", 0)
            )
            output = llm(
                prompt,
                max_tokens=2048,
                temperature=temperature,
                stop=["</s>", "\n\n\n"],
                echo=False
            )
            response = output["choices"][0]["text"].strip()
        except Exception as e:
            response = f"本地 GGUF 推理失败: {str(e)}"
        finally:
            if gguf_file and model_path and os.path.exists(model_path):
                try:
                    os.unlink(model_path)
                except:
                    pass
        return response
    
    # ===== API 模式 =====
    else:
        if not HAS_OPENAI:
            return "错误：openai 库未安装。请运行 pip install openai"
        
        api_key = kwargs.get("api_key")
        if not api_key:
            return "错误：请提供 API Key"
        
        try:
            client = OpenAI(
                api_key=api_key,
                base_url=kwargs.get("api_base", "https://api.openai.com/v1")
            )
            
            resp = client.chat.completions.create(
                model=kwargs.get("model_name", "gpt-3.5-turbo"),
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=2048
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return f"API 调用失败: {str(e)}"


# ==================== 分析提示词生成 ====================

def generate_analysis_prompt(df, analysis_type: str, custom_query: str = "", 
                             predictions: dict = None, trend_analysis: dict = None) -> str:
    """生成分析提示词"""
    stats = df.describe().to_string() if len(df) > 0 else "无数据"
    recent = df.tail(5).to_string() if len(df) >= 5 else df.to_string()
    
    base_prompt = f"""你是一位学术计量学专家，正在分析一个研究领域的"学术股市"指数数据。

## 数据概览
- 记录数：{len(df)}
- 时间范围：{df['date'].min() if 'date' in df.columns else 'N/A'} 至 {df['date'].max() if 'date' in df.columns else 'N/A'}

## 统计摘要
{stats}

## 最近数据
{recent}

## 指标说明
- **NQ (创新活力指数)**: 反映领域创新程度，高值表示原创性强
- **DJ (研究稳健指数)**: 反映研究成熟度，高值表示方法论稳定
- **CPH (跟风泡沫指数)**: 反映跟风程度，高值表示领域过热
- **AVI (波动强度指数)**: 反映领域变化速度
- **AMI (动量指标)**: 反映发展加速度
- **AFGI (恐惧贪婪指数)**: 综合情绪指标
- **total (综合指数)**: 加权综合评估

"""
    
    if analysis_type == "trend":
        return base_prompt + "请分析该领域的发展趋势，包括短期、中期走向和关键转折点。"
    elif analysis_type == "prediction":
        return base_prompt + f"预测结果：{predictions}\n趋势分析：{trend_analysis}\n请解读预测结果并给出建议。"
    elif analysis_type == "comprehensive":
        return base_prompt + "请提供综合分析报告，包括状态评估、趋势判断、风险提示和研究建议。"
    else:
        return base_prompt + f"用户问题：{custom_query}"
