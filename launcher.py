# launcher.py - Desktop Launcher
import threading, subprocess, time, sys

def start_streamlit():
    subprocess.Popen([sys.executable, "-m", "streamlit", "run", "main.py",
        "--server.port=8501", "--server.headless=true",
        "--server.enableCORS=false", "--server.enableXsrfProtection=false"])

def main():
    threading.Thread(target=start_streamlit, daemon=True).start()
    print("Starting Academic Stock Market v5 / 正在启动学术股市系统 v5...")
    time.sleep(10)
    try:
        import webview
        webview.create_window("Academic Stock Market v5", "http://localhost:8501",
            width=1600, height=1000, resizable=True)
        webview.start()
    except ImportError:
        print("pywebview not installed, opening in browser / 浏览器模式")
        import webbrowser
        webbrowser.open("http://localhost:8501")
        while True: time.sleep(1)

if __name__ == "__main__": main()
