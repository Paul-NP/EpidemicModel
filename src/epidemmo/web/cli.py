import argparse
import webbrowser
from threading import Timer

def main():
    try:
        import uvicorn
        from epidemmo.web.server import app
    except ImportError:
        print("Зависимости редактора не установлены.")
        print("Выполните: pip install 'epidemmo[editor]'")
        return

    parser = argparse.ArgumentParser(description="Запуск визуального редактора epidemmo")
    parser.add_argument("--host", default="127.0.0.1", help="Хост сервера")
    parser.add_argument("--port", type=int, default=8000, help="Порт сервера")
    parser.add_argument("--no-browser", action="store_true", help="Не открывать браузер автоматически")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        Timer(1.5, lambda: webbrowser.open(url)).start()

    print(f"Редактор epidemmo запущен на {url}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")