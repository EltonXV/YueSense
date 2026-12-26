from PySide6.QtCore import QThread, Signal

from .service import Cancelled


class Job(QThread):
    progress = Signal(str, int)

    def __init__(self, operation, *args):
        super().__init__()
        self.operation = operation
        self.args = args
        self.result = None
        self.error = ""

    def run(self):
        try:
            self.result = self.operation(*self.args, self.progress.emit, self.isInterruptionRequested)
        except Cancelled:
            pass
        except PermissionError:
            self.error = "无法访问文件。请检查权限，或将文件移至本地可读目录。"
        except (ValueError, FileNotFoundError) as exc:
            self.error = str(exc) if isinstance(exc, ValueError) else "文件已移动或安装不完整，请重新选择。"
        except OSError as exc:
            self.error = f"无法读写音频或启动引擎，请检查磁盘空间及安装文件（{exc.errno}）。"
        except Exception as exc:
            self.error = f"处理失败，请换一段音频或切换模型重试（{type(exc).__name__}）。"
