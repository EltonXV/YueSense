import os
from pathlib import Path
import sys
import tempfile
import time
from uuid import uuid4

from PySide6.QtCore import Qt, QSettings, QTimer, QUrl, QEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox
from PySide6.QtMultimedia import (QAudioInput, QAudioOutput, QMediaCaptureSession, QMediaDevices,
                                  QMediaFormat, QMediaPlayer, QMediaRecorder)

from .jobs import Job
from .service import Clip, FORMATS, MODELS, Runtime, convert, transcribe, export_text
from .view import Preferences, setup, MUTED


def clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


class Window(QMainWindow):
    def __init__(self, runtime=None, settings=None):
        super().__init__()
        self.runtime = runtime or Runtime.discover()
        self.prefs = settings or QSettings("YueSense", "Desktop")
        self.cores = os.cpu_count() or 1
        self.key = self.prefs.value("model", "q8_0")
        if self.key not in MODELS or not self.runtime.ready(self.key):
            self.key = next((k for k in MODELS if self.runtime.ready(k)), "q8_0")
        self.threads = min(self.cores, max(1, self.prefs.value("threads",6,type=int)))
        self.mic_id = self.prefs.value("mic","")
        self.vad = self.prefs.value("vad", "balanced")
        self.cache = {}
        self.cache_key = None
        self.workspace = tempfile.TemporaryDirectory(prefix="yuesense-", ignore_cleanup_errors=True)
        self.clip = self.job = self.pending = self.record_path = None
        self.closing = False
        self.metadata = {}
        self.player = QMediaPlayer(self)
        self.output = QAudioOutput(self)
        self.player.setAudioOutput(self.output)
        self.recorder = QMediaRecorder(self)
        self.session = QMediaCaptureSession(self)
        self.session.setRecorder(self.recorder)
        self.mic_input = None
        setup(self)
        self.player.positionChanged.connect(self.position)
        self.player.playbackStateChanged.connect(self.playback_changed)
        self.player.errorOccurred.connect(lambda *_:self.message("无法播放，请检查扬声器或耳机。", True))
        self.recorder.durationChanged.connect(lambda ms:self.rec_time.setText(clock(ms/1000)))
        self.recorder.errorOccurred.connect(self.record_error)
        self.recorder.recorderStateChanged.connect(self.record_state)
        self.editor.viewport().installEventFilter(self)
        self.refresh()
        self.text_changed()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Resize and obj is self.editor.viewport():
            for item, dy in ((self.note_icon, -18), (self.hint, 22)):
                item.move((obj.width()-item.width())//2, (obj.height()-item.height())//2+dy)
        return super().eventFilter(obj, event)

    def message(self, text="", error=False):
        self.notice.setStyleSheet("color:#A03F40;font-size:13px;" if error else MUTED)
        self.notice.setText(text)

    def confirm(self):
        if not self.editor.document().isModified():
            return True
        return QMessageBox.question(self, "保留转写结果", "当前文本尚未导出，确定要放弃这些内容吗？",
                                    QMessageBox.Yes|QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def busy(self):
        return self.job is not None or self.record_path is not None

    def refresh(self):
        ready = self.runtime.ready(self.key)
        active = self.working if self.job else self.recording if self.record_path else self.loaded if self.clip else self.welcome
        for page in (self.working,self.recording,self.loaded,self.welcome):
            page.setVisible(page is active)
        self.panel.empty = active is self.welcome
        self.panel.update()
        self.settings_btn.setEnabled(not self.busy())
        self.start.setEnabled(ready and bool(self.clip) and not self.busy())
        self.editor.setReadOnly(self.busy() or self.clip is None)
        if self.clip:
            self.editor.setPlaceholderText("" if self.busy() else "点击「开始转写」，或在此输入文本…")
        self.model_info.setText(f"Whisper Base   ·   {self.threads} 线程")
        status = "文件缺失" if not ready else "转写中" if self.job and self.job.operation == transcribe else "已就绪"
        self.state.setText(f"●   {self.key[:2].upper()} 模型{status}")
        self.state.setStyleSheet("font-size:13px;color:" + ("#0A7368;" if ready else "#A03F40;"))
        if self.clip:
            self.filename.setText(self.clip.title)
            self.filename.setToolTip(self.clip.title)
        self.text_changed()
        if not ready:
            self.message("未找到模型或引擎，请在设置中切换模型。", True)

    def text_changed(self):
        count = len(self.editor.toPlainText().strip())
        self.count.setText(f"{count:,} 字")
        self.copy.setEnabled(count > 0)
        self.save.setEnabled(count > 0 and not self.busy())
        for child in (self.note_icon,self.hint):
            child.setVisible(not count and self.editor.document().isEmpty() and not self.clip)

    def settings_dialog(self):
        dialog = Preferences(self)
        if dialog.exec():
            self.key = dialog.models.currentData()
            self.threads = dialog.threads.value()
            self.vad = dialog.vad.currentData()
            self.prefs.setValue("vad", self.vad)
            self.mic_id = dialog.inputs.currentData()
            for name, value in (("model",self.key), ("threads",self.threads), ("mic",self.mic_id)):
                self.prefs.setValue(name,value)
            self.message("设置已保存，下次转写时生效")
            self.refresh()

    def highlight(self, enabled):
        self.panel.dragging = enabled
        self.prompt.setText("松开即可导入" if enabled else "拖放音频文件到这里")
        self.panel.update()

    def dragEnterEvent(self, event):
        if not self.busy() and event.mimeData().hasUrls():
            self.highlight(True)
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        self.highlight(False)

    def dropEvent(self, event):
        self.highlight(False)
        urls = event.mimeData().urls()
        if len(urls) != 1 or not urls[0].isLocalFile():
            self.message("请一次拖入一个本地音频文件。", True)
            return
        event.acceptProposedAction()
        self.import_audio(Path(urls[0].toLocalFile()))

    def open_file(self):
        if self.busy():
            return
        filters = "音频文件 ("+" ".join("*."+x for x in FORMATS)+")"
        path, _ = QFileDialog.getOpenFileName(self, "选择音频", "", filters)
        if path:
            self.import_audio(Path(path))

    def import_audio(self, path, recorded=False):
        if self.busy():
            return
        if path.suffix.lower()[1:] not in FORMATS or not path.is_file():
            self.message("无法导入，请选择本地 MP3、WAV、M4A 等音频文件。", True)
            return
        if not recorded and not self.confirm():
            return
        self.pending = Path(self.workspace.name)/(uuid4().hex+".wav")
        self.recorded = recorded
        self.launch(convert, path, self.pending)

    def launch(self, operation, *args):
        self.player.pause()
        self.message()
        self.started = time.monotonic()
        self.job = Job(operation, *args)
        self.pause_job.setVisible(operation == transcribe)
        self.pause_job.setEnabled(True)
        self.pause_job.set_action("暂停", "pause")
        self.preview.clear()
        self.job.preview.connect(self.show_preview)
        self.job.progress.connect(self.show_progress)
        self.job.finished.connect(self.finished)
        self.cancel.setEnabled(True)
        self.show_progress("正在读取音频" if operation == convert else "正在准备模型", -1)
        self.refresh()
        self.job.start()

    def show_preview(self, text):
        self.preview.setText(self.preview.fontMetrics().elidedText(text, Qt.ElideLeft, 320))

    def toggle_job(self):
        if not self.job:
            return
        self.job.paused = not self.job.paused
        if self.job.paused:
            self.pause_job.set_action("继续", "play")
            self.activity.setText("将在当前处理步骤结束后暂停")
        else:
            self.pause_job.set_action("暂停", "pause")
            self.activity.setText("正在继续转写")

    def show_progress(self, text, pct):
        if self.job and (self.job.paused or self.job.isInterruptionRequested()) and text != "正在取消":
            return
        self.activity.setText(text if pct < 0 else f"{text}   {pct}%")
        self.progress.setRange(0,0 if pct < 0 else 100)
        if pct >= 0:
            self.progress.setValue(pct)

    def stop_job(self):
        if self.job:
            self.job.requestInterruption()
            self.pause_job.setEnabled(False)
            self.cancel.setEnabled(False)
            self.show_progress("正在取消", -1)

    def finished(self):
        job, self.job = self.job, None
        job.deleteLater()
        if self.closing:
            self.close()
            return
        if not self.cancel.isEnabled():
            self.message("已取消，保留原有内容")
        elif job.error:
            self.message(job.error,True)
        elif isinstance(job.result, Clip):
            self.discard()
            self.clip = job.result
            if self.recorded:
                self.clip.title = time.strftime("录音 %Y-%m-%d %H-%M-%S.wav")
            self.wave.levels = self.clip.levels
            self.player.setSource(QUrl.fromLocalFile(str(self.clip.path)))
            self.position(0)
            self.message("音频已就绪")
        elif job.result:
            self.editor.setPlainText(job.result["cantonese"])
            self.editor.document().setModified(True)
            self.metadata = dict(audio=self.clip.title, duration=self.clip.duration, model=self.key)
            self.metadata.update(vad=job.result["vad"], original_segments=job.result["original_segments"])
            self.start.set_action("重新转写","wave")
            self.message(f"已转写 {len(job.result['original_segments'])} 段，耗时 {time.monotonic()-self.started:.1f} 秒")
        else:
            self.message("没有识别到语音，请检查音量或在设置中关闭语音检测。", True)
        if job.operation == transcribe and not job.error and not job.isInterruptionRequested():
            self.cache.clear()
        if self.cache and self.clip and not self.busy():
            self.start.set_action("继续转写","wave")
        if self.pending and (not self.clip or self.clip.path != self.pending):
            self.pending.unlink(missing_ok=True)
        if job.operation == convert and self.recorded:
            job.args[0].unlink(missing_ok=True)
        self.pending = None
        self.refresh()

    def discard(self):
        self.cache.clear()
        self.player.stop()
        self.player.setSource(QUrl())
        if self.clip:
            try:
                self.clip.path.unlink(missing_ok=True)
            except PermissionError:
                pass  # Windows multimedia may release the handle asynchronously.
        self.clip = None
        self.metadata = {}
        self.editor.setPlainText("")
        self.editor.setPlaceholderText("")
        self.start.set_action("开始转写","wave")

    def clear_clip(self):
        if not self.busy() and self.confirm():
            self.discard()
            self.message()
            self.refresh()

    def recognize(self):
        if self.start.isEnabled() and self.confirm():
            key = (self.clip.path, self.key, self.threads, self.vad)
            if self.cache_key != key:
                self.cache.clear()
                self.cache_key = key
            self.launch(transcribe, self.runtime, self.key, self.threads, self.clip.path, self.vad, self.cache)

    def toggle_play(self):
        if self.player.isPlaying():
            self.player.pause()
        elif self.clip:
            if QMediaDevices.defaultAudioOutput().isNull():
                self.message("未找到播放设备，请连接耳机或扬声器。",True)
                return
            if self.player.mediaStatus() == QMediaPlayer.EndOfMedia:
                self.player.setPosition(0)
            self.player.play()

    def playback_changed(self, state):
        self.play.set_action("", "pause" if state == QMediaPlayer.PlayingState else "play")

    def seek(self, fraction):
        if self.clip:
            ms = round(fraction*self.clip.duration*1000)
            self.player.setPosition(ms)
            self.position(ms)

    def position(self, ms):
        if self.clip:
            self.clock.setText(f"{clock(ms/1000)} / {clock(self.clip.duration)}")
            self.wave.fraction = ms / 1000 / self.clip.duration
            self.wave.update()

    def start_recording(self):
        from PySide6.QtMultimedia import QAudioDevice
        if self.busy():
            return
        device = (next((d for d in QMediaDevices.audioInputs() if bytes(d.id()).hex()==self.mic_id),
                       QAudioDevice()) if self.mic_id else QMediaDevices.defaultAudioInput())
        if device.isNull():
            self.message("没有可用的麦克风，请连接设备并允许麦克风访问。",True)
            return
        if not self.confirm():
            return
        self.player.stop()
        self.record_path = Path(self.workspace.name)/(uuid4().hex+".wav")
        self.keep = False
        self.rec_time.setText("00:00")
        self.message()
        self.mic_input = QAudioInput(device)
        self.session.setAudioInput(self.mic_input)
        fmt = QMediaFormat(QMediaFormat.Wave)
        fmt.setAudioCodec(QMediaFormat.AudioCodec.Wave)
        self.recorder.setMediaFormat(fmt)
        self.recorder.setOutputLocation(QUrl.fromLocalFile(str(self.record_path)))
        self.refresh()
        self.recorder.record()
        QTimer.singleShot(2000, self.check_recorder)

    def check_recorder(self):
        if self.record_path and self.recorder.recorderState() == QMediaRecorder.StoppedState:
            self.record_error()

    def finish_recording(self, keep):
        self.keep = keep
        self.recorder.stop()
        if self.recorder.recorderState() == QMediaRecorder.StoppedState:
            self.record_state(QMediaRecorder.StoppedState)

    def record_error(self, *_):
        self.finish_recording(False)
        self.message("录音失败，请检查麦克风权限、输入设备和磁盘空间。", True)

    def record_state(self, state):
        if state == QMediaRecorder.StoppedState and self.record_path:
            path, self.record_path = self.record_path, None
            self.session.setAudioInput(None)
            self.mic_input = None
            self.refresh()
            if self.keep and not self.closing:
                if path.exists() and path.stat().st_size > 44:
                    self.import_audio(path, recorded=True)
                else:
                    self.message("未录到声音，请检查麦克风并重试。", True)
            else:
                try:
                    path.unlink(missing_ok=True)
                except PermissionError:
                    pass

    def copy_text(self):
        QApplication.clipboard().setText(self.editor.toPlainText())
        self.message("已复制到剪贴板")

    def save_text(self):
        if not self.save.isEnabled():
            return
        path, kind = QFileDialog.getSaveFileName(self,"导出转写结果",Path(self.clip.title).stem+".txt",
                                                "文本文件 (*.txt);;JSON 文件 (*.json)")
        if not path:
            return
        dest = Path(path)
        suffix = ".json" if "*.json" in kind else ".txt"
        if dest.suffix.lower() not in (".txt",".json") or (suffix == ".json" and dest.suffix.lower()==".txt"):
            dest = dest.with_suffix(suffix)
            if dest.exists() and QMessageBox.question(self,"文件已存在","要覆盖同名文件吗？") != QMessageBox.Yes:
                return
        try:
            export_text(dest,self.editor.toPlainText(),self.metadata)
        except OSError:
            self.message("导出失败，请选择可写入的目录。", True)
            return
        self.editor.document().setModified(False)
        self.message("已导出 " + self.fontMetrics().elidedText(dest.name,Qt.ElideMiddle,300))

    def closeEvent(self, event):
        if not self.closing:
            if self.record_path and QMessageBox.question(self,"停止录音","退出会放弃当前录音，确定退出吗？") != QMessageBox.Yes:
                event.ignore()
                return
            if not self.confirm():
                event.ignore()
                return
        self.closing = True
        if self.job:
            self.stop_job()
            event.ignore()
            return
        if self.record_path:
            self.finish_recording(False)
        self.player.stop()
        self.player.setSource(QUrl())
        self.workspace.cleanup()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("YueSense")
    window = Window()
    if len(sys.argv) == 3 and sys.argv[1] == "--check-audio":
        # Local deployment check without starting the microphone or showing a window.
        try:
            target = Path(window.workspace.name) / "check.wav"
            clip = convert(Path(sys.argv[2]), target, lambda *_: None, lambda: False)
            for key in MODELS:
                if not transcribe(window.runtime, key, 6, clip.path, lambda *_: None, lambda: False):
                    return 2
            return 0
        except Exception as exc:
            import traceback
            with tempfile.NamedTemporaryFile(prefix="yuesense-check-",suffix=".log",delete=False,mode="w",encoding="utf-8") as log:
                traceback.print_exception(exc, file=log)
            return 1
        finally:
            window.close()
    screen = app.primaryScreen().availableGeometry()
    window.resize(min(screen.width()-32,1000),min(screen.height()-40,750))
    window.show()
    if len(sys.argv)>1:
        QTimer.singleShot(0,lambda:window.import_audio(Path(sys.argv[1])))
    return app.exec()
