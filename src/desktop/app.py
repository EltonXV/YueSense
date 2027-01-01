import os
from pathlib import Path
import sys
import tempfile
import time
from uuid import uuid4

from PySide6.QtCore import Qt, QSettings, QTimer, QUrl, QEvent
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow
from PySide6.QtMultimedia import (QAudioOutput, QMediaDevices, QMediaPlayer)

from .jobs import Job
from .widgets import mark
from .projects import read_project, backups
from .live import LiveSession
from .studio import CueTable, Studio
from ..corrections import suggest
from ..asr.confidence import cue_scores
from ..subtitles import generate
from .service import Clip, FORMATS, MODELS, Runtime, convert, transcribe, export_text
from .view import Preferences, confirm_action, setup, MUTED


def clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


class Window(QMainWindow):
    def __init__(self, runtime=None, settings=None):
        super().__init__()
        self.runtime = runtime or Runtime.discover()
        self.prefs = settings or QSettings("YueSense", "Desktop")
        self.cores = os.cpu_count() or 1
        self.key = self.runtime.select_model(self.prefs.value("modelVersion"))
        self.threads = min(self.cores, max(1, self.prefs.value("threads",6,type=int)))
        self.mic_id = self.prefs.value("mic","")
        self.vad = self.prefs.value("vad", "balanced")
        self.cache = {}
        self.cache_key = None
        self.workspace = tempfile.TemporaryDirectory(prefix="yuesense-", ignore_cleanup_errors=True)
        self.clip = self.job = self.pending = None
        self.pending_project = None
        self.live = None
        self.subtitles = None
        self.subtitle_request = False
        self.subtitle_source = None
        self.closing = False
        self.metadata = {}
        self.player = QMediaPlayer(self)
        self.output = QAudioOutput(self)
        self.player.setAudioOutput(self.output)
        self.suggestion_timer = QTimer(self)
        self.suggestion_timer.setSingleShot(True)
        self.suggestion_timer.timeout.connect(self.update_suggestions)
        setup(self)
        self.player.positionChanged.connect(self.position)
        self.player.playbackStateChanged.connect(self.playback_changed)
        self.player.errorOccurred.connect(lambda *_:self.message("无法播放，请检查扬声器或耳机。", True))
        self.editor.viewport().installEventFilter(self)
        self.editor.installEventFilter(self)
        self.refresh()
        self.text_changed()

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.FocusIn, QEvent.FocusOut) and obj is self.editor:
            QTimer.singleShot(0, self.update_edit_actions)
        if event.type() == QEvent.Resize and obj is self.editor.viewport():
            for item, dy in ((self.note_icon, -18), (self.hint, 22)):
                item.move((obj.width()-item.width())//2, (obj.height()-item.height())//2+dy)
        return super().eventFilter(obj, event)

    def message(self, text="", error=False):
        self.notice.setStyleSheet("color:#A03F40;font-size:13px;" if error else MUTED)
        self.notice.setText(text)

    def confirm(self):
        if self.subtitles is not None and self.subtitles.dirty():
            return confirm_action(self, "放弃未导出的字幕？", "本次操作会丢失当前字幕修改和未导出的转写内容。",
                                  "放弃修改", "继续编辑")
        if not self.editor.document().isModified():
            return True
        return confirm_action(self, "放弃当前转写结果？", "当前文本尚未导出，放弃后将无法恢复。",
                              "放弃文本", "继续编辑")

    def busy(self):
        return self.job is not None or self.live is not None

    def refresh(self):
        ready = self.runtime.ready(self.key)
        active = self.working if self.job else self.loaded if self.clip else self.welcome
        if self.live:
            active = self.live_panel
        self.mic.setEnabled(not self.busy())
        for page in (self.live_panel,self.working,self.loaded,self.welcome):
            page.setVisible(page is active)
        self.panel.empty = active is self.welcome
        self.panel.update()
        self.projects_btn.setEnabled(not self.busy())
        self.settings_btn.setEnabled(not self.busy())
        self.start.setEnabled(ready and bool(self.clip) and not self.busy())
        self.subtitle_import.setEnabled(ready and not self.busy())
        self.subtitle_btn.setEnabled(bool(self.clip) and not self.busy() and
                                     (ready or self.subtitles is not None or self.has_full_segments()))
        self.subtitle_btn.set_action("字幕工作台" if self.subtitles is not None or self.has_full_segments()
                                     else "生成字幕", "captions")
        self.editor.setReadOnly(bool(self.job))
        live_hint = "可直接修改已确认的字幕…" if self.captions.isChecked() else "可在这里记录要点…"
        self.editor.setPlaceholderText(live_hint if self.live else
                                       "点击「开始转写」，或在此输入文本…" if self.clip and not self.busy() else "")
        self.model_info.setText(f"Whisper Base   ·   {self.threads} 线程")
        status = "文件缺失" if not ready else "转写中" if self.job and self.job.operation == transcribe else "已就绪"
        if self.live:
            status = "实时转写中" if self.captions.isChecked() else "待机" if ready else "文件缺失"
        self.state.setText(f"●   {MODELS[self.key].split(' · ')[0]} 模型{status}")
        self.state.setStyleSheet("font-size:13px;color:" + ("#12714D;" if ready else "#A03F40;"))
        if self.clip:
            self.filename.setText(self.clip.title)
            self.filename.setToolTip(self.clip.title)
        self.text_changed()
        if not ready:
            self.message("未找到模型或引擎，请在设置中切换模型。", True)

    def focus_editor(self):
        self.editor.setFocus(Qt.ShortcutFocusReason)
        self.editor.ensureCursorVisible()

    def update_edit_actions(self):
        doc = self.editor.document()
        writable = not self.editor.isReadOnly()
        self.edit.setEnabled(writable)
        self.undo.setEnabled(writable and doc.isUndoAvailable())
        self.redo.setEnabled(writable and doc.isRedoAvailable())
        for child in (self.note_icon, self.hint):
            child.setVisible(doc.isEmpty() and not self.clip and not self.busy() and not self.editor.hasFocus())

    def update_suggestions(self):
        if not self.busy():
            text = self.editor.toPlainText()
            total = sum(1 for _ in suggest(text))
            self.correct.set_action(f"纠错建议 · {total}" if total else "纠错建议", "pen")

    def text_changed(self):
        count = len(self.editor.toPlainText().strip())
        self.count.setText(f"{count:,} 字")
        self.correct.setEnabled(count > 0 and not self.busy())
        self.suggestion_timer.stop()
        self.correct.set_action("纠错建议", "pen")
        if self.correct.isEnabled() and count <= 50000:
            self.suggestion_timer.start(400)
        self.copy.setEnabled(count > 0)
        self.save.setEnabled(count > 0 and not self.busy())
        self.update_edit_actions()

    def settings_dialog(self):
        dialog = Preferences(self)
        if dialog.exec():
            self.key = dialog.models.currentData()
            self.threads = dialog.threads.value()
            self.vad = dialog.vad.currentData()
            self.prefs.setValue("vad", self.vad)
            self.mic_id = dialog.inputs.currentData()
            for name, value in (("modelVersion",self.key), ("threads",self.threads), ("mic",self.mic_id)):
                self.prefs.setValue(name,value)
            self.message("设置已保存，下次转写时生效")
            self.refresh()

    def highlight(self, enabled):
        self.panel.dragging = enabled
        self.prompt.setText("松开即可导入" if enabled else "拖入音频或视频")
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

    def import_subtitles(self):
        self.open_file(subtitles=True)

    def open_file(self, *, subtitles=False):
        if self.busy():
            return
        filters = "音视频文件 ("+" ".join("*."+x for x in FORMATS)+")"
        path, _ = QFileDialog.getOpenFileName(self, "选择音频或视频", "", filters)
        if path:
            self.import_audio(Path(path), subtitles=subtitles)

    def choose_project(self, restore=False):
        if self.busy():
            return
        if restore and not backups().is_dir():
            self.message("还没有自动备份。请先在字幕工作台编辑并保存。")
            return
        path, _ = QFileDialog.getOpenFileName(self, "恢复自动备份" if restore else "打开工程",
            str(backups()) if restore else "", "YueSense 工程 (*.yuesense)")
        if path:
            self.import_audio(Path(path))

    def import_audio(self, path, subtitles=False):
        if self.busy():
            return
        project = None
        if path.suffix.lower()==".yuesense":
            try:
                project = read_project(path)
                source = project["source"]
                if not source.is_file() or source.stat().st_size!=project["bytes"]:
                    selected, _ = QFileDialog.getOpenFileName(self,"原媒体已移动，请重新选择原文件",str(path.parent),
                        "音视频 ("+" ".join("*."+x for x in FORMATS)+")")
                    if not selected:
                        return
                    source = Path(selected)
                    if source.stat().st_size!=project["bytes"]:
                        raise ValueError("媒体大小与工程记录不一致，请选择原文件。")
                project["path"] = path
                path = source
            except (OSError,ValueError) as exc:
                self.message(str(exc) if isinstance(exc,ValueError) else "无法读取工程或原媒体文件。",True)
                return
        if path.suffix.lower()[1:] not in FORMATS or not path.is_file():
            self.message("无法导入，请选择本地 MP4、MOV、MP3 或 WAV 等音视频文件。", True)
            return
        if not self.confirm():
            return
        self.pending = Path(self.workspace.name)/(uuid4().hex+".wav")
        self.pending_project = project
        self.subtitle_request = subtitles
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
        show_studio, self.subtitle_request = self.subtitle_request, False
        project, self.pending_project = self.pending_project, None
        if project and isinstance(job.result, Clip) and round(job.result.duration*1000)!=project["duration"]:
            job.error = "媒体时长与工程不一致，请重新选择原文件。"
        job.deleteLater()
        if self.closing:
            self.close()
            return
        if not self.cancel.isEnabled():
            show_studio = False
            self.message("已取消，保留原有内容")
        elif job.error:
            show_studio = False
            self.message(job.error,True)
        elif isinstance(job.result, Clip):
            self.discard()
            self.clip = job.result
            self.wave.duration_ms = round(self.clip.duration * 1000)
            self.wave.levels = self.clip.levels
            self.player.setSource(QUrl.fromLocalFile(str(self.clip.path)))
            self.position(0)
            self.message("音频已就绪")
            if project:
                model = CueTable(project["cues"],project["duration"])
                model.past = project["past"]
                model.scores = project["scores"]
                model.style = model.saved_style = project["style"]
                model.show_names = model.saved_names = project["names"]
                model.playhead = project["position"]
                if project["path"].parent != backups():
                    model.project_path = project["path"]
                self.subtitles = model
                self.subtitle_source = project["transcript"]
                self.editor.setPlainText(self.subtitle_source)
                show_studio = True
        elif job.result:
            self.subtitles = self.subtitle_source = None
            self.editor.setPlainText(job.result["cantonese"])
            self.editor.document().setModified(True)
            self.metadata = dict(audio=self.clip.title, duration=self.clip.duration, model=self.key)
            self.metadata.update(vad=job.result["vad"], original_segments=job.result["original_segments"],
                                 speech_ms=job.result.get("speech_ms", []),
                                 quiet_ms=job.result.get("quiet_ms",[]),
                                 speaker_turns=job.result.get("speaker_turns",[]),
                                 aligned=job.result.get("aligned",0))
            self.start.set_action("重新转写","wave")
            aligned = self.metadata["aligned"]
            hint = f"，已对齐 {aligned} 段" if aligned else ""
            self.message(f"已转写 {len(job.result['original_segments'])} 段{hint}，耗时 {time.monotonic()-self.started:.1f} 秒")
        else:
            self.message("没有识别到语音，请检查音量或在设置中关闭语音检测。", True)
        if job.operation == transcribe and not job.error and not job.isInterruptionRequested():
            self.cache.clear()
        if self.cache and self.clip and not self.busy():
            self.start.set_action("继续转写","wave")
        if self.pending and (not self.clip or self.clip.path != self.pending):
            self.pending.unlink(missing_ok=True)
        self.pending = None
        self.refresh()
        if show_studio:
            if project:
                self.show_studio()
            elif job.operation == convert:
                self.open_studio()
            else:
                self.show_studio()

    def discard(self, *, keep_text=False):
        self.cache.clear()
        self.subtitles = self.subtitle_source = None
        self.player.stop()
        self.player.setSource(QUrl())
        if self.clip:
            try:
                self.clip.path.unlink(missing_ok=True)
            except PermissionError:
                pass  # Windows multimedia may release the handle asynchronously.
        self.clip = None
        self.metadata = {}
        if not keep_text:
            self.editor.setPlainText("")
        self.editor.setPlaceholderText("")
        self.start.set_action("开始转写","wave")

    def clear_clip(self):
        if not self.busy() and self.confirm():
            self.discard()
            self.message()
            self.refresh()

    def has_full_segments(self):
        return bool(self.metadata.get("original_segments")) and not self.metadata.get("partial_captions")

    def open_studio(self):
        if not self.clip or self.busy():
            return
        if self.subtitles is not None or self.has_full_segments():
            self.show_studio()
        elif self.start.isEnabled():
            self.recognize(subtitles=True)
        else:
            self.message("请先安装语音识别模型。", True)

    def show_studio(self):
        self.player.pause()
        text = self.editor.toPlainText()
        if self.subtitles is not None and text != self.subtitle_source:
            if confirm_action(self, "根据当前文字重新分段？", "重新分段会替换已有字幕和手动时间调整。",
                              "重新分段", "保留字幕"):
                self.subtitles = None
        if self.subtitles is None:
            duration = max(1,round(self.clip.duration*1000))
            try:
                cues = generate(self.metadata.get("original_segments", []), duration, text,
                                self.metadata.get("speech_ms", []),self.metadata.get("quiet_ms",[]))
            except ValueError as exc:
                self.message(str(exc), True)
                return
            self.subtitles = CueTable(cues, duration)
            self.subtitles.scores = cue_scores(cues,self.metadata.get("original_segments",[]))
            self.subtitle_source = text
        self.subtitles.transcript = text
        dialog = Studio(self, self.clip, self.subtitles)
        dialog.exec()
        dialog.deleteLater()
        self.refresh()
        self.message("字幕草稿已保留，可在「字幕工作台」继续编辑。")

    def recognize(self, *, subtitles=False):
        if self.start.isEnabled() and self.confirm():
            self.subtitle_request = subtitles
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
        if self.busy():
            return
        devices = QMediaDevices.audioInputs()
        device = (next((d for d in devices if bytes(d.id()).hex() == self.mic_id), None)
                  if self.mic_id else QMediaDevices.defaultAudioInput())
        if not device or device.isNull():
            self.message("没有可用的麦克风，请检查录音权限或在设置中更换设备。", True)
            return
        self.begin_live(device)

    def begin_live(self, device):
        if self.busy() or not self.confirm():
            return
        self.player.stop()
        self.backup = (self.editor.toPlainText(), self.editor.document().isModified())
        path = Path(self.workspace.name)/(uuid4().hex+".wav")
        try:
            session = LiveSession(self.runtime, self.key, self.threads, self.vad, path)
            self.live = session
            session.done.connect(self.live_done)
            session.caption_error.connect(self.caption_failed)
            session.tick.connect(self.live_tick)
            session.decoder.caption.connect(self.live_caption)
            ready = self.runtime.ready(self.key)
            self.captions.setEnabled(ready)
            self.captions.setChecked(ready)
            self.live_finish.setEnabled(True)
            self.live_cancel.setEnabled(True)
            self.editor.clear()
            self.live_tick(0)
            self.recording_hint()
            self.message()
            self.refresh()
            session.start(device, captions=ready)
        except Exception as exc:
            if self.live:
                self.live.error = f"启动录音失败（{type(exc).__name__}），请检查设备或依赖。"
                running = self.live.decoder.isRunning()
                self.live.stop(True)
                if not running:
                    self.live_done()
            else:
                self.message("录音组件不可用，请检查桌面依赖。", True)

    def recording_hint(self):
        enabled = self.captions.isChecked()
        self.interim.setText("请开始说粤语…" if enabled else "仅录音")
        self.live_status.setText(("已确认的语句会写入下方，可直接校对" if enabled else
                                  "录音不会中断，结束后可转写完整音频") if self.captions.isEnabled()
                                 else "识别模型不可用，仍可继续录音")

    def caption_failed(self, message):
        if not self.live or self.live.stopped:
            return
        self.captions.setChecked(False)
        self.captions.setEnabled(False)
        self.interim.setText("仅录音")
        self.live_status.setText("实时字幕不可用，录音继续。结束后可完整转写。")
        self.refresh()
        self.message(message, True)

    def toggle_captions(self, enabled):
        if not self.live or self.live.stopped:
            return
        try:
            self.live.set_captions(enabled)
        except (ValueError, ImportError) as exc:
            self.captions.setChecked(False)
            self.message(f"实时字幕不可用，录音继续。{exc}", True)
        self.recording_hint()
        self.refresh()

    def live_tick(self, seconds):
        self.live_clock.setText("●  正在录音    "+clock(seconds))
        self.meter.set_levels(self.live.levels[-48:] if self.live else [])

    def live_caption(self, text, final, delay, start=0):
        if not self.live or self.live.cancelled:
            return
        if final and text:
            # Insert at the end without moving a user's selection in an earlier sentence.
            previous = self.editor.textCursor()
            anchor, position = previous.anchor(), previous.position()
            follow = previous.atEnd() and not previous.hasSelection()
            cursor = QTextCursor(self.editor.document())
            cursor.movePosition(QTextCursor.End)
            last = cursor.block().text()[-1:]
            separator = " " if last and last.isascii() and last.isalnum() and text[0].isascii() and text[0].isalnum() else ""
            cursor.beginEditBlock()
            cursor.insertText(separator + text)
            cursor.endEditBlock()
            if follow:
                self.editor.setTextCursor(cursor)
                self.editor.ensureCursorVisible()
            else:
                previous.setPosition(anchor)
                previous.setPosition(position, QTextCursor.KeepAnchor)
                self.editor.setTextCursor(previous)
        if self.live.stopped or not self.captions.isChecked() or start < self.live.caption_start:
            return
        msg = "等待下一句…" if final else text or "正在聆听…"
        self.interim.setText(self.interim.fontMetrics().elidedText(msg, Qt.ElideLeft, max(240,self.panel.width()-90)))
        self.live_status.setText(f"{'已确认' if final else '临时字幕'}    ·    识别延迟 {delay:.1f} 秒")

    def stop_live(self, cancel):
        if self.live:
            self.captions.setEnabled(False)
            self.live_finish.setEnabled(False)
            self.live_cancel.setEnabled(not cancel)
            self.live_clock.setText("已停止收音")
            self.interim.setText("正在取消…" if cancel else "正在保存录音…")
            self.live.stop(cancel)

    def live_done(self):
        session, self.live = self.live, None
        if not session:
            return
        session.deleteLater()
        if self.closing:
            self.close()
            return
        decoder = session.decoder
        error = session.error or decoder.error
        has_text = bool(self.editor.toPlainText().strip())
        if session.cancelled or not session.samples:
            session.path.unlink(missing_ok=True)
            self.editor.setPlainText(self.backup[0])
            self.editor.document().setModified(self.backup[1])
            self.message(error or ("已取消，保留原有内容" if session.cancelled else "未收到录音，已保留原有内容"), bool(error))
        else:
            self.discard(keep_text=True)
            self.clip = session.clip(time.strftime("录音 %Y-%m-%d %H-%M-%S.wav"))
            self.wave.duration_ms = round(self.clip.duration * 1000)
            self.wave.levels = self.clip.levels
            self.player.setSource(QUrl.fromLocalFile(str(self.clip.path)))
            self.position(0)
            self.editor.document().setModified(has_text)
            self.metadata = dict(audio=self.clip.title, duration=self.clip.duration, model=self.key,
                                 vad=self.vad, live=bool(decoder.segments), partial_captions=session.uncaptioned or bool(error),
                                 first_caption_ms=decoder.first_ms,
                                 original_segments=decoder.segments)
            if session.uncaptioned or error or not decoder.segments:
                self.start.set_action("完整转写" if decoder.segments else "开始转写","wave")
                note = "保留了部分实时字幕，可完整转写录音" if decoder.segments else "录音已就绪，可播放或开始转写"
            else:
                self.start.set_action("重新转写","wave")
                note = f"录音已完成，共 {len(decoder.segments)} 段实时字幕"
            self.message(error or note, bool(error))
        self.backup = None
        self.refresh()

    def copy_text(self):
        QApplication.clipboard().setText(self.editor.toPlainText())
        self.message("已复制到剪贴板")

    def save_text(self):
        if not self.save.isEnabled():
            return
        stem = Path(self.clip.title).stem if self.clip else "YueSense 文本"
        path, kind = QFileDialog.getSaveFileName(self,"导出转写结果",stem+".txt",
                                                "文本文件 (*.txt);;JSON 文件 (*.json)")
        if not path:
            return
        dest = Path(path)
        suffix = ".json" if "*.json" in kind else ".txt"
        if dest.suffix.lower() not in (".txt",".json") or (suffix == ".json" and dest.suffix.lower()==".txt"):
            dest = dest.with_suffix(suffix)
            if dest.exists() and not confirm_action(self, "覆盖同名文件？", "已有文件的内容将被替换。",
                                                    "覆盖文件", "取消"):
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
            if self.live:
                if confirm_action(self, "退出录音？", "退出后将丢失本次录音和实时字幕。",
                                  "放弃并退出", "继续录音"):
                    self.closing = True
                    self.stop_live(True)
                event.ignore()
                return
            if not self.confirm():
                event.ignore()
                return
        self.closing = True
        if self.live:
            event.ignore()
            return
        if self.job:
            self.stop_job()
            event.ignore()
            return
        self.player.stop()
        self.player.setSource(QUrl())
        self.workspace.cleanup()
        event.accept()


def main():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("YueSense.Desktop")
    app = QApplication(sys.argv)
    app.setApplicationName("YueSense")
    app.setWindowIcon(mark())
    window = Window()
    if len(sys.argv) == 3 and sys.argv[1] in ("--check-audio", "--check-live", "--check-subtitles"):
        # Local deployment check without starting the microphone or showing a window.
        try:
            target = Path(window.workspace.name) / "check.wav"
            clip = convert(Path(sys.argv[2]), target, lambda *_: None, lambda: False)
            if sys.argv[1] == "--check-subtitles":
                from ..subtitles import render
                data = transcribe(window.runtime, window.key, 6, clip.path, lambda *_: None, lambda: False)
                duration = round(clip.duration * 1000)
                cues = generate(data["original_segments"], duration, speech=data.get("speech_ms", []),
                                quiet=data.get("quiet_ms", []))
                if not cues:
                    return 2
                studio = Studio(window, clip, CueTable(cues, duration))
                try:
                    studio.output.setMuted(True)
                    studio.player.play()
                    deadline = time.monotonic() + 10
                    while clip.video and studio.video.image is None and time.monotonic() < deadline:
                        app.processEvents()
                        time.sleep(.02)
                    if clip.video and studio.video.image is None:
                        return 2
                    studio.position(cues[0].start)
                    if studio.caption.text() != studio.labeled(cues[0]):
                        return 2
                    if clip.video:
                        from .video_export import burn_video
                        burn_video(clip.video, target.with_suffix(".mp4"), studio.export_cues(),
                                   duration, lambda *_: None, lambda: False)
                    for kind in ("srt", "vtt", "ass", "txt"):
                        dest = target.with_suffix("." + kind)
                        export_text(dest, render(cues, kind, duration), {})
                        if not dest.stat().st_size:
                            return 2
                    return 0
                finally:
                    studio.close()
            if sys.argv[1] == "--check-live":
                import wave
                window.begin_live(None)
                started = time.monotonic()
                with wave.open(str(target)) as wav:
                    while window.live and (chunk := wav.readframes(640)):
                        window.live.feed(chunk)
                        app.processEvents()
                        time.sleep(max(0, started+wav.tell()/16000-time.monotonic()))
                window.stop_live(False)
                while window.live:
                    app.processEvents()
                    time.sleep(0.01)
                ok = window.metadata.get("live") and window.editor.toPlainText()
                window.editor.document().setModified(False)
                return 0 if ok else 2
            if not window.runtime.ready(window.key):
                return 2
            for key in MODELS:
                if not window.runtime.ready(key):
                    continue
                if not transcribe(window.runtime, key, 6, clip.path, lambda *_: None, lambda: False):
                    return 2
            return 0
        except Exception as exc:
            import traceback
            with tempfile.NamedTemporaryFile(prefix="yuesense-check-",suffix=".log",delete=False,mode="w",encoding="utf-8") as log:
                traceback.print_exception(exc, file=log)
            return 1
        finally:
            if window.live:
                window.stop_live(True)
                while window.live:
                    app.processEvents()
                    time.sleep(0.01)
            window.editor.document().setModified(False)
            window.close()
    screen = app.primaryScreen().availableGeometry()
    window.resize(min(screen.width()-32,1000),min(screen.height()-40,750))
    window.show()
    if len(sys.argv)>1:
        QTimer.singleShot(0,lambda:window.import_audio(Path(sys.argv[1])))
    return app.exec()
