"""Local MP4 encoding with permanently visible, user-reviewed captions."""
from pathlib import Path
import subprocess
import tempfile
import time

import av

from .caption_style import Style, styled_ass
from .service import Cancelled


def encoder():
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise ValueError("缺少视频编码器，请安装 imageio-ffmpeg 或重新安装桌面版。") from exc


def subtitle_track(video, cues, duration, style=Style()):
    # Match the displayed aspect ratio so portrait footage wraps at the real margins.
    with av.open(str(video), options={"protocol_whitelist": "file"}) as media:
        if not media.streams.audio or not media.streams.video:
            raise ValueError("请导入带有音轨的视频。")
        stream = next((s for s in media.streams.video if not s.disposition.attached_pic & s.disposition), None)
        if stream is None:
            raise ValueError("文件只有封面图片，请选择包含动态画面的视频。")
        frame = next(media.decode(stream), None)
        if frame is None:
            raise ValueError("未能读取视频画面。")
        width = frame.width * float(stream.sample_aspect_ratio or 1)
        height = frame.height
        if abs(frame.rotation) % 180 == 90:
            width, height = height, width
    x = max(1, round(1080 * width / height))
    return styled_ass(cues, duration, style, x)


def _encode(command, folder, duration, progress, cancelled):
    log = folder / "progress.txt"
    errors = folder / "errors.txt"
    with log.open("wb") as sink, errors.open("wb") as err, log.open("rb") as updates:
        with subprocess.Popen(command, cwd=folder, stdin=subprocess.DEVNULL,
                              stdout=sink, stderr=err,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
            last = 0
            try:
                while process.poll() is None:
                    if cancelled():
                        raise Cancelled
                    for line in updates:
                        if line.startswith(b"out_time_us="):
                            value = line.partition(b"=")[2].strip()
                            if value.isdigit():
                                pct = min(99, int(value) // (duration * 10))
                                if pct > last:
                                    progress("正在烧录字幕并编码视频", pct)
                                    last = pct
                    time.sleep(.1)
            finally:
                if process.poll() is None:
                    process.kill()
    if process.returncode:
        message = errors.read_bytes()[-4096:].lower()
        if b"no space left" in message:
            raise ValueError("磁盘空间不足，请更换保存位置。")
        if b"no such filter" in message or b"unknown encoder" in message:
            raise ValueError("编码器缺少 ASS 字幕或 H.264 支持，请使用随附的 FFmpeg。")
        raise ValueError("视频编码失败，请确认源视频可播放、文件夹可写且磁盘空间充足。")


def burn_video(video, destination, cues, duration, progress, cancelled, *, style=Style()):
    video = Path(video).resolve(strict=True)
    dest = Path(destination).absolute()
    if dest.suffix.lower() != ".mp4":
        raise ValueError("请选择 MP4 输出文件。")
    if dest.resolve() == video or (dest.exists() and dest.samefile(video)):
        raise ValueError("不能覆盖原视频，请使用其他文件名。")
    if cancelled():
        raise Cancelled
    progress("正在准备视频和字幕", 0)
    try:
        track = subtitle_track(video, cues, duration, style)
        # Relative filter path avoids interpreting punctuation in user paths as filter syntax.
        with tempfile.TemporaryDirectory(prefix=".yuesense-", dir=dest.parent) as tmp:
            folder = Path(tmp)
            (folder/"captions.ass").write_text(track, encoding="utf-8-sig")
            output = folder/"encoded.mp4"
            cmd = [encoder(), "-nostdin", "-hide_banner", "-loglevel", "error",
                   "-progress", "pipe:1", "-nostats", "-protocol_whitelist", "file",
                   "-i", str(video), "-map", "0:V:0", "-map", "0:a:0", "-sn", "-dn",
                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2,ass=captions.ass",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                   "-pix_fmt", "yuv420p", "-fps_mode", "vfr",
                   "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", output.name]
            _encode(cmd, folder, duration, progress, cancelled)
            with av.open(str(output)) as media:
                if not media.streams.video or not media.streams.audio or not media.streams.video[0].frames:
                    raise ValueError("导出的视频不完整，请重试。")
            if cancelled():
                raise Cancelled
            output.replace(dest)
    except av.error.FFmpegError as exc:
        raise ValueError("无法读取视频，请检查原文件和编码格式。") from exc
    progress("视频已导出", 100)
    return dest
