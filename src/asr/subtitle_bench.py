"""Replay the same synthetic long-form clips through desktop ASR and subtitle generation."""
import argparse
from pathlib import Path
import wave

from ..dataset import read_rows, select_split
from ..desktop.service import Runtime, transcribe
from ..subtitles import generate, render
from .experiment import save_json
from .metrics import distance, normalize


class Candidate(Runtime):
    def model(self, key):
        return self.root / "models" / key / "q8_0.bin"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["yuesense-cv21", "yuesense-subtitle-v1", "yuesense-subtitle-v2",
                                         "yuesense-subtitle-v3", "yuesense-subtitle-v4"])
    args = parser.parse_args()
    root = Path("runs/subtitle-bench") / args.model
    root.mkdir(parents=True, exist_ok=True)
    runtime = Candidate(Path.cwd())
    dev = select_split(read_rows("data/subtitle-mix.jsonl", "manifest"), "dev")
    scores = {}
    for source in ["cv21-", "fleurs-"]:
        rows = [r for r in dev.values() if r["id"].startswith(source)][:24]
        audio = root / (source+"dev.wav")
        with wave.open(str(audio), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            for r in rows:
                with wave.open(str(Path("data")/r["audio"]), "rb") as f:
                    out.writeframes(f.readframes(f.getnframes()))
                out.writeframes(bytes(32000))
            duration = round(out.tell()/16)
        result = transcribe(runtime, args.model, 6, audio, lambda *_: None, lambda: False)
        cues = generate(result["original_segments"], duration, result["cantonese"], result["speech_ms"],
                        result.get("quiet_ms",[]))
        audio.with_suffix(".srt").write_text(render(cues, "srt", duration), encoding="utf8")
        gold = normalize("".join(r["text"] for r in rows))
        hyp = normalize("".join(c.text for c in cues))
        errors = distance(gold, hyp)
        scores[source] = dict(errors=errors, characters=len(gold), cer=errors/len(gold),
                              duration_ms=duration, cues=len(cues), ids=[r["id"] for r in rows])
        print(source, errors, len(gold), errors/len(gold), flush=True)
        save_json(root/"metrics.json", scores)


if __name__ == "__main__":
    main()
