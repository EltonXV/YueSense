"""Build a local noncommercial validation subset from verified WSYue-ASR-eval Long archives."""
from hashlib import file_digest
import io
import json
from pathlib import Path
import re
import tarfile
import wave

from ..subtitles import Cue, render

ROOT = Path("data/real-scenes")
REV = "0f0596eef6b373b0e265dd9ad8b97743d7fffd1c"
# Content-based scene tags, not official genre or speaker annotations.
SELECTION = {
    "film": ["gd0025401_1179200_1203800","gd0027690_597240_627240",
             "gd0027862_51450_63700","gd0030028_456680_471210"],
    "interview": ["0001050522","0000005361","0000232482","0000452836"],
    "group": ["0000523984","0001433950","0000808659","0001224935"],
}
HOLDOUT = {
    "film": ["gd0025764_1087290_1099880","gd0047142_13150_26770"],
    "interview": ["gd0006302_638890_658580","0000320067"],
    "group": ["0000967283","0001284510"],
}
EXTRA = {
    "group":["0000052845","0000105136","0000124992","0000130218","0000207631",
             "0000380444","0000509057","0000720077"],
}
BLIND = {
    "group":["0000779684","0000912250","0000986686","0001014202","0001047519",
             "0001138715","0001261966","xq0014537_349850_379850"],
}
HASHES = {"TextGrid":"429a5d05ecc531b8a1ace60f1afe34ae666cb42db6acaa8e8ccbb780443222a1",
          "wav":"32c8cbc247bae07302b468cfd99519c16102f9ca02fad0812e54bd183d910465"}


def intervals(text, duration):
    tier = re.split(r"item \[\d+\]:",text.replace("\r",""))[1]
    if 'name = "文本"' not in tier:
        raise ValueError("Unexpected label tier")
    result = []
    for block in re.split(r"intervals \[\d+\]:",tier)[1:]:
        a,b = [round(1000*float(t)) for t in re.findall(r"xm(?:in|ax) = ([\d.]+)",block)]
        value = re.search(r'text = "(.*)"',block)[1].replace('""','"')
        value = value.replace("*","").replace("&","").strip()
        if value:
            if b > duration+10:
                raise ValueError("Label extends past audio")
            result.append(Cue(a,min(duration,b),value))
    return result


def build(holdout=False, extra=None):
    selection = {"extra":EXTRA,"blind":BLIND}.get(extra,HOLDOUT if holdout else SELECTION)
    files = {}
    ids = {uid for batch in selection.values() for uid in batch}
    for kind,digest in HASHES.items():
        path = ROOT/"wsyue"/(kind+".tar.gz")
        with path.open("rb") as f:
            if file_digest(f,"sha256").hexdigest() != digest:
                raise ValueError("Archive does not match pinned revision")
        with tarfile.open(path) as bundle:
            for member in bundle:
                uid = Path(member.name).stem
                if member.isfile() and uid in ids and member.size < 2000000:
                    files[uid,kind] = bundle.extractfile(member).read()
    lines = []
    for scene, names in selection.items():
        folder = ROOT/scene
        folder.mkdir(parents=True,exist_ok=True)
        for uid in names:
            pcm = files[uid,"wav"]
            with wave.open(io.BytesIO(pcm)) as wav:
                duration = round(1000*wav.getnframes()/wav.getframerate())
            ref = intervals(files[uid,"TextGrid"].decode("utf8"),duration)
            for ext,data in [(".wav",pcm),(".srt",render(ref,"srt",duration).encode("utf8"))]:
                path = folder/(uid+ext)
                if path.exists() and path.read_bytes()!=data:
                    raise FileExistsError(path)
                if not path.exists():
                    path.write_bytes(data)
            lines.append(json.dumps(dict(scene=scene,source=uid.split("_")[0],media=uid+".wav",
                         srt=uid+".srt",reviewed=True,dataset="ASLP-lab/WSYue-ASR-eval",revision=REV,
                         license="CC-BY-NC-4.0",duration_ms=duration)))
    with (ROOT/(extra+".jsonl" if extra else "holdout.jsonl" if holdout else "wsyue.jsonl")).open("x",encoding="utf8") as f:
        f.write("\n".join(lines)+"\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout",action="store_true")
    parser.add_argument("--extra",choices=["extra","blind"])
    args = parser.parse_args()
    build(args.holdout,args.extra)
