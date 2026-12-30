"""Offline frame VAD, recording-local speaker clustering and CTC forced alignment."""
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import re
import wave

import numpy as np

from .long_audio import RATE, windows

FILES = ("silero_vad_v5.onnx","model.onnx","wespeaker_zh_cnceleb_resnet34.onnx","ctc.onnx","tokens.txt")


@lru_cache(maxsize=4)
def session(path):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    # ORT 1.22 Windows crashes during graph rewriting on the int8 Conformer.
    if path.name == "ctc.onnx":
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(str(path.resolve()),options,providers=["CPUExecutionProvider"])


def features(samples):
    import kaldi_native_fbank as knf
    opt = knf.FbankOptions()
    opt.mel_opts.num_bins = 80
    opt.frame_opts.dither = 0
    f = knf.OnlineFbank(opt)
    f.accept_waveform(RATE,samples.astype("float32").tolist())
    return np.stack([f.get_frame(i) for i in range(f.num_frames_ready)])


def runs(items):
    start = 0
    for value,group in groupby(items):
        end = start+sum(1 for _ in group)
        yield start,end,value
        start = end


def vad_bounds(probabilities, length):
    """Hysteresis, reject isolated clicks, keep brief replies and two layers of padding."""
    active = False
    flags = []
    for p in probabilities:
        active = p >= (.30 if active else .53)
        flags.append(active)
    spans = []
    for a,b,on in runs(flags):
        if on and b-a >= 3:
            start,end = a*512,min(length,b*512)
            if spans and start-spans[-1][1] <= 7*512:
                spans[-1] = (spans[-1][0],end)
            else:
                spans.append((start,end))
    return spans


def decode_plan(spans, length, turns):
    if not spans:
        return []
    blocks = []
    breaks = []
    for a,b in spans:
        if blocks:
            s,e = blocks[-1]
            gap = a-e
            breaks.append((e,a))
            # Preserve context for very short speaker turns, but not long musical gaps.
            if gap < 1.05*RATE and b-s < 21*RATE:
                blocks[-1] = (s,b)
                continue
        blocks.append((a,b))
    padded = [(max(0,a-3840),min(length,b+3840)) for a,b in blocks]
    for i in range(1,len(padded)):
        a,b = padded[i-1]
        c,d = padded[i]
        if b > c:
            joint = (b+c)//2
            padded[i-1],padded[i] = (a,joint),(joint,d)
    # An actual change of speaker is preferable to a hard 28 s cut.
    for (_,end,s1),(start,_,s2) in zip(turns,turns[1:]):
        if s1 != s2 and s1.startswith("S") and s2.startswith("S") and start-end < 240:
            mid = (start+end)*8
            breaks.append((mid-1920,mid+1920))
    return list(windows(padded, sorted(breaks)))


def ctc_path(logp, tokens):
    """Viterbi over alternating blanks and mandatory transcript symbols."""
    n = len(tokens)
    if not n or len(logp) < n+sum(x==y for x,y in zip(tokens,tokens[1:])):
        return []
    ids = np.zeros(2*n+1,dtype=np.int32)
    ids[1::2] = tokens
    skip = np.zeros(len(ids),dtype=bool)
    skip[2:] = (ids[2:] != 0) & (ids[2:] != ids[:-2])
    score = np.full(len(ids),-np.inf,dtype=np.float32)
    score[0] = 0
    back = np.empty((len(logp),len(ids)),dtype=np.uint8)
    moves = np.full((3,len(ids)),-np.inf,dtype=np.float32)
    for i,frame in enumerate(logp):
        moves[0] = score
        moves[1,1:] = score[:-1]
        moves[2,2:] = score[:-2]
        moves[2,~skip] = -np.inf
        back[i] = moves.argmax(axis=0)
        score = moves.max(axis=0)+frame[ids]
    state = len(ids)-1-int(score[-2]>score[-1])
    if not np.isfinite(score[state]):
        return []
    frames = [[] for _ in tokens]
    for i in range(len(logp)-1,-1,-1):
        if state%2:
            frames[state//2].append(i)
        state -= int(back[i,state])
    return [(p[-1],p[0]+1) for p in frames]


def identify(centroids, vector, used):
    matches = [(float(vector@c),i) for i,c in enumerate(centroids) if i not in used]
    best,i = max(matches,default=(-1,None))
    if best < .48:
        centroids.append(vector)
        return len(centroids)-1
    avg = centroids[i]*.75+vector*.25
    centroids[i] = avg/max(1e-6,np.linalg.norm(avg))
    return i


class Neural:
    def __init__(self,folder):
        self.folder = Path(folder)
        self.turns = []
        self.quiet = []
        self.aligned = 0

    def diarize(self,source,check,progress):
        length = source.getnframes()
        segmenter = session(self.folder/FILES[1])
        embed = session(self.folder/FILES[2])
        centers = []
        turns = []
        # Local powerset classes: silence, three individual slots, three overlapping pairs.
        for pos in range(0,length,6*RATE):
            check()
            progress("正在区分说话人",5+pos*4//length)
            left = max(0,pos-2*RATE)
            source.setpos(left)
            x = np.frombuffer(source.readframes(10*RATE),"<i2").astype("float32")
            wav = np.pad(x,(0,10*RATE-len(x)))/32768
            scores = segmenter.run(None,{"x":wav[None,None]})[0][0]
            labs = scores.argmax(axis=-1)
            mapping = {}
            used = set()
            for k in sorted((1,2,3),key=lambda k:-(labs==k).sum()):
                pieces = [x[a*270:b*270] for a,b,l in runs(labs) if l==k and b-a>=5]
                if not pieces:
                    continue
                data = np.concatenate(pieces)
                if len(data)<RATE*.36:
                    continue
                fb = features(data)
                vec = embed.run(None,{"feats":(fb-fb.mean(0))[None]})[0].reshape(-1)
                if not np.isfinite(vec).all() or np.linalg.norm(vec)<1e-6:
                    continue
                num = identify(centers,vec/np.linalg.norm(vec),used)
                mapping[k] = f"S{num+1}"
                used.add(num)
            for a,b,k in runs(labs):
                start = max(pos,left+a*270)
                end = min(length,pos+6*RATE,left+b*270)
                if not k or end-start<.08*RATE:
                    continue
                label = mapping.get(k,"重叠" if k>=4 else "待定")
                start,end = start//16,end//16
                if turns and label==turns[-1][2] and start-turns[-1][1]<150:
                    turns[-1] = (turns[-1][0],end,label)
                else:
                    turns.append((start,end,label))
        return turns

    def plan(self,source,check,progress,speech):
        model = session(self.folder/FILES[0])
        state = np.zeros((2,1,128),dtype="float32")
        buf = np.zeros((1,576),dtype="float32")
        length = source.getnframes()
        probs = []
        quiet_start = None
        self.quiet = []
        for pos in range(0,length,512):
            if pos%(32*512)==0:
                check()
                progress("神经网络语音检测",pos*5//length)
            pcm = np.frombuffer(source.readframes(512),"<i2")
            if len(pcm) and pcm.max()<=32 and pcm.min()>=-32:
                if quiet_start is None:
                    quiet_start = pos
            elif quiet_start is not None:
                if pos-quiet_start>=RATE*.32:
                    self.quiet.append((quiet_start//16,pos//16))
                quiet_start = None
            buf[0,64:] = 0
            buf[0,64:64+len(pcm)] = pcm/32768
            p,state = model.run(None,{"input":buf,"state":state,"sr":np.array(RATE,dtype="int64")})
            probs.append(float(p.flat[0]))
            buf[0,:64] = buf[0,-64:]
        if quiet_start is not None and length-quiet_start>=RATE*.32:
            self.quiet.append((quiet_start//16,length//16))
        spans = vad_bounds(probs,length)
        self.turns = self.diarize(source,check,progress) if spans else []
        speech.extend((max(0,a//16-60),min(length//16,b//16+90)) for a,b in spans)
        return decode_plan(spans,length,self.turns)

    def align(self,source,start,end,text):
        if end-start < RATE*.35:
            return []
        if not hasattr(self,"vocab"):
            from opencc import OpenCC
            self.simplify = OpenCC("t2s").convert
            self.vocab = {line.split()[0]:int(line.split()[-1]) for line in
                          (self.folder/"tokens.txt").read_text(encoding="utf8").splitlines()}
        ids,positions = [],[]
        for i,ch in enumerate(text):
            k = self.vocab.get(self.simplify(ch).upper())
            if k and k>1:
                ids.append(k)
                positions.append(i)
        if not ids or len(ids)<.5*sum(c.isalnum() for c in text):
            return []
        source.setpos(start)
        x = np.frombuffer(source.readframes(end-start),"<i2")
        fb = features(x)
        logits,n = session(self.folder/"ctc.onnx").run(None,{"x":fb[None],"x_lens":np.array([len(fb)],"int64")})
        probs = logits[0,:int(n.flat[0])]
        path = ctc_path(probs,ids)
        if not path:
            return []
        # Reject unsupported alignments instead of presenting invented word times.
        confidence = np.mean([np.max(probs[a:b,k]) for (a,b),k in zip(path,ids)])
        if confidence < -8:
            return []
        marks = []
        for idx,(a,b) in zip(positions,path):
            t = start//16 + (a+b)*20
            label = next((name for u,v,name in self.turns if u<=t<v),"待定")
            marks.append((idx,t,label))
        self.aligned += 1
        return marks
