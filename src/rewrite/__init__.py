"""Local encoder-decoder adapter. Import ML packages only for nonempty B/C requests."""
from functools import cached_property
from pathlib import Path


class LocalRewriter:
    def __init__(self, directory):
        self.directory = Path(directory)

    @cached_property
    def backend(self):
        if not self.directory.is_dir():
            raise FileNotFoundError(f"缺少本地转换模型目录 {self.directory}")
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("请安装 yuesense[rewrite] 的可选依赖") from exc
        tokenizer = AutoTokenizer.from_pretrained(self.directory, local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.directory, local_files_only=True)
        return tokenizer, model.eval()

    def rewrite(self, text: str) -> str:
        if not text.strip():
            return ""
        tokenizer, model = self.backend
        tokens = tokenizer(text.strip(), return_tensors="pt")
        ids = model.generate(**tokens, do_sample=False, max_new_tokens=256)
        return tokenizer.decode(ids[0], skip_special_tokens=True).strip()


rewrite = LocalRewriter("models/rewrite").rewrite
