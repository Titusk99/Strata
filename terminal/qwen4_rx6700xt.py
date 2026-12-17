"""Opt-in Qwen4 Compact v3 runner for Windows RDNA2. See docs/RX6700XT.md."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

from strata_control import qwen4_family as family
from tools.qwen35.q36_harness import Eng


def source(root, name):
    return root / family.REMOTE_NAMES.get(name, name)


MODEL = "Qwen4-35B-A3B-Compact.strata"
PLE = "Qwen4-35B-A3B-PLE-Q4.gguf"
MTP = "Qwen4-35B-A3B-MTP.strata"


def prepare(root):
    import setup

    for name in (MODEL, PLE, MTP, *family.TOKENIZER_FILES):
        size, digest = (family.FILES | family.TOKENIZER_FILES)[name]
        path = source(root, name)
        if path.stat().st_size != size:
            raise ValueError(f"Incomplete file: {path}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA256 mismatch: {path}")
    result = setup.qwen4_main_prepare(
        family.main_paths(root, "Compact"), source(root, MODEL), source(root, PLE),
        {name: root / name for name in family.TOKENIZER_FILES},
        mtp_strata=source(root, MTP), build="Compact")
    if not result["ok"] or not result["mtp_ok"]:
        raise RuntimeError(result)


FAST_ENV = {
    "STRATA_PREFILL_CPU_SHARE": "0",
    "STRATA_SH_STREAM": "0",
    "STRATA_SIDE_MIXER": "0",
    "STRATA_VERIFY_DEVICE_HITS": "1",
    "STRATA_VERIFY_ASYNC_LAUNCH": "1",
    "STRATA_RDNA23": "0",
}


def arguments(root, spec, fast=True):
    paths = family.main_paths(root, "Compact")
    args = family.main_engine_args(
        paths, source(root, PLE), ctx=8192, kv="int8", build="Compact", backend="hip",
        mtp_rt=paths["mtp_rt"] if spec else None, spec_k=spec or None
    ) + ["--prompt-cache", "0", "--vram-reserve-mib", str(1152 if fast else family.wddm_reserve_floor_mib(12)),
         "--ram-keep-gib", str(family.ram_keep_gib(32))]
    if fast:
        # Q4S on HIP serves misses on the CPU. Skip the unused PCIe branch.
        args[args.index("--prefill") + 1] = "512"
        args += ["--pcie-frac", "0", "--adapt-swaps", "8"]
    return args


def encode(tok, text):
    prompt = ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
              f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think></think>")
    return tok.encode(prompt, add_special_tokens=False).ids


PROMPTS = [
    "Traduis en français chaque ligne de ce dialogue japonais en conservant les numéros.\n"
    "1. 今日は少し早く来たんですね。\n2. 雨が降る前に、もう一度走っておきたくて。\n"
    "3. 無理はしないでくださいね。\n4. うん、約束するよ。\n5. じゃあ、また明日！\n"
    """6. あれ、もう帰るの？
7. うん。明日も朝早いからね。
8. そうだね。私もそろそろ帰ろうかな。
9. 駅まで一緒に行こうよ。
10. いいね！ 途中で本屋さんに寄ってもいい？
11. もちろん。何か探してるの？
12. 前に話してた小説の続き、今日発売なんだって。
13. それなら私も読みたいな。
14. 読み終わったら貸してあげる！
15. ありがとう、楽しみにしてるね。""",
    "Write a Python function to merge sorted iterators using a heap. Include tests.",
]


class StreamingEngine(Eng):
    decoder = None

    def line(self, timeout=600):
        line = super().line(timeout)
        if self.decoder is not None and line and line.startswith("T "):
            part = self.decoder.step(self.tokenizer, int(line.split()[1]))
            if part:
                print(part, end="", flush=True)
        return line


def run(root, tok, spec, prompts, count, label, fast=True, stream=False):
    engine_type = StreamingEngine if stream else Eng
    engine = engine_type(str(root / "strata.exe"), arguments(root, spec, fast),
                 env=FAST_ENV if fast else family.MAIN_ENV,
                 log=root / f"{label}.log")
    try:
        engine.solo(encode(tok, "Bonjour"), 4)
        for text in prompts:
            ids = encode(tok, text)
            if len(ids) + count > 8192:
                raise ValueError("Prompt plus output exceeds 8192 tokens")
            if stream:
                from tokenizers.decoders import DecodeStream
                engine.tokenizer = tok
                engine.decoder = DecodeStream(skip_special_tokens=True)
            tokens, done, first, elapsed = engine.solo(ids, count)
            fields = done.split()
            if (not tokens or int(fields[1]) != len(tokens) or int(fields[2]) != len(ids)
                    or fields[5] not in ("length", "stop", "eos") or int(fields[8])):
                raise RuntimeError(done)
            print("" if stream else tok.decode(tokens), flush=True)
            print(f"{label} | {len(tokens)} tokens | {len(tokens)*1000/float(fields[4]):.1f} tok/s | {elapsed:.2f} s")
            yield dict(fast=fast, spec=spec, ids=tokens, seconds=elapsed, first=first, done=done,
                       decode=len(tokens)*1000/float(fields[4]),
                       prefill=len(ids)*1000/float(fields[3]))
    finally:
        engine.close()


def interactive():
    while True:
        try:
            text = input("Qwen4 > ").strip()
        except EOFError:
            return
        if text == "/quit":
            return
        if text:
            yield text


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--prompt")
    parser.add_argument("--interactive", action="store_true", help="Independent prompts, /quit exits")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--spec", type=int, choices=[0, 2, 3], default=3)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    root = args.folder.resolve()
    if args.prepare:
        prepare(root)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    if args.prompt or args.interactive:
        for _ in run(root, tok, args.spec, interactive() if args.interactive else [args.prompt],
                     1024, "prompt", not args.baseline, stream=True):
            pass
        return
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    results = []
    for i in range(args.rounds):
        for fast in ([False, True] if i % 2 == 0 else [True, False]):
            if b"League of Legends.exe" in subprocess.check_output(
                    ["tasklist", "/FI", "IMAGENAME eq League of Legends.exe"]):
                raise SystemExit("Game running. Benchmark stopped.")
            rows = list(run(root, tok, args.spec, PROMPTS, 256, f"pair-{i}-fast-{fast}", fast))
            results.append(rows)
            (root / "pairs.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    for fast in (False, True):
        for index in range(len(PROMPTS)):
            samples = [r[index] for r in results if r[index]["fast"] == fast]
            print(fast, index, "median", {k: statistics.median(s[k] for s in samples)
                  for k in ("decode", "prefill", "first", "seconds")})
    if any(row["ids"] != results[0][j]["ids"] for rows in results for j, row in enumerate(rows)):
        raise SystemExit("Greedy tokens differ. Inspect pairs.json before adopting a profile.")


if __name__ == "__main__":
    main()
