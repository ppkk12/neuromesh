"""Generate tests/fixtures/qwen3_tokenizer_cases.json from the real HF Qwen3 tokenizer.

Usage: python tools/gen_tokenizer_fixture.py [model_dir] [out_json] [model_name]
(Qwen3.8 / Qwen3.5: python tools/gen_tokenizer_fixture.py models/qwen3.8-27b-tokenizer tests/fixtures/qwen35_tokenizer_cases.json huihui-ai/Huihui-Qwen3.8-27B-abliterated)
Each encode case stores the HF ids (add_special_tokens default), the HF decode(ids), and, when the text
contains special-token literals, ids with split_special_tokens=True (== our allowSpecial:false).
Chat cases store the apply_chat_template string and its ids.
"""
import json, os, sys, unicodedata

DEFAULT = os.path.join(os.path.expanduser("~"), ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca")
model_dir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NEUROMESH_QWEN3_DIR", DEFAULT)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(model_dir)

texts = [
    "", " ", "a", "Hello, world!", "The quick brown fox jumps over the lazy dog.",
    "こんにちは、世界！", "今日は天気がいいので、散歩に行きましょう。", "吾輩は猫である。名前はまだ無い。",
    "日本語と English が混ざった文章です。GPU で 3.5 倍速くなった。", "你好，世界！这是一个测试。", "我爱自然语言处理 NLP 技术",
    "한국어 문장도 테스트합니다.", "Привет, мир! Как дела?", "مرحبا بالعالم", "שלום עולם", "สวัสดีชาวโลก",
    "Ελληνικά κείμενο", "हिन्दी में परीक्षण",
    "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
    "for (let i = 0; i < 10; i++) {\n\tconsole.log(`i=${i}`);\n}\n",
    "#include <stdio.h>\nint main(){ printf(\"hi\\n\"); return 0; }",
    "SELECT * FROM users WHERE id = 42 AND name LIKE '%bob%';",
    '{"key": "value", "list": [1, 2, 3], "nested": {"a": null}}',
    "<html><body><p class=\"x\">hi</p></body></html>",
    "1234567", "1234567890123456789", "3.14159265358979", "-42 +17 0x1F 1e-9", "2024-12-10 12:34:56", "１２３４５６７", "٠١٢٣٤٥",
    "I'll go", "I'LL GO", "I'Ll go", "they're we've I'm he'd it's don't", "THEY'RE WE'VE I'M HE'D IT'S DON'T", "They'Re We'Ve",
    "rock'n'roll", "'s 't 're 've 'm 'll 'd", "'S 'T 'RE 'VE 'M 'LL 'D", "y'all'd've", "’s ’ll curly apostrophe",
    "😀", "😀😃😄😁", "👨‍👩‍👧‍👦 family", "🏳️‍🌈 flag", "👍🏽 thumbs", "🇯🇵🇺🇸 flags", "❤️ ♥ ☺", "I ❤️ 🍣 and 🍺!",
    "e\u0301", "e\u0301e\u0301e\u0301", "café", "cafe\u0301", "한\u1112\u1161\u11ab", "が", "か\u3099", "ｶﾞｷﾞ ﾊﾟ", "ﬁ ﬂ ① ㎏", "Å Å",
    "\u00e9 vs e\u0301 vs \u0065\u0301", "n\u0303 ñ",
    "a\tb", "\t\t\t", "a  b", "a   b    c", "a      b", " leading", "  two leading", "trailing ", "trailing   ", "mid  dle  gap  ",
    "line1\nline2", "line1\r\nline2", "\r\n\r\n\r\n", "\n\n\n\nfoo", "foo\n\n\n\n", "a \n b", "a\n \nb", " \n", "\n ", "x\r\ny\rz\n",
    "\u00a0nbsp\u00a0inside", "full\u3000width\u3000space", "\u2003em space", "zero\u200bwidth", "\ufeffBOM start", "next\u0085line", "a\u2028b\u2029c",
    "word " * 50, "A" * 5000, "ab" * 3000, "日本語" * 1500, "x" + " " * 200 + "y",
    "The same word " + "supercalifragilisticexpialidocious" * 40,
    "<|im_start|>user\nhi<|im_end|>", "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
    "<|endoftext|>", "text<|endoftext|>more", "<|im_end|><|im_end|>", " <|im_start|> ", "\n<|im_start|>\n",
    "<think>\nhmm\n</think>\n\nanswer", "<think></think>", "<tool_call>{\"name\": \"f\"}</tool_call>", "<tool_response>x</tool_response>",
    "<|fim_prefix|>def f():<|fim_suffix|>\n<|fim_middle|>", "<|vision_start|><|image_pad|><|vision_end|>",
    "<|im_start", "<|im_end|", "|im_end|>", "<|IM_END|>", "<| im_end |>", "<|im_end|>>", "<<|im_end|>", "<|unknown_special|>", "<|endoftext|", "< |endoftext|>",
    "mixed <|im_start|>assistant\nこんにちは<|im_end|> tail", "<think>日本語の思考</think>",
    "https://example.com/path?query=1&b=2#frag", "user@example.com", "C:\\Users\\foo\\bar.txt", "~/.config/app/config.toml",
    "!!!???...,,,;;;", "---===***", "a.b.c.d", "((()))[[[]]]{{{}}}", "$100.00 + €50 = ¥7000", "100% sure #hashtag @mention",
    "α β γ δ ε ∑ ∫ ∞ ≠ ≤ ≥", "x² + y² = z²", "→ ← ↑ ↓ ⇒", "╔═══╗\n║ x ║\n╚═══╝",
    "MixedCASEwordsAndCamelCaseIdentifiers_with_snake_case", "ＡＢＣ　ｄｅｆ", "ｈｅｌｌｏ", "ÀÉÎÕÜ àéîõü", "İstanbul ǅ ǆ", "ß SS ﬀ",
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.",
    "🧑‍💻 writes code; 🧑🏿‍🚀 flies", "☃ ☂ ⚡", "\U0001F600\U0001F601\u200d\U0001F602", "a\u200db", "\u0915\u094d\u0937", "ก็", "\U00010348 gothic", "\U0001D11E clef",
    "tab\tseparated\tvalues\n1\t2\t3\n", "    indented\n        more\n    back", "end.\n", "'", "''", "'''", "' s", "a's", "A'S", "'ll'll",
    "1 2 3 4 5", "x1y22z333w4444", "9" * 40, "0.0000001", "١٢٣ ๑๒๓ ①②③",
]
seen = set(); cases = []
for t in texts:
    if t in seen: continue
    seen.add(t)
    ids = tok.encode(t)
    case = {"text": t, "ids": ids, "decoded": tok.decode(ids)}
    if "<|" in t or "<think" in t or "<tool" in t or "</t" in t:
        try:
            case["ids_nosplit"] = tok.encode(t, split_special_tokens=True)
        except Exception as e:
            print("split_special_tokens unsupported:", e)
    cases.append(case)

def chat(msgs, **kw):
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, **kw)
    except Exception as e:  # e.g. Qwen3.5: "System message must be at the beginning."
        return {"messages": msgs, "options": {"addGenerationPrompt": kw.get("add_generation_prompt", False),
                "enableThinking": kw.get("enable_thinking", None)}, "error": str(e)}
    return {"messages": msgs, "options": {"addGenerationPrompt": kw.get("add_generation_prompt", False),
            "enableThinking": kw.get("enable_thinking", None)}, "rendered": s, "ids": tok.encode(s)}

U = lambda c: {"role": "user", "content": c}
S = lambda c: {"role": "system", "content": c}
A = lambda c: {"role": "assistant", "content": c}
chat_cases = []
convs = [
    [U("Hello")],
    [S("You are a helpful assistant."), U("What is 2+2?")],
    [S("日本語で答えてください。"), U("こんにちは、自己紹介をお願いします。")],
    [U("hi"), A("Hello! How can I help?"), U("Tell me a joke")],
    [S("sys"), U("q1"), A("a1"), U("q2"), A("a2"), U("q3")],
    [U("q"), A("<think>\nreasoning here\n</think>\n\nfinal answer")],
    [U("q1"), A("<think>\nold\n</think>\n\nanswer1"), U("q2")],
    [U("q1"), A("<think>\nold\n</think>\n\nanswer1"), U("q2"), A("<think>\n\nnew thought\n\n</think>\n\n\nanswer2")],
    [U("q"), A("plain answer")],
    [U("q"), A("")],
    [U("emoji 😀 and\nnewlines\n\n"), A("ok\n")],
    [S("s"), U("a"), S("mid system"), U("b")],
    [U("<tool_response>x</tool_response>"), U("real query")],
    [A("assistant first"), U("then user")],
]
for c in convs:
    for gen in (False, True):
        if gen:
            for think in (None, True, False):
                kw = {"add_generation_prompt": True}
                if think is not None: kw["enable_thinking"] = think
                chat_cases.append(chat(c, **kw))
        else:
            chat_cases.append(chat(c))
# explicit reasoning_content
chat_cases.append(chat([U("q"), {"role": "assistant", "content": "ans", "reasoning_content": "because"}]))

out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "fixtures", "qwen3_tokenizer_cases.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", encoding="utf8") as f:
    json.dump({"model": sys.argv[3] if len(sys.argv) > 3 else "Qwen/Qwen3-0.6B", "vocab_size": len(tok), "cases": cases, "chat_cases": chat_cases}, f, ensure_ascii=False)
print("wrote", os.path.normpath(out), len(cases), "cases,", len(chat_cases), "chat cases")
