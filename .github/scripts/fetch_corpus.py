#!/usr/bin/env python3
"""Fetch real multi-script Wikipedia prose for CI benchmarks (with offline fallback per language)."""

import json
import os
import sys
import time
import urllib.parse
import urllib.request

# 15 scripts covering all workload languages (`en, cs, ru, ar, hi, ta, th, zh, ja, ko`) plus
# `el, vi, he, ka, fa` for the streaming benchmarks.
ARTICLES = {
    "en": ["Unicode", "UTF-8", "Algorithm", "Earth"],
    "cs": ["Unicode", "Čeština", "Praha", "Matematika"],
    "ru": ["Юникод", "Русский_язык", "Москва", "Математика"],
    "el": ["Unicode", "Ελληνική_γλώσσα", "Αθήνα", "Μαθηματικά"],
    "vi": ["Unicode", "Tiếng_Việt", "Hà_Nội", "Toán_học"],
    "ja": ["Unicode", "日本語", "東京", "数学"],
    "ko": ["유니코드", "한국어", "서울특별시", "수학"],
    "zh": ["Unicode", "汉语", "数学", "地球"],
    "ar": ["يونيكود", "اللغة_العربية", "رياضيات", "الأرض"],
    "he": ["יוניקוד", "עברית", "מתמטיקה", "כדור_הארץ"],
    "hi": ["यूनिकोड", "हिन्दी", "गणित", "पृथ्वी"],
    "ta": ["ஒருங்குறி", "தமிழ்", "கணிதம்", "புவி"],
    "th": ["ยูนิโคด", "ภาษาไทย", "คณิตศาสตร์", "โลก"],
    "ka": ["უნიკოდი", "ქართული_ენა", "მათემატიკა"],
    "fa": ["یونیکد", "زبان_فارسی", "ریاضیات"],
}

FALLBACKS = {
    "en": "The quick brown fox jumps over the lazy dog. Unicode normalization keeps text canonical across systems.\n",
    "cs": "Příliš žluťoučký kůň úpěl ďábelské ódy. Čeština používá háčky a čárky téměř v každém slově.\n",
    "ru": "Съешь же ещё этих мягких французских булок, да выпей чаю. Юникод объединяет письменности мира.\n",
    "el": "Καλημέρα κόσμε, η ελληνική γλώσσα χρησιμοποιεί τόνους και διαλυτικά σε πολλά φωνήεντα: ά έ ή ί ό ύ ώ ϊ ϋ.\n",
    "vi": "Tiếng Việt: Trường Đại học Quốc gia Hà Nội, nước Cộng hòa Xã hội Chủ nghĩa Việt Nam, ờ ở ỡ ư ơ ấ ầ ẩ ẫ ậ.\n",
    "ja": "日本語のひらがなとカタカナと漢字が混ざる文章です。がぎぐげご、ざじずぜぞ、だぢづでど、ばびぶべぼ、ぱぴぷぺぽ。\n",
    "ko": "한국어 위키백과는 한글 음절 조합과 분해를 시험하기 좋은 텍스트입니다. 다람쥐 헌 쳇바퀴에 타고파.\n",
    "zh": "汉字是汉语的书写系统，在统一码中占据了庞大的区块，常用于测试多字节文本处理速度。\n",
    "ar": "اللغة العربية لغة سامية غنية بالتشكيل والحركات، وتُكتب من اليمين إلى اليسار.\n",
    "he": "השפה העברית נכתבת מימין לשמאל וכוללת ניקוד וטעמי מקרא בטקסטים מסוימים.\n",
    "hi": "हिन्दी भारत की प्रमुख भाषा है जो देवनागरी लिपि में लिखी जाती है। मात्राएँ और संयुक्ताक्षर महत्वपूर्ण हैं।\n",
    "ta": "தமிழ் உலகின் தொன்மையான மொழிகளில் ஒன்றாகும். உயிர்மெய் எழுத்துக்கள் சிறப்பானவை.\n",
    "th": "ภาษาไทยมีวรรณยุกต์และสระลอยที่ต้องจัดลำดับให้ถูกต้องตามมาตรฐานยูนิโคด\n",
    "ka": "ქართული ენა დამწერლობით ერთ-ერთი უძველესი ენაა მსოფლიოში.\n",
    "fa": "زبان فارسی با الفبای فارسی نوشته می‌شود و در استاندارد یونیکد جایگاه مشخصی دارد.\n",
}

TARGET_BYTES = 4 * 1024 * 1024
HEADERS = {"User-Agent": "xanthos-ci-bench/0.1 (https://github.com/mightsleep/xanthos)"}


def fetch_article(lang: str, title: str) -> str:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "redirects": "1",
            "format": "json",
            "titles": title,
        }
    )
    url = f"https://{lang}.wikipedia.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    pages = data.get("query", {}).get("pages", {})
    return "\n".join(p.get("extract", "") for p in pages.values() if p.get("extract"))


def tile(text: str, target: int) -> bytes:
    raw = text.encode("utf-8")
    reps = (target + len(raw) - 1) // len(raw)
    return raw * reps


def main() -> None:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xanthos-corpus"
    os.makedirs(out_dir, exist_ok=True)
    for lang, titles in ARTICLES.items():
        chunks = []
        for title in titles:
            try:
                txt = fetch_article(lang, title)
                if len(txt) > 500:
                    chunks.append(txt)
            except Exception as exc:
                print(f"warn: {lang}/{title}: {exc}", file=sys.stderr)
            time.sleep(0.1)
        combined = "\n\n".join(chunks)
        if len(combined.encode("utf-8")) < 4096:
            print(f"warn: {lang} using fallback text", file=sys.stderr)
            combined = FALLBACKS[lang]
        lang_dir = os.path.join(out_dir, lang)
        os.makedirs(lang_dir, exist_ok=True)
        out_path = os.path.join(lang_dir, "wiki.txt")
        with open(out_path, "wb") as f:
            f.write(tile(combined, TARGET_BYTES))
        print(f"ready: {lang} (source {len(combined.encode('utf-8'))} B -> {TARGET_BYTES // (1024 * 1024)} MiB)")


if __name__ == "__main__":
    main()
