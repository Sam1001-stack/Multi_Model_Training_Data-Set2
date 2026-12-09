from __future__ import annotations
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

PAIR_RE = re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*=\s*([^;\n,|]+)")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows=[]
    with Path(path).open('r',encoding='utf-8') as f:
        for line_no,line in enumerate(f,1):
            if not line.strip():
                continue
            try:
                obj=json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f'{path}:{line_no}: invalid JSON: {e}') from e
            if not isinstance(obj,dict):
                raise ValueError(f'{path}:{line_no}: each line must be a JSON object')
            rows.append(obj)
    return rows


def normalise_value(value: Any) -> str:
    s=unicodedata.normalize('NFKC',str(value)).strip().upper()
    s=re.sub(r'\s+',' ',s)
    s=s.strip(' .,:;!?"\'`')
    # Normalise integer-like decimals such as 31.0 -> 31.
    if re.fullmatch(r'[+-]?\d+\.0+',s):
        s=str(int(float(s)))
    return s


def normalise_answer(value: Any) -> str:
    s=unicodedata.normalize('NFKC',str(value)).strip().lower()
    s=re.sub(r'\s+',' ',s)
    s=s.strip(' .,:;!?"\'`')
    # Remove a few non-semantic wrappers, but do not extract arbitrary substrings.
    for prefix in ('answer:','the answer is '):
        if s.startswith(prefix):
            s=s[len(prefix):].strip()
    if re.fullmatch(r'[+-]?\d+\.0+',s):
        s=str(int(float(s)))
    return s


def parse_pairs(text: Any) -> dict[str,str]:
    out={}
    for key,value in PAIR_RE.findall(str(text)):
        out[normalise_value(key)]=normalise_value(value)
    return out


def field_prf(target: Any, prediction: Any) -> tuple[float,float,float]:
    gold=set(parse_pairs(target).items())
    pred=set(parse_pairs(prediction).items())
    if not gold and not pred:
        return 1.0,1.0,1.0
    tp=len(gold & pred)
    precision=tp/len(pred) if pred else 0.0
    recall=tp/len(gold) if gold else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    return precision,recall,f1
