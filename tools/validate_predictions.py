from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
from common import load_jsonl


def check(inputs_path: str, predictions_path: str) -> dict:
    inputs=load_jsonl(inputs_path); preds=load_jsonl(predictions_path)
    expected=[r.get('id') for r in inputs]
    ids=[r.get('id') for r in preds]
    counter=Counter(ids)
    duplicates=sorted([k for k,v in counter.items() if k is not None and v>1])
    missing=sorted(set(expected)-set(ids)); extra=sorted(set(ids)-set(expected))
    bad_rows=[]
    for i,row in enumerate(preds,1):
        if set(row)!={'id','prediction'} or not isinstance(row.get('id'),str) or not isinstance(row.get('prediction'),str):
            bad_rows.append(i)
    return {'expected':len(expected),'submitted':len(preds),'missing':missing,'extra':extra,'duplicates':duplicates,'bad_rows':bad_rows,'valid':not(missing or extra or duplicates or bad_rows)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--caption-inputs',default='data/blind_caption_inputs.jsonl')
    ap.add_argument('--caption-predictions',default='submission_template/predictions/blind_stage1_caption.jsonl')
    ap.add_argument('--qa-inputs',default='data/blind_qa_inputs.jsonl')
    ap.add_argument('--qa-predictions',default='submission_template/predictions/blind_stage2_qa.jsonl')
    args=ap.parse_args()
    result={'caption':check(args.caption_inputs,args.caption_predictions),'qa':check(args.qa_inputs,args.qa_predictions)}
    result['valid']=result['caption']['valid'] and result['qa']['valid']
    print(json.dumps(result,indent=2,ensure_ascii=False))
    raise SystemExit(0 if result['valid'] else 2)

if __name__=='__main__':
    main()
