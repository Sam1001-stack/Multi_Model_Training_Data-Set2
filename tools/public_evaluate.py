from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path
from common import field_prf, load_jsonl, normalise_answer


def predictions_by_id(path: str):
    rows=load_jsonl(path)
    out={}
    for row in rows:
        if 'id' not in row or 'prediction' not in row:
            raise ValueError('Each prediction row needs id and prediction')
        if row['id'] in out:
            raise ValueError(f'Duplicate prediction ID: {row["id"]}')
        out[row['id']]=row['prediction']
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--task',choices=['caption','qa'],required=True)
    ap.add_argument('--gold',required=True)
    ap.add_argument('--predictions',required=True)
    args=ap.parse_args()
    gold=load_jsonl(args.gold); pred=predictions_by_id(args.predictions)
    expected={r['id'] for r in gold}
    missing=expected-set(pred); extra=set(pred)-expected
    if args.task=='caption':
        vals=[]; by_family=defaultdict(list)
        for row in gold:
            p,r,f=field_prf(row['target'],pred.get(row['id'],''))
            vals.append((p,r,f)); by_family[row.get('family','unknown')].append(f)
        result={
            'task':'caption','n':len(gold),'missing':len(missing),'extra':len(extra),
            'macro_precision':sum(v[0] for v in vals)/len(vals),
            'macro_recall':sum(v[1] for v in vals)/len(vals),
            'macro_f1':sum(v[2] for v in vals)/len(vals),
            'f1_by_family':{k:sum(v)/len(v) for k,v in sorted(by_family.items())},
        }
    else:
        correct=[]; by_family=defaultdict(list); by_task=defaultdict(list)
        for row in gold:
            ok=normalise_answer(pred.get(row['id'],''))==normalise_answer(row['answer'])
            correct.append(ok); by_family[row.get('family','unknown')].append(ok); by_task[row.get('task_type','unknown')].append(ok)
        result={
            'task':'qa','n':len(gold),'missing':len(missing),'extra':len(extra),
            'accuracy':sum(correct)/len(correct),
            'accuracy_by_family':{k:sum(v)/len(v) for k,v in sorted(by_family.items())},
            'accuracy_by_task_type':{k:sum(v)/len(v) for k,v in sorted(by_task.items())},
        }
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=='__main__':
    main()
