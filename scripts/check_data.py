"""Validate supplied data using only the Python standard library."""
import json
from pathlib import Path
from itertools import combinations
root=Path(__file__).resolve().parents[1]
sets={};rows={}
for split,n in [('train',4000),('validation',500),('test',500)]:
    doc=json.loads((root/f'dataset/{split}/{split}.json').read_text())
    values={k:set() for k in ['title','context','id','question']};items=[]
    for article in doc['data']:
        values['title'].add(article['title'].strip())
        for para in article['paragraphs']:
            values['context'].add(para['context'].strip())
            for q in para['qas']:
                values['id'].add(str(q['id']).strip());values['question'].add(q['question'].strip())
                items.append(dict(q,context=para['context']))
                for ans in q['answers']:
                    start=ans['answer_start'];text=ans['text']
                    assert para['context'][start:start+len(text)]==text,(split,q['id'],'answer offset')
    assert len(items)==n and len(values['id'])==n
    assert sum(bool(x['is_impossible']) for x in items)==n//2
    sets[split]=values;rows[split]={str(x['id']):x for x in items}
    print(split,n,'两类各半，题号唯一，答案位置通过')
for a,b in combinations(sets,2):
    overlap={k:len(sets[a][k]&sets[b][k]) for k in sets[a]}
    assert not any(overlap.values()),(a,b,overlap)
    print(a,b,'跨集合交集',overlap)
test={str(x['id']):x for x in map(json.loads,(root/'baseline/dev-zen-balanced-500.jsonl').read_text().splitlines())}
assert test.keys()==rows['test'].keys()
for id,row in test.items():
    for key in ['context','question','answers','is_impossible']:
        assert row[key]==rows['test'][id][key],(id,key)
print('测试集 JSON 与评分 JSONL 内容一致')
