import json
import shutil
from pathlib import Path

root = Path('data/Pig_all/annotations')
files = ['instances_train2017.json','instances_val2017.json']
for fname in files:
    p = root / fname
    backup = root / (fname + '.bak')
    print('Processing', p)
    shutil.copy2(p, backup)
    with open(p,'r',encoding='utf-8') as f:
        j = json.load(f)
    # increment category ids in categories
    if 'categories' in j and isinstance(j['categories'], list):
        for c in j['categories']:
            if 'id' in c:
                c['id'] = int(c['id']) + 1
    # increment category_id in annotations
    if 'annotations' in j and isinstance(j['annotations'], list):
        for a in j['annotations']:
            if 'category_id' in a:
                a['category_id'] = int(a['category_id']) + 1
    # write back
    with open(p,'w',encoding='utf-8') as f:
        json.dump(j,f,ensure_ascii=False)
    print('Wrote updated', p, ' (backup at', backup, ')')
print('Done')
