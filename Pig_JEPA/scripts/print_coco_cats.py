import json
p='data/Pig_all/annotations/instances_train2017.json'
with open(p,'r',encoding='utf-8') as f:
    j=json.load(f)
cats=j.get('categories',[])
print('num_categories=',len(cats))
for c in cats[:20]:
    print(c)
