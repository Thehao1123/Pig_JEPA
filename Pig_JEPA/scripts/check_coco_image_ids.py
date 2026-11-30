import json
from collections import Counter
p='data/Pig_all/annotations/instances_train2017.json'
j=json.load(open(p,'r',encoding='utf-8'))
imgs = j.get('images',[])
img_ids = {img['id']: img['file_name'] for img in imgs}
print('num_images=', len(imgs))
for i,img in enumerate(imgs[:10]):
    print('img', i, 'id_type=', type(img['id']), 'id=', img['id'], 'file=', img.get('file_name'))
anns = j.get('annotations',[])
print('num_annotations=', len(anns))
ann_ids = [a['image_id'] for a in anns]
print('annotation image_id sample types:', Counter(type(x) for x in ann_ids).most_common())
# find missing
missing = []
for aid in set(ann_ids):
    if aid not in img_ids:
        missing.append(aid)
        if len(missing) > 20:
            break
print('missing_count=', len(missing))
print('missing_examples=', missing[:20])
# show a few annotations for the first missing id
if missing:
    mid = missing[0]
    print('\nFirst missing id example:', mid)
    for a in anns[:100]:
        if a['image_id'] == mid:
            print(a)
            break
