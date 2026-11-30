import sys
sys.path.insert(0, '.')
from src.dataset.coco import CocoDetectionDataset
from pathlib import Path
p = Path('data/Pig_all')
d = CocoDetectionDataset(img_folder=p/'val2017', ann_file=p/'annotations'/'instances_val2017.json', train=False)
print('len ids=', len(d.ids))
print('first 20 ids sample:', d.ids[:20])
print("contains '2'?:", ('2' in d.ids))
print("contains 2?:", (2 in d.ids))
# print types of ids
from collections import Counter
print('id types sample:', Counter(type(i) for i in d.ids).most_common())
# try to access image for each id and print if KeyError
for idx, iid in enumerate(d.ids[:50]):
    try:
        img, anns = d.__getitem__(idx)
    except Exception as e:
        print('error at idx', idx, 'id', iid, type(iid), 'err', repr(e))
        break
print('done')
