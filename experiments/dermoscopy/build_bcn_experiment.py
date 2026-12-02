"""Build the HAM10000 + BCN20000 experiment lists from the verified local archives."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import zlib

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.fft import dctn
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
BCN = DATA / 'bcn20000'
BASE = ROOT / 'model/experiments/ham10000_grouped_v2'
OUT = ROOT / 'model/experiments/ham_bcn_grouped_v1'
MAP = {'MEL':'mel', 'NV':'nv', 'BCC':'bcc', 'BKL':'bkl', 'DF':'df', 'VASC':'vasc'}
POS = {'mel','bcc','akiec'}


def require(check, message):
    if not check:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def phash(gray):
    rgb = np.asarray(gray.resize((32,32), Image.Resampling.LANCZOS), dtype=np.float32)
    freq = dctn(rgb, norm='ortho')[:8,:8].ravel()[1:]
    bits = np.packbits(freq > np.median(freq))
    return int.from_bytes(bits, 'big')


def fingerprint(item):
    path, key, crc = item
    data = path.read_bytes()
    if crc is not None:
        require(zlib.crc32(data) == crc, 'JPEG CRC mismatch: ' + path.name)
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert('RGB')
        gray = rgb.convert('L')
        w,h = rgb.size
        pixel = digest(f'{w}x{h}:'.encode() + rgb.tobytes())
        patch = gray.crop((int(.12*w),int(.12*h),int(.88*w),int(.88*h)))
        return key,digest(data),pixel,phash(gray),phash(patch)


def compute(items):
    with ThreadPoolExecutor(max_workers=8) as pool:
        result = {}
        for i,(key,file,pixel,whole,center) in enumerate(pool.map(fingerprint,items),1):
            result[key] = (file,pixel,whole,center)
            if i % 4000 == 0:
                print('JPEG checked:',i,flush=True)
    return result


def image_pairs(x,y,threshold=3,within=False):
    left = np.array(x,dtype=np.uint64)
    right = np.array(y,dtype=np.uint64)
    for i in range(0,len(left),256):
        block = left[i:i+256]
        # Whole image and a central crop reduce sensitivity to common borders.
        distance = np.minimum.reduce([
            np.bitwise_count(block[:,a,None] ^ right[None,:,b])
            for a in (0,1) for b in (0,1)
        ])
        r,c = np.where(distance <= threshold)
        for u,v in zip(r,c):
            if not within or i+u < v:
                yield i+u,v,int(distance[u,v])


def main():
    meta = pd.read_csv(BCN/'bcn20000_metadata.csv').set_index('bcn_filename')
    cand = pd.read_csv(BCN/'bcn_candidates.csv').set_index('bcn_filename')
    ham_meta = pd.read_csv(DATA/'HAM10000_metadata.csv').set_index('image_id')
    supplied = pd.read_csv(BCN/'bcn_suspicious_pairs.csv')
    require(len(meta)==12413 and meta.index.is_unique and len(ham_meta)==10015, 'metadata coverage')
    require(cand.index.is_unique and set(cand.index)<=set(meta.index),'candidate ids')
    require(cand['diagnosis'].eq(meta.diagnosis.loc[cand.index]).all(),'candidate diagnoses')
    require(cand['ham_dx'].eq(cand.diagnosis.map(MAP)).all(),'candidate class mapping')
    require(cand['lesion_id'].eq(meta.lesion_id.loc[cand.index]).all(),'candidate lesion ids')
    require({p.name for p in (BCN/'images').glob('*.jpg')}==set(meta.index),'local files')
    with ZipFile(BCN/'bcn20000_train.zip') as src:
        jpg = [m for m in src.infolist() if m.filename.lower().endswith('.jpg')]
        crcs = {Path(m.filename).name:m.CRC for m in jpg}
    require(set(crcs)==set(meta.index) and len(jpg)==len(crcs),'ZIP coverage')

    print('Fresh hash and CRC audit',flush=True)
    hx = compute([(DATA/'images'/f'{i}.jpg',i,None) for i in ham_meta.index])
    bx = compute([(BCN/'images'/i,i,crcs[i]) for i in meta.index])
    parent = {}

    def root(x):
        while x in parent:
            x = parent[x]
        return x

    def union(a,b):
        a,b = sorted((root(a),root(b)))
        if a!=b:
            parent[b] = a

    by_file,by_pixel = defaultdict(list),defaultdict(list)
    for name, (f,p,_,_) in bx.items():
        by_file[f].append(name)
        by_pixel[p].append(name)
    ham_file = {f for f,_,_,_ in hx.values()}
    ham_pixel = {p for _,p,_,_ in hx.values()}
    sha_cross = {n for n,(f,_,_,_) in bx.items() if f in ham_file}
    pixel_cross = {n for n,(_,p,_,_) in bx.items() if p in ham_pixel}
    conflict_exact = set()
    for groups in (by_file,by_pixel):
        for names in groups.values():
            if len(names)<2:
                continue
            lesions = meta.loc[names,'lesion_id'].tolist()
            for lesion in lesions[1:]:
                union(lesions[0],lesion)
            if meta.loc[names,'diagnosis'].nunique()>1:
                conflict_exact.update(names)

    bnames = list(bx)
    hnames = list(hx)
    binocular = [v[2:] for v in bx.values()]
    hviews = [v[2:] for v in hx.values()]
    cross_extra = []
    for i,j,d in image_pairs(binocular,hviews):
        cross_extra.append((bnames[i],hnames[j],d))
    internal = []
    for i,j,d in image_pairs(binocular,binocular,within=True):
        a,b = bnames[i],bnames[j]
        if meta.at[a,'lesion_id'] == meta.at[b,'lesion_id']:
            continue
        internal.append((a,b,d))
        union(meta.at[a,'lesion_id'],meta.at[b,'lesion_id'])

    near = supplied[supplied.type.eq('near_candidate')]
    cross_names = set(near.bcn_filename) | {n for n,_,_ in cross_extra} | sha_cross | pixel_cross
    reserved = {root(meta.at[n,'lesion_id']) for n in cross_names}
    meta['group_id'] = meta.lesion_id.map(root)
    mixed = set(meta.groupby('group_id').diagnosis.nunique().loc[lambda s:s>1].index)
    clean = cand.join(meta[['group_id']]).copy()
    clean['exclude_reason'] = np.select(
        [clean.group_id.isin(reserved),clean.group_id.isin(mixed)],
        ['possible_overlap_with_ham','mixed_diagnoses_in_related_bcn_group'],default=''
    )
    # Preserve one representative when candidate files decode to identical RGB.
    keep = clean[clean.exclude_reason.eq('')].copy()
    pixels = pd.Series({n:bx[n][1] for n in keep.index})
    same_pixels = pixels[pixels.duplicated()].index
    clean.loc[same_pixels,'exclude_reason'] = 'duplicate_decoded_pixels'
    keep = clean[clean.exclude_reason.eq('')].copy()
    group_dx = keep.groupby('group_id').diagnosis.first()
    require(group_dx.groupby(group_dx).size().min()>=4,'Insufficient groups in a class')
    gt,gh = train_test_split(group_dx,test_size=.2,random_state=42,stratify=group_dx)
    bcn_train,hold = [keep[keep.group_id.isin(k.index)] for k in (gt,gh)]
    require(not set(bcn_train.group_id)&set(hold.group_id),'BCN group overlap')
    require(set(bcn_train.diagnosis)==set(hold.diagnosis)==set(MAP),'missing class')

    summary = json.loads((BASE/'summary.json').read_text(encoding='utf-8'))
    source_sha = {}
    tables = {}
    for name in ('train','val','test'):
        path = BASE/f'{name}.csv'
        source_sha[name] = digest(path.read_bytes())
        require(source_sha[name]==summary['sha256'][name],'HAM split modified')
        part = pd.read_csv(path)
        part.insert(0,'source','HAM')
        tables[name] = part

    def export_bcn(frame):
        return pd.DataFrame({
            'source':'BCN','image_id':frame.index,'lesion_id':frame.lesion_id,
            'dx':frame.ham_dx,'label':frame.ham_dx.isin(POS).astype(int),'group_id':frame.group_id,
        }).reset_index(drop=True)

    tables['train'] = pd.concat([tables['train'],export_bcn(bcn_train)],ignore_index=True)
    tables['bcn_holdout'] = export_bcn(hold)
    total = pd.concat([f.assign(part=n) for n,f in tables.items()])
    require(total.image_id.is_unique,'duplicate final image IDs')
    require(total.groupby(['source','group_id']).part.nunique().max()==1,'group leakage')
    require(total.groupby(['source','lesion_id']).part.nunique().max()==1,'lesion leakage')

    report = {
        'name':'ham_bcn_grouped_v1','seed':42,'ham_manifest_sha256':source_sha,
        'metadata_sha256':{'HAM':digest((DATA/'HAM10000_metadata.csv').read_bytes()),
                           'BCN':digest((BCN/'bcn20000_metadata.csv').read_bytes())},
        'candidates_original':len(cand),'candidates_audited':len(keep),
        'melanoma_images_audited':int(keep.diagnosis.eq('MEL').sum()),
        'melanoma_lesions_audited':int(keep.loc[keep.diagnosis.eq('MEL'),'lesion_id'].nunique()),
        'cross_source_identical_file_images':len(sha_cross),'cross_source_identical_pixels_images':len(pixel_cross),
        'bcn_internal_sha_duplicate_groups':sum(len(v)>1 for v in by_file.values()),
        'bcn_internal_exact_conflict_images':len(conflict_exact),
        'cross_source_dhash_pairs':len(near),'cross_source_phash_pairs':len(cross_extra),
        'bcn_internal_phash_cross_lesion_pairs':len(internal),
        'candidates_excluded':clean[clean.exclude_reason.ne('')].exclude_reason.value_counts().to_dict(),
        'counts':{},'sha256':{}
    }

    OUT.mkdir(parents=True,exist_ok=True)
    for name,part in tables.items():
        data = part.to_csv(index=False,lineterminator='\n').encode()
        (OUT/f'{name}.csv').write_bytes(data)
        report['sha256'][name] = digest(data)
        report['counts'][name] = {
            'images':len(part),'melanoma_images':int(part.dx.eq('mel').sum()),
            'groups':len(part[['source','group_id']].drop_duplicates()),
            'source':part.source.value_counts().to_dict(),
        }
    clean.to_csv(OUT/'bcn_candidate_audit.csv',lineterminator='\n')
    pd.DataFrame(cross_extra,columns=['bcn_filename','ham_image_id','distance']).to_csv(
        OUT/'additional_cross_source_pairs.csv',index=False,lineterminator='\n')
    pd.DataFrame(internal,columns=['bcn_filename','other_bcn_filename','distance']).to_csv(
        OUT/'additional_internal_pairs.csv',index=False,lineterminator='\n')
    (OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()

