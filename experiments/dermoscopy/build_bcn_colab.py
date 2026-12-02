"""Build the Colab notebook for the frozen HAM10000 + BCN20000 experiment."""

import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys
from textwrap import dedent


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPLIT = ROOT / 'model/experiments/ham_bcn_grouped_v1'
BASELINE = ROOT / 'model/experiments/ham10000_grouped_v2/20261126T144100Z'
OUT = HERE / 'DermaScreen_HAM_BCN_Colab.ipynb'


def build(budget):
    summary = json.loads((SPLIT/'summary.json').read_text(encoding='utf-8'))
    baseline = json.loads((BASELINE/'metrics.json').read_text(encoding='utf-8'))
    original = json.loads((HERE/'DermaScreen_Grouped_Colab.ipynb').read_text(encoding='utf-8'))
    payload = {}
    for name, sha256 in summary['sha256'].items():
        data = (SPLIT/f'{name}.csv').read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError(f'Split checksum mismatch: {name}')
        payload[name] = base64.b64encode(gzip.compress(data,mtime=0)).decode()

    cells = []
    def code(source):
        source = dedent(source).strip()+'\n'
        compile(source,'<Colab>','exec')
        cells.append({'cell_type':'code','metadata':{},'source':source,
                      'execution_count':None,'outputs':[]})

    cells.append({'cell_type':'markdown','metadata':{},'source':(
        '# ДермаСкрин — MobileNetV2 на HAM10000 + BCN20000\n\n'
        'Размеченные дерматоскопические снимки. HAM validation и HAM test фиксированы, '
        'BCN holdout сгруппирован по образованиям. Порог выбирается на HAM validation '
        'при бюджете ложных сигналов базовой модели. Обе тестовые части читаются для '
        'оценки после фиксации модели и порога.'
    )})
    init = original['cells'][1]['source']
    code(init.replace("Path('/content/ham10000')","Path('/content/dermascreen_bcn_data')")
             .replace("f'dermascreen-grouped-v2-{RUN_ID}'","f'dermascreen-ham-bcn-{RUN_ID}'"))
    code(
        'SPLIT_SUMMARY = '+repr(summary)+'\n'
        'BASELINE_METRICS = '+repr(baseline['by_image'])+'\n'
        'BASELINE_VAL = '+repr(budget)+'\n'
        'COMPRESSED_CSV = '+repr(payload)+'\n'+dedent("""
        parts = {}
        for name, encoded in COMPRESSED_CSV.items():
            data = gzip.decompress(base64.b64decode(encoded))
            require(hashlib.sha256(data).hexdigest()==SPLIT_SUMMARY['sha256'][name],
                    f'Контрольная сумма {name}')
            parts[name] = pd.read_csv(io.BytesIO(data))
            (OUT / f'{name}.csv').write_bytes(data)
        combined = pd.concat([df.assign(split=name) for name, df in parts.items()], ignore_index=True)
        require(combined.image_id.is_unique,'Повторяющиеся идентификаторы снимков')
        for group in ('lesion_id','group_id'):
            require(combined.groupby(['source',group]).split.nunique().max()==1,
                    f'Пересечение по {group}')
        for name, df in parts.items():
            require(len(df)==SPLIT_SUMMARY['counts'][name]['images'],f'Неверное число {name}')
            require((df.label==df.dx.isin(HIGH_CODES).astype(int)).all(),f'Ошибочные метки {name}')
            print(name, len(df), 'фото меланомы', int(df.dx.eq('mel').sum()))
        for name in ('val','test'):
            ham = parts[name].drop(columns='source').to_csv(index=False,lineterminator='\\n').encode()
            require(hashlib.sha256(ham).hexdigest()==SPLIT_SUMMARY['ham_manifest_sha256'][name],
                    f'Изменён исходный HAM {name}')
        (OUT / 'split_summary.json').write_text(json.dumps(SPLIT_SUMMARY,indent=2),encoding='utf-8')
        """)
    )
    code("""
        from concurrent.futures import ThreadPoolExecutor
        from time import time, monotonic
        from urllib.request import Request, urlopen
        from zipfile import ZipFile

        ARCHIVES = {
            'HAM': ('https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_Training_Input.zip',
                    2771732744, '"9b312b624f6fac8bc3b8356e6cc68d75-53"', None),
            'BCN': ('https://ndownloader.figshare.com/files/45833178',
                    6368901290, None, '2293c9c654a3f76d6506a57ad17cddd1'),
        }

        def download_archive(source, folder):
            url, size, etag, md5 = ARCHIVES[source]
            archive = folder/'dataset.zip'
            if not archive.exists() or archive.stat().st_size!=size:
                stage = folder/'download_parts'
                stage.mkdir(exist_ok=True)
                chunk = 64 * 1024 * 1024
                def fetch(index):
                    lo = index*chunk
                    hi = min(lo+chunk, size)-1
                    dst = stage/f'{index:03d}.part'
                    if dst.exists() and dst.stat().st_size==hi-lo+1:
                        return dst
                    headers = {'Range':f'bytes={lo}-{hi}'}
                    if etag:
                        headers['If-Match'] = etag
                    for attempt in range(4):
                        # New query string asks Figshare for a fresh, time-limited redirect.
                        src = f'{url}?part={index}&t={int(time())}' if source=='BCN' else url
                        try:
                            tmp = dst.with_suffix('.tmp')
                            with urlopen(Request(src,headers=headers),timeout=40) as r:
                                require(r.status==206 and r.headers.get('Content-Range')==f'bytes {lo}-{hi}/{size}',
                                        f'Неверный диапазон HTTP {source} {index}')
                                with tmp.open('wb') as out:
                                    shutil.copyfileobj(r,out,1024*1024)
                            require(tmp.stat().st_size==hi-lo+1, f'Неполная часть {index}')
                            tmp.replace(dst)
                            return dst
                        except (OSError,ValueError):
                            if attempt==3:
                                raise
                count = (size+chunk-1)//chunk
                print(f'Скачиваю {source}: {count} частей',flush=True)
                start = monotonic()
                with ThreadPoolExecutor(max_workers=8) as pool:
                    parts = []
                    for p in pool.map(fetch,range(count)):
                        parts.append(p)
                        if len(parts)%8==0 or len(parts)==count:
                            print(f'{source}: {len(parts)}/{count}, {monotonic()-start:.0f} сек.',flush=True)
                tmp = archive.with_suffix('.assembling')
                with tmp.open('wb') as out:
                    for part in parts:
                        with part.open('rb') as stream:
                            shutil.copyfileobj(stream,out,1024*1024)
                require(tmp.stat().st_size==size,'Неверный размер собранного ZIP')
                tmp.replace(archive)
            if md5:
                with archive.open('rb') as f:
                    require(hashlib.file_digest(f,'md5').hexdigest()==md5,f'Неверный MD5 {source}')
            return archive

        def source_paths(source):
            folder = DATA_DIR/source
            folder.mkdir(parents=True,exist_ok=True)
            paths = folder/'images'
            names = set(combined.loc[combined.source.eq(source),'image_id'])
            wanted = {f'{i}.jpg' if source=='HAM' else i for i in names}
            require(all(Path(n).name==n for n in wanted),'Unexpected filename')
            current = {p.name for p in paths.glob('*.jpg')}
            if not wanted.issubset(current):
                archive = download_archive(source,folder)
                paths.mkdir(exist_ok=True)
                with ZipFile(archive) as z:
                    entries = {Path(info.filename).name:info for info in z.infolist()
                               if Path(info.filename).name in wanted}
                    require(entries.keys()==wanted,f'ZIP {source} не покрывает список')
                    for name, info in entries.items():
                        output = paths/name
                        if output.is_file() and output.stat().st_size==info.file_size:
                            continue
                        temp = output.with_suffix('.tmp')
                        with z.open(info) as src, temp.open('wb') as dst:
                            shutil.copyfileobj(src,dst)
                        temp.replace(output)
            print(f'{source}: {len(wanted)} файлов готовы',flush=True)
            return {i:str(paths/(f'{i}.jpg' if source=='HAM' else i)) for i in names}

        files = {source:source_paths(source) for source in ('HAM','BCN')}
        for part in parts.values():
            part['path'] = [files[src][i] for src,i in zip(part.source,part.image_id)]
        print('Списки и файлы готовы. Начинается подготовка модели.',flush=True)
    """)
    pipeline = original['cells'][4]['source']
    pipeline = pipeline.replace(
        "    if training:\n        ds = ds.shuffle(len(part), seed=SEED, reshuffle_each_iteration=True)\n",
        ""
    ).replace(
        "    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE)",
        "    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE)\n"
        "    if training:\n"
        "        ds = ds.cache(str(OUT.parent / f'.ham-bcn-train-{RUN_ID}'))\n"
        "        ds = ds.shuffle(512, seed=SEED, reshuffle_each_iteration=True)\n"
        "    ds = ds.batch(BATCH_SIZE)"
    ).replace(
        "ds.map(lambda images, labels: (augment(images, training=True), labels))",
        "ds.map(lambda images, labels: (augment(images, training=True), labels), "
        "num_parallel_calls=tf.data.AUTOTUNE)"
    ).replace(
        "make_dataset(parts['train'], training=True)",
        "make_dataset(parts['train'].sample(frac=1,random_state=SEED), training=True)"
    )
    code(pipeline)
    code(original['cells'][5]['source'])
    fine = original['cells'][6]['source'].split('precision, recall, thresholds')[0]
    code(fine+dedent("""
        neg = val_y == 0
        scores_neg = np.sort(val_p[neg])[::-1]
        allowed = BASELINE_VAL['val_fp']
        require(len(scores_neg)==BASELINE_VAL['val_neg'] and 0<=allowed<len(scores_neg),
                'Изменились условия сравнения на HAM validation')
        threshold = float(np.nextafter(scores_neg[allowed], np.float32(np.inf)))
        val_pred = val_p >= threshold
        mel_mask = parts['val'].dx.eq('mel').to_numpy()
        require(int((val_pred & neg).sum())<=allowed, 'Превышен бюджет ложных сигналов')
        operating_point = {
            'threshold':threshold,'val_false_positives':int((val_pred & neg).sum()),
            'val_negatives':int(neg.sum()),'val_melanoma_flagged':int((val_pred&mel_mask).sum()),
            'val_melanoma_total':int(mel_mask.sum())
        }
        print('Порог и сравнение на HAM validation:',operating_point,'| baseline:',BASELINE_VAL)
    """))
    evaluate = original['cells'][7]['source'].split('def evaluate(frame):',1)[1].split('\ngroups =',1)[0]
    code('def evaluate(frame):'+evaluate+dedent("""
        metrics = {
            'run_id':RUN_ID,'split':SPLIT_SUMMARY['name'],'selected_phase':selected,
            'validation_ap':{'head':head_ap,'fine':fine_ap},
            'validation_operating_point':operating_point,
            'baseline_ham_test':BASELINE_METRICS,
            'baseline_ham_validation':BASELINE_VAL,
        }
        for name in ('test','bcn_holdout'):
            result = parts[name].drop(columns='path').copy()
            result['score'] = model.predict(make_dataset(parts[name]),verbose=0).ravel()
            result['predicted_label'] = (result.score>=threshold).astype(int)
            groups = result.groupby('group_id',as_index=False).agg(
                dx=('dx','first'),label=('label','first'),score=('score','max')
            )
            metrics[name] = {'by_image':evaluate(result),'by_group':evaluate(groups)}
            result.to_csv(OUT/f'{name}_predictions.csv',index=False)
        config = {
            'backbone':'mobilenet_v2','preprocess':'raw_255','img_size':list(IMAGE_SIZE),
            'threshold':threshold,'reference_probs': sorted(float(x) for x in val_p),
            'run_id':RUN_ID,'split':SPLIT_SUMMARY['name'],
            'roc_auc':metrics['test']['by_image']['roc_auc'],
            'average_precision':metrics['test']['by_image']['average_precision'],
        }
        (OUT/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
        model.save(OUT/'skin_model.keras')
        bundle = shutil.make_archive(str(OUT),'zip',root_dir=OUT)
        print(json.dumps(metrics,indent=2))
        print('Архив результата:',bundle)
    """))
    code(original['cells'][8]['source'])
    OUT.write_text(json.dumps(
        {'cells':cells,'metadata':original['metadata'],'nbformat':4,'nbformat_minor':0},
        ensure_ascii=False,indent=1
    )+'\n',encoding='utf-8')
    print(OUT.name,OUT.stat().st_size)


if __name__ == '__main__':
    build(json.loads(sys.argv[1]))

