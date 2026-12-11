"""Read-only source/target class audit and contact sheets; no model inference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / 'AAgainPFC'
NAMES = {0: 'stand', 1: 'lying_down'}


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def label_counts(path):
    counts = Counter()
    for line in path.read_text().splitlines():
        if line.strip():
            fields = line.split()
            if len(fields) != 5 or fields[0] not in ('0', '1'):
                raise ValueError(f'Etiqueta inválida: {path}')
            counts[int(fields[0])] += 1
    return counts


def distribution(rows, split, group_type, group_id):
    stand = sum(r['stand'] for r in rows); lying = sum(r['lying_down'] for r in rows)
    total = stand + lying
    return {'split': split, 'group_type': group_type, 'group_id': group_id,
            'images': len(rows), 'stand': stand, 'lying_down': lying,
            'stand_pct': 100*stand/total if total else 0, 'lying_down_pct': 100*lying/total if total else 0,
            'images_both': sum(r['stand']>0 and r['lying_down']>0 for r in rows),
            'images_stand_only': sum(r['stand']>0 and r['lying_down']==0 for r in rows),
            'images_lying_down_only': sum(r['stand']==0 and r['lying_down']>0 for r in rows),
            'images_empty': sum(r['stand']+r['lying_down']==0 for r in rows)}


def target_distribution(images, detections, scope, field, group):
    chosen = {r['image_name'] for r in images}
    rows = [r for r in detections if r['image_name'] in chosen]
    byclass = {cls: [float(r['confidence']) for r in rows if int(r['class_id'])==cls] for cls in NAMES}
    counts = Counter(int(r['class_id']) for r in rows)
    lying_images = {r['image_name'] for r in rows if int(r['class_id'])==1}
    videos = {r['video_id'] for r in images}
    total = sum(counts.values())
    return {'scope': scope, field: group, 'camera_provenance': 'unknown; no physical camera manifest',
            'video_provenance': 'explicit Student split_manifest; originally prefix-derived; physical identity not independently verified',
            'images': len(images), 'video_ids': len(videos), 'stand': counts[0], 'lying_down': counts[1],
            'stand_pct': 100*counts[0]/total if total else 0, 'lying_down_pct': 100*counts[1]/total if total else 0,
            'stand_confidence_mean': mean(byclass[0]) if byclass[0] else '',
            'stand_confidence_median': median(byclass[0]) if byclass[0] else '',
            'lying_down_confidence_mean': mean(byclass[1]) if byclass[1] else '',
            'lying_down_confidence_median': median(byclass[1]) if byclass[1] else '',
            'images_without_lying_down': len(chosen-lying_images),
            'labels_kind': 'Teacher predictions, NOT ground truth',
            'confidence_origin': 'approved enriched CSV' if scope=='approved_train' else 'historical unfiltered audit CSV'}


def contact_sheet(path, rows, title, detection_map):
    w,h = 400,340
    canvas = Image.new('RGB',(w*4,80+h*((len(rows)+3)//4)), 'white')
    draw = ImageDraw.Draw(canvas)
    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font = ImageFont.truetype(font_path,14) if Path(font_path).exists() else ImageFont.load_default()
    draw.text((12,8),title,fill='black',font=font)
    draw.text((12,30),'Cajas verdes = pseudo stand; ausencia de lying NO prueba ausencia real.',fill='black',font=font)
    draw.text((12,52),'Camara fisica desconocida. Video = ID del manifiesto, sin verificacion independiente.',fill='black',font=font)
    for idx,r in enumerate(rows):
        image = Image.open(r['image_path']).convert('RGB')
        image.thumbnail((w-12,h-65))
        x = (idx%4)*w+6; y=80+(idx//4)*h
        canvas.paste(image,(x,y))
        for detection in detection_map[r['image_name']]:
            if int(detection['class_id'])==0:
                xc,yc,bw,bh = (float(detection[k]) for k in ['x_center','y_center','width','height'])
                draw.rectangle((x+(xc-bw/2)*image.width,y+(yc-bh/2)*image.height,
                                x+(xc+bw/2)*image.width,y+(yc+bh/2)*image.height),outline='lime',width=1)
        label = f"{r['image_name']} | video {r['video_id']} | cam: ?\nstand={r['stand']} lying={r['lying_down']} | {r['split']}"
        draw.multiline_text((x,y+h-60),label,fill='black',font=font)
    canvas.save(path)


def audit(output):
    if output.exists():
        raise FileExistsError(f'No se sobrescriben resultados existentes: {output}')
    source = BASE/'DatasetA_Teacher_v2'; run=BASE/'runs/YOLO_Teacher_DatasetA_v2'
    args = yaml.safe_load((run/'args.yaml').read_text())
    assert Path(args['data']).resolve() == (source/'dataset.yaml').resolve()
    summary_path=BASE/'DatasetA_AVA_analysis/DatasetA_AVA_annotation_summary.csv'
    summary=read_csv(summary_path)
    summary_by_name={Path(r['image']).name:r for r in summary}
    source_rows=[]
    for split in ['train','val']:
        for image in sorted((source/'images'/split).glob('*')):
            if image.suffix.lower() not in ['.jpg','.jpeg','.png']:
                continue
            metadata=summary_by_name[image.name]
            raw=BASE/metadata['image']
            digest=sha(image)
            if digest != sha(raw):
                raise ValueError(f'Procedencia source no coincide: {image}')
            label=source/'labels'/split/(image.stem+'.txt'); counts=label_counts(label)
            source_rows.append({'image_name': image.name,'split':split,'image_path':str(image),
                                'image_sha256':digest,'annotation_path':str(label),'annotation_sha256':sha(label),
                                'camera':metadata['camera'],'video_id':metadata['video_id'],
                                'provenance':'AVA summary explicit video_id/camera; raw image SHA256 matched',
                                'stand':counts[0],'lying_down':counts[1], 'annotation_kind':'source YOLO labels from AVA actions 1/2'})
    source_distribution=[]
    for split in ['train','val','all']:
        rows=[r for r in source_rows if split=='all' or r['split']==split]
        source_distribution.append(distribution(rows,split,'split','ALL'))
        for field in ['camera','video_id']:
            for group in sorted({r[field] for r in rows}):
                source_distribution.append(distribution([r for r in rows if r[field]==group],split,field,group))
    # Teacher numerical records: these are historical logs, not re-evaluation.
    history=read_csv(run/'results.csv')
    best=max(history,key=lambda r:float(r['metrics/mAP50-95(B)']))
    metrics=[]
    for context,row in [('best_history_epoch',best),('last_history_epoch',history[-1])]:
        metrics.append({'context':context,'class_name':'ALL','epoch':row['epoch'],
                        'Precision':row['metrics/precision(B)'],'Recall':row['metrics/recall(B)'],
                        'F1':'','AP50':row['metrics/mAP50(B)'],'AP50_95':row['metrics/mAP50-95(B)'],
                        'status':'numeric CSV; macro P/R; F1 not stored (do not derive macro F1 from macro P/R)',
                        'source':str(run/'results.csv')})
    # Manually transcribed numeric legends; NOT digitized/interpolated curve values.
    for name,ap in [('stand',.883),('lying_down',.918)]:
        metrics.append({'context':'saved_PR_plot_legend','class_name':name,'epoch':'unknown_plot_checkpoint',
                        'Precision':'','Recall':'','F1':'','AP50':ap,'AP50_95':'',
                        'status':'approximate; rounded numeric legend transcription, not exact per-class export',
                        'source':str(run/'BoxPR_curve.png')})
    metrics.append({'context':'saved_F1_plot_legend','class_name':'ALL','epoch':'unknown_plot_checkpoint',
                    'Precision':'','Recall':'','F1':.85,'AP50':'','AP50_95':'',
                    'status':'approximate macro F1 maximum from legend at confidence .453; not fixed conf .25',
                    'source':str(run/'BoxF1_curve.png')})
    # Preserve the raw visible confusion-matrix counts as a separate diagnostic.
    matrix=[[218,4,95],[6,152,52],[20,13,0]]
    matrix_rows=[{'predicted':namep,'annotated':nameg,'count':matrix[p][g],
                  'provenance':'transcribed integer annotation from confusion_matrix.png; original thresholds not explicitly exported'}
                 for p,namep in enumerate(['stand','lying_down','background'])
                 for g,nameg in enumerate(['stand','lying_down','background'])]

    split_manifest=read_csv(BASE/'DatasetB_Student_Split/split_manifest.csv')
    split_by_name={r['image']:r for r in split_manifest}
    approved_images=read_csv(ROOT/'results/pseudolabels_moral_v0_full/images.csv')
    approved_dets=read_csv(ROOT/'results/pseudolabels_moral_v0_full/pseudo_labels_audit.csv')
    approved_train=read_csv(ROOT/'manifests/phase5_train.csv')
    approved_by_name={r['image_name']:r for r in approved_train}
    assert len(approved_images)==369 and len(approved_dets)==6878
    assert Counter(r['class_name'] for r in approved_dets)==Counter({'stand':6842,'lying_down':36})
    detection_map=defaultdict(list)
    target_dets=[]
    for r in approved_dets:
        name=Path(r['source_image']).name
        assert r['split']=='legacy_train' and r['video_id']==split_by_name[name]['video_id']
        detection_map[name].append(r)
        target_dets.append({'image_name':name,'class_id':r['class_id'],'confidence':r['teacher_confidence']})
    target_images=[]
    for r in approved_images:
        name=Path(r['source_image']).name
        assert name in approved_by_name and r['image_sha256']==approved_by_name[name]['image_sha256']
        assert sha(Path(r['source_image']))==r['image_sha256']
        counts=Counter(int(d['class_id']) for d in detection_map[name])
        target_images.append({'image_name':name,'image_path':r['source_image'],'image_sha256':r['image_sha256'],
                              'camera':'unknown','video_id':r['video_id'],'split':r['split'],
                              'stand':counts[0],'lying_down':counts[1]})
    historical=read_csv(BASE/'DatasetB_pseudo/pseudo_labels_audit.csv')
    hist_dets=[{'image_name':r['image_name'],'class_id':r['class_teacher'],'confidence':r['confidence_teacher']} for r in historical]
    assert {r['image_name'] for r in hist_dets}==set(split_by_name)
    hist_images=[{'image_name':r['image'],'video_id':r['video_id'],'split':r['split']} for r in split_manifest]
    scopes=[('approved_train',target_images,target_dets),('historical_all',hist_images,hist_dets),
            ('historical_val',[r for r in hist_images if r['split']=='val'],hist_dets)]
    video_rows=[]; camera_rows=[]
    for scope,images,dets in scopes:
        camera_rows.append(target_distribution(images,dets,scope,'camera_id','unknown'))
        for video in sorted({r['video_id'] for r in images}):
            subset=[r for r in images if r['video_id']==video]
            video_rows.append(target_distribution(subset,dets,scope,'video_id',video))
    # Historical selection/filter comparison; confidence fields are unavailable in TXT labels.
    selection=[]
    for vid in sorted({r['video_id'] for r in split_manifest}):
        group=[r for r in split_manifest if r['video_id']==vid]
        unfiltered=Counter();filtered=Counter()
        for r in group:
            split=r['split'];name=Path(r['image']).stem+'.txt'
            unfiltered.update(label_counts(BASE/'DatasetB_Student_Split/sin_filtro/labels'/split/name))
            filtered.update(label_counts(BASE/'DatasetB_Student_Split/con_filtro/labels'/split/name))
        selection.append({'video_id':vid,'split':group[0]['split'],'raw_images':len(group),
                          'snapshot_unfiltered_images':len(group),'snapshot_filtered_images':len(group),
                          'unfiltered_stand':unfiltered[0],'unfiltered_lying_down':unfiltered[1],
                          'filtered_stand':filtered[0],'filtered_lying_down':filtered[1],
                          'discarded_stand':unfiltered[0]-filtered[0],
                          'discarded_lying_down':unfiltered[1]-filtered[1]})
    output.mkdir(parents=True)
    for filename,rows in [('source_class_distribution.csv',source_distribution),('source_image_inventory.csv',source_rows),
                          ('teacher_source_metrics.csv',metrics),('teacher_source_confusion_counts.csv',matrix_rows),
                          ('target_camera_distribution.csv',camera_rows),('target_video_distribution.csv',video_rows),
                          ('target_image_inventory.csv',target_images),('historical_selection_comparison.csv',selection)]:
        write_csv(output/filename,rows)
    # Every video with stand-only images contributes one chronological-name-selected image,
    # ordered by video. Show all eligible videos in pages, not only visually striking examples.
    only_stand=[r for r in target_images if r['stand']>0 and r['lying_down']==0]
    representatives=[]
    for vid in sorted({r['video_id'] for r in only_stand}):
        representatives.append(sorted([r for r in only_stand if r['video_id']==vid],key=lambda r:r['image_name'])[0])
    sheets=output/'contact_sheets';sheets.mkdir()
    selections=[]
    for start in range(0,len(representatives),16):
        rows=representatives[start:start+16]; filename=f'stand_only_videos_{start//16+1:02d}.jpg'
        contact_sheet(sheets/filename,rows,'Revision manual: una imagen stand-only por video elegible',detection_map)
        selections.extend(dict(r,sheet=filename,selection_rule='first sorted image per video with no lying pseudo-labels') for r in rows)
    write_csv(output/'contact_sheet_manifest.csv',selections)
    write_csv(output/'manual_review_template.csv',[{'image_name':r['image_name'],'video_id':r['video_id'],'camera':'unknown',
              'sheet':r['sheet'],'visible_lying_down':'','missed_lying_down':'','uncertain':'','reviewer':'','notes':''} for r in selections])
    train=next(r for r in source_distribution if r['split']=='train' and r['group_type']=='split')
    val=next(r for r in source_distribution if r['split']=='val' and r['group_type']=='split')
    target=camera_rows[0]
    highest=sorted([r for r in video_rows if r['scope']=='approved_train'],key=lambda r:(-r['lying_down_pct'],r['video_id']))
    evidence_paths=[run/'args.yaml',source/'dataset.yaml',summary_path,run/'results.csv',
                    run/'BoxPR_curve.png',run/'BoxF1_curve.png',run/'confusion_matrix.png',
                    ROOT/'results/pseudolabels_moral_v0_full/images.csv',
                    ROOT/'results/pseudolabels_moral_v0_full/pseudo_labels_audit.csv',
                    BASE/'DatasetB_Student_Split/split_manifest.csv',BASE/'DatasetB_pseudo/pseudo_labels_audit.csv',
                    BASE/'submuestrear_frames.py',BASE/'filtrar_calidad.py',BASE/'reconstruir_labels_teacher1.py']
    write_csv(output/'evidence_manifest.csv',[{'path':str(p),'sha256':sha(p)} for p in evidence_paths])
    report=f'''# Auditoría de desequilibrio — A → Teacher → pseudo B → Students

## 1. Dominio fuente exacto

`args.yaml` y `entrenar_teacher.py` apuntan a `{source}/dataset.yaml`. Imágenes fuente emparejadas por SHA-256
con DatasetA y por nombre con el resumen AVA que contiene camera/video_id explícitos. Las etiquetas usadas
se cuentan directamente en DatasetA_Teacher_v2/labels; NO en el modelo morfológico.

| Split | Imágenes | stand | lying_down | % lying | Ambas | Solo stand | Solo lying |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | {train['images']} | {train['stand']} | {train['lying_down']} | {train['lying_down_pct']:.2f} | {train['images_both']} | {train['images_stand_only']} | {train['images_lying_down_only']} |
| val | {val['images']} | {val['stand']} | {val['lying_down']} | {val['lying_down_pct']:.2f} | {val['images_both']} | {val['images_stand_only']} | {val['images_lying_down_only']} |

Las proporciones son de cajas, no prevalencia de animales únicos. Ver CSV por split/cámara/video y
source_image_inventory.csv para la lista de imágenes de cada composición. El resumen AVA se usa como
metadato de procedencia, no como sustituto de las etiquetas de entrenamiento. El script reconstruir_labels_teacher1.py
declara acciones AVA 1→stand y 2→lying, y un split por video buscando conservar proporciones;
no se ejecutó ningún script histórico. Los metadatos de morfología declaran 2072 objetos (1227/845),
que coinciden en cantidad y clases con A train+val ({train['stand']+train['lying_down']+val['stand']+val['lying_down']} cajas).
Eso no convierte la tabla morfológica en el dataset de entrenamiento del detector: este usa únicamente
201 imágenes train y 1659 cajas, con 50 imágenes/413 cajas reservadas para validación. Esta auditoría no
certifica independencia entre los datos usados para ajustar morfología y el split val del Teacher.

## 2. Resultados históricos del Teacher en A

Historial disponible: {len(history)} épocas. Mejor mAP50–95 en época {best['epoch']}:
P macro={float(best['metrics/precision(B)']):.5f}, R macro={float(best['metrics/recall(B)']):.5f},
mAP50={float(best['metrics/mAP50(B)']):.5f}, mAP50–95={float(best['metrics/mAP50-95(B)']):.5f}.
La curva PR guardada declara AP50 stand≈0.883 y lying_down≈0.918 (leyendas redondeadas).
La curva F1 global declara máximo≈0.85 a confianza≈0.453. No son métricas al umbral fijo .25.
P/R/F1 numéricos exactos por clase y AP50–95 por clase no están exportados; se dejan vacíos.
No se digitalizaron trazos ni se inventaron valores. La matriz PNG tiene conteos transcritos a un CSV
separado: son diagnóstico espacial, no el mismo matcher/umbral que AP. La implementación instalada
usa por defecto conf=.25 e IoU=.45 para matriz; los umbrales históricos exactos no se exportaron.
Las curvas son archivos agregados del run: no acreditan por sí solas el checkpoint/época que las generó.

## 3. Dominio objetivo: pseudoetiquetas, NO anotaciones reales

Train aprobado: {target['images']} imágenes, {target['stand']} stand y {target['lying_down']} lying_down
({target['lying_down_pct']:.3f}% lying). {target['images_without_lying_down']} imágenes sin pseudo lying.
Las confianzas medias/medianas y proporciones por video están en target_video_distribution.csv.
historical_all e historical_val se calculan de la auditoría histórica, no del CSV aprobado train-only;
son fuentes/condiciones históricas diferenciadas. El CSV histórico contiene {len(historical)} predicciones;
no se mezcla con las etiquetas reales de A ni del piloto.

No hay mapa verificable de cámaras físicas para B. target_camera_distribution.csv conserva el grupo
unknown; no interpreta los prefijos como cámaras. Los IDs de video provienen del manifiesto Student,
pero split_summary.json indica que se construyeron originalmente del prefijo. No se certifica su identidad
física/temporal de forma independiente. El script auditar_pseudo_labels.py llama camera_candidate a ese
prefijo; seleccionar_test_piloto.py también confunde cámara/video: no usarlo como evidencia de cámara física.

Mayor proporción lying en videos de train: {[(r['video_id'],r['lying_down'],round(r['lying_down_pct'],2)) for r in highest[:8]]}.
Videos con cero pseudo lying: {sum(r['lying_down']==0 for r in highest)} de {len(highest)}.

## 4. Selección, submuestreo y limpieza

El split histórico conserva las 461 imágenes: 369 train y 92 val, por 75/19 IDs.
Los snapshots filtrados y sin filtro tienen etiquetas para todos los nombres del manifiesto; el filtro
no elimina imágenes en estos snapshots. Cambio en cajas por video documentado en historical_selection_comparison.csv.
Train histórico pasa de 6842/36 a 6008/36: el filtrado no eliminó ninguna pseudo lying en ese snapshot.
Se verifican conteos actuales; la falta de logs previos impide reconstruir todo el proceso de extracción/selección.

submuestrear_frames.py agrupa por prefijo y selecciona frames[::cada] (default 150): puede perder eventos breves
o dejar distinta representación según duración/fps; no se conserva log de aplicación que demuestre su efecto en B.
filtrar_calidad.py usa nitidez Laplaciana (default 100) y está documentado para candidatos de A: podría sesgar
iluminación/cámara, pero no demuestra limpieza aplicada a B. No atribuirle causalmente la escasez lying sin logs.
La muestra dirigida de Experimento2 se selecciona por detecciones lying y su metadato dice que no estima prevalencia.
No se incorporó al train aprobado. Un desequilibrio en pseudoetiquetas no mide el desequilibrio real del dominio B.

## 5. Revisión visual pendiente

Se prepararon {len(representatives)} imágenes, una por cada video con ejemplos stand-only, en hojas de 16.
Regla reproducible: primer nombre ordenado de cada video elegible, no selección de escenas favorables.
Cada hoja muestra imagen, video, cámara desconocida y cajas stand ya existentes. No hay inferencia nueva.
manual_review_template.csv está vacío para completar por una persona. No se inventaron objetos omitidos ni
anotaciones nuevas. Las hojas son muestras de train, no un test. No confundir cero pseudo lying con cero vacas echadas.

## 6. Dónde aparece el deterioro: observaciones e hipótesis

1. **Desequilibrio en fuente:** lying tiene {train['lying_down_pct']:.2f}% de cajas train; no está ausente.
2. **Teacher en A:** AP50 histórico de lying≈.918; no se observa colapso de esta clase en esa curva fuente.
3. **Pseudo B:** lying tiene solo {target['lying_down_pct']:.3f}% de targets aprobados, ANTES de entrenar MORAL.
   Es la primera señal de escasez extrema de supervisión en este flujo, no una medición de recall sin GT.
4. **Fallos observados en piloto B:** según evaluación ya guardada, E0 tuvo 26 TP/49 FN lying (recall .3467);
   E1-150, E3-150 y E4-95 tuvieron 0 TP/75 FN a conf .25/IoU .50. No se ejecutaron nuevas inferencias.
5. **Cambio de dominio (hipótesis):** vista, escala, oclusión, densidad, posturas y confianza del Teacher pueden
   contribuir. Se necesita revisión humana del B train para distinguir baja prevalencia real de omisiones.
6. **Pérdida de conocimiento durante adaptación:** el deterioro a cero TP ya aparece en E1 uniforme; por tanto
   no es exclusivo de la ponderación morfológica. Compatible con adaptación sobre targets casi exclusivamente
   stand, pero no prueba causal de olvido ni identifica la primera época: faltan checkpoints intermedios.
   E4 tiene 95 épocas frente a 150 en E1/E3, y hay discrepancia batch 16 en YAML/8 en checkpoints.

El piloto sigue siendo desarrollo retrospectivo, con procedencia humana no auditada independientemente
y sin independencia por video verificada. Los AP de A y B usan distintos conjuntos y no son una estimación
causal emparejada del cambio de dominio. No modificar MORAL ni recomendar balance todavía como conclusión demostrada.
'''
    (output/'class_imbalance_report.md').write_text(report,encoding='utf-8')
    print(json.dumps({'source_train':train,'source_val':val,'target_train':target,
                      'top_target_videos':highest[:8],'contact_images':len(representatives),
                      'output':str(output)},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/class_imbalance_audit')
    audit(parser.parse_args().output)
