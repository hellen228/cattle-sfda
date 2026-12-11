"""Retrospective pilot evaluation; never trains or edits source labels/checkpoints."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from src.training_profiles import profile

ROOT = Path(__file__).resolve().parents[1]
NAMES = {0: "stand", 1: "lying_down"}
IOUV = torch.linspace(0.5, 0.95, 10)
LIMITATIONS = [
    "Piloto de desarrollo retrospectivo; no es un test independiente.",
    "Independencia por video no verificada: no hay video_id explícito de los pilotos.",
    "Anotación humana confirmada por la investigadora; procedencia/revisión no documentada independientemente. Existen propuestas Teacher históricas.",
    "E4-95 es parcial y tiene distinto presupuesto de E1-150/E3-150; diferencias no atribuibles causalmente a morfología.",
    "Las pérdidas ponderadas no son métricas directamente comparables de detección.",
    "args.yaml y marcadores registran batch 16, checkpoints train_args registran 8; batch efectivo pendiente de confirmación.",
    "Solo 30 imágenes, 75 objetos lying_down y una corrida por variante; no hay evidencia de significancia ni generalización final.",
]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    with Path(path).open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_labels(path):
    result = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        if len(values) != 5:
            raise ValueError(f"Formato YOLO inválido: {path}")
        cls, x, y, w, h = values
        if cls not in NAMES or not np.isfinite(values).all() or not all(0 <= v <= 1 for v in values[1:]) or min(w, h) <= 0:
            raise ValueError(f"Anotación inválida: {path}: {line}")
        result.append([int(cls), x-w/2, y-h/2, x+w/2, y+h/2])
    return np.asarray(result, dtype=np.float32).reshape(-1, 5)


def iou_matrix(gt, pred):
    from ultralytics.utils.metrics import box_iou
    return box_iou(torch.as_tensor(gt[:, 1:5]), torch.as_tensor(pred[:, :4]))


def standard_matches(gt, pred):
    """Exactly the installed Ultralytics default validation matcher, IoUs .50:.95."""
    from ultralytics.engine.validator import BaseValidator
    context = SimpleNamespace(iouv=IOUV)
    return BaseValidator.match_predictions(context, torch.as_tensor(pred[:, 5]),
                                          torch.as_tensor(gt[:, 0]), iou_matrix(gt, pred)).numpy()


def spatial_pairs(gt, pred, class_aware=True):
    """Greedy descending-IoU one-to-one diagnostic pairing at fixed IoU .50."""
    iou = iou_matrix(gt, pred).numpy()
    candidates = [(float(iou[g, p]), g, p) for g, p in zip(*np.where(iou >= .5))
                  if not class_aware or int(gt[g, 0]) == int(pred[p, 5])]
    used_gt, used_pred, pairs = set(), set(), []
    for overlap, g, p in sorted(candidates, key=lambda x: (-x[0], x[1], x[2])):
        if g not in used_gt and p not in used_pred:
            used_gt.add(g)
            used_pred.add(p)
            pairs.append((g, p, overlap))
    return pairs


def operating_counts(gt, pred):
    # Re-match after filtering, rather than inheriting matches of low-confidence detections.
    kept = pred[pred[:, 4] >= .25]
    correct = standard_matches(gt, kept)[:, 0]
    rows = []
    for cls in NAMES:
        tp = int(correct[kept[:, 5] == cls].sum())
        fp = int((kept[:, 5] == cls).sum()) - tp
        fn = int((gt[:, 0] == cls).sum()) - tp
        rows.append({"class_id": cls, "TP": tp, "FP": fp, "FN": fn})
    return rows


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"Precision": p, "Recall": r, "F1": 2*p*r/(p+r) if p+r else 0.0}


def calculate_metrics(ground_truth, predictions):
    from ultralytics.utils.metrics import ap_per_class
    stats, confs, classes, targets = [], [], [], []
    counts = {c: Counter(TP=0, FP=0, FN=0) for c in NAMES}
    matrix = np.zeros((3, 3), dtype=int)  # rows predicted, columns actual, background=2
    per_image = []
    for name, gt in ground_truth.items():
        pred = predictions[name]
        stats.append(standard_matches(gt, pred))
        confs.append(pred[:, 4]); classes.append(pred[:, 5]); targets.append(gt[:, 0])
        image_counts = operating_counts(gt, pred)
        for row in image_counts:
            counts[row['class_id']].update({k: row[k] for k in ('TP', 'FP', 'FN')})
        per_image.append({"image": name, **{key: sum(row[key] for row in image_counts) for key in ('TP', 'FP', 'FN')}})
        kept = pred[pred[:, 4] >= .25]
        pairs = spatial_pairs(gt, kept, class_aware=False)
        matched_g = {g for g, _, _ in pairs}; matched_p = {p for _, p, _ in pairs}
        for g, p, _ in pairs:
            matrix[int(kept[p, 5]), int(gt[g, 0])] += 1
        for g in set(range(len(gt))) - matched_g:
            matrix[2, int(gt[g, 0])] += 1
        for p in set(range(len(kept))) - matched_p:
            matrix[int(kept[p, 5]), 2] += 1
    ap_result = ap_per_class(np.concatenate(stats), np.concatenate(confs), np.concatenate(classes),
                             np.concatenate(targets), names=NAMES, plot=False)
    ap, ap_classes = ap_result[5], ap_result[6]
    by_class = []
    for cls, name in NAMES.items():
        location = np.where(ap_classes == cls)[0]
        class_ap = ap[location[0]] if len(location) else np.full(10, np.nan)
        c = counts[cls]
        by_class.append({"class_id": cls, "class_name": name, **prf(c['TP'], c['FP'], c['FN']),
                         "AP50": float(class_ap[0]), "AP50_95": float(np.mean(class_ap)), **c})
    sums = {key: sum(r[key] for r in by_class) for key in ('TP', 'FP', 'FN')}
    overall = {**prf(sums['TP'], sums['FP'], sums['FN']),
               "AP50": float(np.mean(ap[:, 0])), "AP50_95": float(np.mean(ap)), **sums}
    return overall, by_class, matrix, per_image, ap_result


def audit_dataset(pilot, train_manifest, development_manifest):
    images = sorted(p for p in (pilot / 'images').iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    train = read_csv(train_manifest)
    train_hashes = {sha256(r['source_image']) for r in train}
    development = {r['image_name']: r for r in read_csv(development_manifest)
                   if r['development_group'] == 'pilot_30_historical'}
    selection = read_csv(pilot / 'seleccion_test_piloto.csv')
    if {p.name for p in images} != set(development) or set(development) != {r['imagen'] for r in selection}:
        raise ValueError('Las imágenes no coinciden con los manifiestos históricos.')
    gt, manifest = {}, []
    for image in images:
        label = pilot / 'labels' / f'{image.stem}.txt'
        image_hash = sha256(image)
        if image_hash != development[image.name]['image_sha256'] or image_hash in train_hashes:
            raise ValueError(f'Hash distinto o solapamiento train: {image}')
        gt[image.name] = load_labels(label)
        manifest.append({'image': image.name, 'image_path': str(image.resolve()), 'image_sha256': image_hash,
                         'annotation_path': str(label.resolve()), 'annotation_sha256': sha256(label),
                         'annotation_count': len(gt[image.name]), 'stand': int((gt[image.name][:, 0] == 0).sum()),
                         'lying_down': int((gt[image.name][:, 0] == 1).sum()),
                         'video_id': development[image.name]['video_id'], 'split': 'retrospective_development',
                         'train_exact_overlap': False, 'annotation_provenance': development[image.name]['annotation_provenance']})
    if len(images) != 30 or sum(r['stand'] for r in manifest) != 462 or sum(r['lying_down'] for r in manifest) != 75:
        raise ValueError('No se reproduce el conjunto aprobado 30/537/462/75.')
    if len({r['image_sha256'] for r in manifest}) != 30:
        raise ValueError('Imágenes duplicadas en piloto.')
    return images, gt, manifest


def inspect_checkpoint(path, expected_epochs):
    # Only load trusted investigator-provided checkpoints; pickle is not safe for arbitrary downloads.
    import src.moral.trainer  # noqa: F401 -- supplies custom class on unpickling
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = checkpoint.get('ema') if checkpoint.get('ema') is not None else checkpoint.get('model')
    if model.names != NAMES or model.model[-1].nc != 2 or type(model.model[-1]).__name__ != 'Detect':
        raise ValueError(f'Clases/cabeza incompatibles: {path}')
    epoch = checkpoint.get('epoch', -1)
    if expected_epochs is not None and epoch + 1 != expected_epochs:
        raise ValueError(f'Épocas distintas a las solicitadas: {path}: {epoch+1}')
    args_path = path.parents[1] / 'args.yaml'
    args = yaml.safe_load(args_path.read_text()) if args_path.exists() else {}
    results_path = path.parents[1] / 'results.csv'
    rows = read_csv(results_path) if results_path.exists() else []
    csv_epoch = int(float(next(v for k, v in rows[-1].items() if k.strip() == 'epoch'))) if rows else None
    if expected_epochs is not None and csv_epoch != expected_epochs:
        raise ValueError(f'results.csv no confirma las épocas: {path}')
    result = {'path': str(path.resolve()), 'sha256': sha256(path), 'checkpoint_epoch_zero_based': epoch,
              'completed_epochs': expected_epochs, 'last_csv_epoch': csv_epoch,
              'architecture': 'YOLOv8s Detect', 'model_class': type(model).__module__ + '.' + type(model).__name__,
              'parameters': sum(p.numel() for p in model.parameters()), 'names': model.names,
              'checkpoint_train_args': checkpoint.get('train_args'), 'args_yaml_batch': args.get('batch'),
              'checkpoint_batch': checkpoint.get('train_args', {}).get('batch')}
    return result


def default_models(dataset_version="B0", runs_root=None):
    if dataset_version == 'B1-r2':
        runs = Path(runs_root) if runs_root else ROOT / 'results/phase8_runs'
        return [(f'{exp}-150',150,runs / yaml.safe_load((ROOT / f'configs/phase8/{exp}.yaml').read_text())['run_name'] / 'weights/last.pt')
                for exp in ('E5','E6','E7')]
    runs = ROOT / 'modelos/results/phase5_runs'
    return [('E0', None, ROOT.parent / 'AAgainPFC/runs/YOLO_Teacher_DatasetA_v2/weights/best.pt'),
            ('E1-150', 150, runs / 'E1_student_uniform/weights/last.pt'),
            ('E3-150', 150, runs / 'E3_student_confidence/weights/last.pt'),
            ('E4-95', 95, runs / 'E4_student_combined/weights/last.pt')]


def markdown_table(rows, fields):
    def value(x):
        return f'{x:.4f}' if isinstance(x, float) else str(x)
    return '\n'.join(['| ' + ' | '.join(fields) + ' |', '|' + '|'.join(['---']*len(fields)) + '|'] +
                     ['| ' + ' | '.join(value(r.get(f, '')) for f in fields) + ' |' for r in rows])


def run_evaluation(output, pilot, max_det=300, threads=4, dataset_version="B0",
                   experiment_group=None, runs_root=None, train_manifest=None):
    selected = profile(dataset_version, experiment_group)
    if dataset_version == 'B1-r2' and max_det != 300:
        raise ValueError('E5/E6/E7 mantienen max_det=300 del protocolo exploratorio.')
    if output.exists():
        raise FileExistsError(f'No se sobrescribirán resultados: {output}')
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'results/ultralytics_config'))
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'results/matplotlib_config'))
    import ultralytics
    from ultralytics import YOLO
    if ultralytics.__version__ != '8.4.163':
        raise RuntimeError('Se requiere Ultralytics 8.4.163.')
    torch.set_num_threads(threads)
    training_manifest = Path(train_manifest) if train_manifest else ROOT / selected['train']
    images, gt, manifest = audit_dataset(pilot, training_manifest, ROOT/'manifests/phase5_development.csv')
    models = default_models(dataset_version, runs_root)
    metadata = {name: inspect_checkpoint(path, epochs) for name, epochs, path in models}
    if 'E0' in metadata and metadata['E0']['sha256'] != '8b23f0f677f9eea3421e4f1c25ccf9732e49b1cf91424c1bec8cefae5efb74b2':
        raise ValueError('Teacher no aprobado.')
    output.mkdir(parents=True)
    write_csv(output/'evaluation_manifest.csv', manifest)
    limitations = list(LIMITATIONS)
    if dataset_version == 'B1-r2':
        limitations = [s for s in limitations if not s.startswith('E4-95')]
        limitations.extend(['B1-r2 enriquecido mediante selección humana informada por clase; no completamente automático.',
                            'Procedencia de imágenes sustituidas no confirmada; no asumir frames reales ni independencia por video.',
                            'B1-r1 no es reproducible como conjunto raw completo; conservar solo su registro diagnóstico.',
                            'Batch efectivo histórico B0 no confirmado: las comparaciones entre datasets no aíslan exclusivamente el efecto de los datos.'])
    config = {'dataset_version':dataset_version, 'experiment_group':selected['group'],
              'imgsz': 640, 'confidence_min_ap': .001, 'confidence_operating': .25,
              'nms_iou': .70, 'match_iou_operating': .50, 'ap_iou_thresholds': [.5+.05*i for i in range(10)],
              'max_det': max_det, 'augment': False, 'agnostic_nms': False, 'half': False, 'rect': False,
              'device': 'cpu', 'batch_inference': 1, 'torch_threads': threads,
              'morphological_postfilter': False, 'torch': torch.__version__, 'ultralytics': ultralytics.__version__,
              'models': metadata, 'limitations': limitations,
              'matching': 'Ultralytics BaseValidator.match_predictions, default greedy IoU, class-aware; operating set re-matched at conf>=.25',
              'ap': 'Ultralytics ap_per_class / compute_ap; P/R/F1 at best-F1 threshold are NOT reported',
              'overall': 'micro P/R/F1 and summed TP/FP/FN; macro AP across the two classes',
              'spatial_diagnostic': 'class-agnostic greedy IoU>=.50 one-to-one; rows predicted, columns annotated; background index 2',
              'source_hashes': {'selection_manifest': sha256(pilot/'seleccion_test_piloto.csv'),
                                'train_manifest': sha256(training_manifest)}}
    (output/'evaluation_config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False)+'\n')
    overall_rows, class_rows, pred_rows, diagnostic_rows, image_rows = [], [], [], [], []
    prediction_fields = ['model', 'image', 'prediction_index', 'class_id', 'class_name', 'confidence', 'x1', 'y1', 'x2', 'y2']
    for name, epochs, path in models:
        print(f'Evaluando {name} en CPU, {len(images)} imágenes', flush=True)
        model = YOLO(str(path), task='detect')
        predictions = {}
        for index, image in enumerate(images):
            result = model.predict(source=str(image), device='cpu', imgsz=640, conf=.001, iou=.70,
                                   max_det=max_det, augment=False, agnostic_nms=False, half=False,
                                   rect=False, batch=1, save=False, verbose=False)[0]
            boxes = result.boxes
            pred = np.column_stack([boxes.xyxyn.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()]).astype(np.float32)
            predictions[image.name] = pred
            for j, row in enumerate(pred):
                pred_rows.append(dict(zip(prediction_fields, [name, image.name, j, int(row[5]), NAMES[int(row[5])],
                                                             float(row[4]), *map(float, row[:4])])))
            if (index+1) % 5 == 0:
                print(f'  {index+1}/30', flush=True)
        # Save each model immediately, allowing analysis without repeating inference after interruption.
        write_csv(output/f'predictions_{name}.csv', [r for r in pred_rows if r['model']==name], prediction_fields)
        overall, per_class, matrix, per_image, _ = calculate_metrics(gt, predictions)
        overall_rows.append({'model': name, 'epochs': epochs if epochs is not None else 'source_teacher', **overall})
        class_rows.extend({'model': name, 'epochs': epochs if epochs is not None else 'source_teacher', **r} for r in per_class)
        image_rows.extend({'model': name, **r} for r in per_image)
        for p in range(3):
            for g in range(3):
                diagnostic_rows.append({'model': name, 'predicted': NAMES.get(p, 'background'),
                                        'annotated': NAMES.get(g, 'background'), 'count': int(matrix[p,g])})
        print(json.dumps(overall_rows[-1]), flush=True)
        if sha256(path) != metadata[name]['sha256']:
            raise ValueError('Checkpoint cambió durante evaluación.')
    write_csv(output/'predictions.csv', pred_rows, prediction_fields)
    write_csv(output/'metrics_overall.csv', overall_rows)
    write_csv(output/'metrics_per_class.csv', class_rows)
    write_csv(output/'confusion_spatial.csv', diagnostic_rows)
    write_csv(output/'metrics_per_image.csv', image_rows)
    differences = []
    pairs = [('E0','E1-150'), ('E1-150','E3-150'), ('E3-150','E4-95')] if dataset_version == 'B0' else [('E5-150','E6-150'), ('E6-150','E7-150')]
    for left, right in pairs:
        a = next(r for r in overall_rows if r['model']==left); b = next(r for r in overall_rows if r['model']==right)
        differences.append({'comparison': f'{right} minus {left}',
                            **{k: b[k]-a[k] for k in ['Precision','Recall','F1','AP50','AP50_95','TP','FP','FN']}})
    write_csv(output/'metric_differences.csv', differences)
    for row in manifest:
        if sha256(row['image_path']) != row['image_sha256'] or sha256(row['annotation_path']) != row['annotation_sha256']:
            raise ValueError('Una imagen/anotación cambió durante evaluación.')
    fields = ['model','epochs','Precision','Recall','F1','AP50','AP50_95','TP','FP','FN']
    report = '# Evaluación preliminar MORAL-YOLO\n\nDesarrollo retrospectivo, 30 imágenes y 537 anotaciones (462/75).\n\n'
    report += markdown_table(overall_rows, fields) + '\n\n## Por clase\n\n'
    report += markdown_table(class_rows, ['model','class_name','epochs',*fields[2:]])
    report += '\n\n## Diferencias (derecha menos referencia; proporciones, no porcentajes)\n\n'
    report += markdown_table(differences, ['comparison',*fields[2:]])
    report += '\n\n## Método\n\n' + config['matching'] + '. ' + config['overall'] + '.\n'
    report += 'AP calculado con confianza >=0.001, no truncado a 0.25. Punto operativo fijo: conf>=0.25, IoU>=0.50. '
    report += 'NMS IoU=0.70, imgsz=640, max_det=' + str(max_det) + ', sin aumentos ni filtro morfológico.\n'
    report += '\nLa matriz espacial es un diagnóstico separado; sus diagonales pueden diferir del matcher de métricas class-aware.\n'
    report += '\n## Limitaciones\n\n' + '\n'.join('- '+s for s in limitations) + '\n'
    report += '\nIntegridad SHA-256 de imágenes, anotaciones y checkpoints verificada antes/después de inferencia.\n'
    (output/'evaluation_report.md').write_text(report, encoding='utf-8')
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--pilot-root', type=Path, default=ROOT.parent/'AAgainPFC/DatasetB_Test_Piloto')
    parser.add_argument('--max-det', type=int, default=300)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--dataset-version', choices=('B0','B1-r2'), default='B0')
    parser.add_argument('--experiment-group', choices=('E1-E3-E4','E5-E6-E7'))
    parser.add_argument('--runs-root', type=Path)
    parser.add_argument('--train-manifest', type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / ('results/phase8_preliminary_b1_r2' if args.dataset_version == 'B1-r2' else 'results/phase6_preliminary')
    run_evaluation(args.output.resolve(), args.pilot_root.resolve(), args.max_det, args.threads,
                   args.dataset_version, args.experiment_group, args.runs_root, args.train_manifest)


if __name__ == '__main__':
    main()
