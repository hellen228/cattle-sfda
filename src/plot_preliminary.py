"""Plots and descriptive error analysis from saved evaluation predictions (no inference)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.evaluate_preliminary import (ROOT, NAMES, read_csv, write_csv, load_labels,
                                      calculate_metrics, markdown_table)


def generate(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    figures = output / 'figures'
    if figures.exists():
        raise FileExistsError(f'No se sobrescriben gráficos: {figures}')
    figures.mkdir()
    config = json.loads((output/'evaluation_config.json').read_text())
    overall = read_csv(output/'metrics_overall.csv')
    per_class = read_csv(output/'metrics_per_class.csv')
    manifest = read_csv(output/'evaluation_manifest.csv')
    raw_predictions = read_csv(output/'predictions.csv')
    gt = {r['image']: load_labels(r['annotation_path']) for r in manifest}
    names = [r['model'] for r in overall]
    predictions = {name: {r['image']: [] for r in manifest} for name in names}
    for row in raw_predictions:
        predictions[row['model']][row['image']].append(
            [*[float(row[k]) for k in ('x1','y1','x2','y2','confidence')], int(row['class_id'])])
    for model in names:
        predictions[model] = {name: np.asarray(rows, dtype=np.float32).reshape(-1,6)
                              for name, rows in predictions[model].items()}

    def bars(rows, metrics, title, filename):
        fig, ax = plt.subplots(figsize=(10,5))
        x = np.arange(len(rows)); width = .8/len(metrics)
        for j, metric in enumerate(metrics):
            values = [float(row[metric]) for row in rows]
            ax.bar(x-.4+width/2+j*width, values, width, label=metric)
        ax.set_xticks(x, [r['model'] for r in rows]); ax.set_ylim(0,1)
        ax.set_title(title+' — desarrollo retrospectivo'); ax.legend()
        ax.set_ylabel('Proporción'); fig.tight_layout(); fig.savefig(figures/filename, dpi=160); plt.close(fig)

    bars(overall, ['AP50','AP50_95'], 'AP global (media entre clases)', 'ap_overall.png')
    bars(overall, ['Precision','Recall','F1'], 'Punto operativo conf=.25 / IoU=.50 (micro)', 'prf_overall.png')
    for cls in NAMES.values():
        rows = [r for r in per_class if r['class_name']==cls]
        bars(rows, ['AP50','AP50_95'], cls, f'ap_{cls}.png')
        bars(rows, ['Precision','Recall','F1'], cls, f'prf_{cls}.png')

    fig, axes = plt.subplots(1,2,figsize=(12,5))
    matrices, error_rows, image_rows = {}, [], []
    for model in names:
        _, _, matrix, per_image, ap = calculate_metrics(gt, predictions[model])
        matrices[model] = matrix
        image_rows.extend({'model': model, **r} for r in per_image)
        for cls in NAMES:
            location = np.where(ap[6]==cls)[0]
            if len(location):
                axes[cls].plot(ap[10], ap[11][location[0]], label=model)
        for cls, clsname in NAMES.items():
            r = next(r for r in per_class if r['model']==model and int(r['class_id'])==cls)
            error_rows.append({'model': model, 'class_name': clsname, 'FP_class_aware': r['FP'],
                               'FN_class_aware': r['FN'],
                               'spatial_wrong_class_outgoing': int(matrix[1-cls,cls]),
                               'spatial_background_FN': int(matrix[2,cls]),
                               'spatial_background_FP': int(matrix[cls,2])})
    for cls,ax in enumerate(axes):
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Recall',ylabel='Precision',title=f'{NAMES[cls]} PR @ IoU=.50')
        ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(figures/'precision_recall.png',dpi=160); plt.close(fig)
    vmax = max(m.max() for m in matrices.values())
    fig, axes = plt.subplots(1,4,figsize=(19,5))
    for ax,model in zip(axes,names):
        im = ax.imshow(matrices[model], vmin=0, vmax=vmax, cmap='Blues')
        for p in range(3):
            for g in range(3):
                ax.text(g,p,str(matrices[model][p,g]),ha='center',va='center',color='black')
        ax.set_xticks(range(3), ['stand','lying_down','fondo'],rotation=40)
        ax.set_yticks(range(3), ['stand','lying_down','fondo'])
        ax.set(xlabel='Anotado',ylabel='Predicho',title=model)
    fig.suptitle('Diagnóstico espacial sin condición de clase; IoU=.50, conf=.25 (escala común)')
    fig.colorbar(im,ax=list(axes),shrink=.6); fig.savefig(figures/'confusion_spatial.png',dpi=160,bbox_inches='tight'); plt.close(fig)
    write_csv(output/'error_analysis.csv',error_rows)

    # Deterministic balanced selection: rank E4-vs-E3 difference in FP+FN.
    by_image = {model: {r['image']: r for r in image_rows if r['model']==model} for model in names}
    ranked = []
    for row in manifest:
        name = row['image']
        a,b = by_image['E3-150'][name],by_image['E4-95'][name]
        delta = b['FP']+b['FN']-a['FP']-a['FN']
        ranked.append({'image':name, 'E3_errors':a['FP']+a['FN'], 'E4_errors':b['FP']+b['FN'],
                       'delta_errors_E4_minus_E3':delta})
    favorable = sorted([r for r in ranked if r['delta_errors_E4_minus_E3']<0],
                       key=lambda r:(r['delta_errors_E4_minus_E3'],r['image']))[:2]
    unfavorable = sorted([r for r in ranked if r['delta_errors_E4_minus_E3']>0],
                         key=lambda r:(-r['delta_errors_E4_minus_E3'],r['image']))[:2]
    selected = [dict(r,selection='favorable_E4') for r in favorable] + [dict(r,selection='unfavorable_E4') for r in unfavorable]
    if not favorable or not unfavorable:
        ties = sorted([r for r in ranked if r['delta_errors_E4_minus_E3']==0],key=lambda r:r['image'])[:2]
        selected.extend(dict(r,selection='tie_no_claim_of_improvement') for r in ties)
    write_csv(output/'visual_example_selection.csv',selected,
              ['image','E3_errors','E4_errors','delta_errors_E4_minus_E3','selection'])
    for choice in selected:
        row = next(r for r in manifest if r['image']==choice['image']); image = Image.open(row['image_path']).convert('RGB')
        width,height = image.size
        fig,axes = plt.subplots(1,5,figsize=(25,5))
        for ax in axes:
            ax.imshow(image); ax.axis('off')
        axes[0].set_title('Referencia histórica')
        for obj in gt[row['image']]:
            cls,x1,y1,x2,y2 = obj
            axes[0].add_patch(Rectangle((x1*width,y1*height),(x2-x1)*width,(y2-y1)*height,
                                       fill=False,edgecolor='lime' if cls==0 else 'cyan',linewidth=1))
        for ax,model in zip(axes[1:],names):
            ax.set_title(model+' conf≥.25')
            for obj in predictions[model][row['image']]:
                x1,y1,x2,y2,conf,cls = obj
                if conf < .25:
                    continue
                color = 'lime' if cls==0 else 'cyan'
                ax.add_patch(Rectangle((x1*width,y1*height),(x2-x1)*width,(y2-y1)*height,
                                       fill=False,edgecolor=color,linewidth=1))
                ax.text(x1*width,y1*height,f'{int(cls)} {conf:.2f}',fontsize=5,color=color,backgroundcolor='black')
        fig.suptitle(f"{choice['image']} — {choice['selection']}; cambio FP+FN E4−E3={choice['delta_errors_E4_minus_E3']} (presupuestos distintos)")
        fig.tight_layout(); fig.savefig(figures/f"example_{Path(row['image']).stem}.png",dpi=160); plt.close(fig)
    notes = '\n\n## Diagnóstico de errores\n\n'+markdown_table(error_rows,list(error_rows[0]))
    notes += '\n\nLas confusiones de clase son coincidencias espaciales ignorando clase; no se suman a FP/FN del evaluador como errores adicionales.\n'
    notes += 'Ejemplos seleccionados automáticamente por extremos positivos y negativos del cambio en FP+FN entre E4 y E3; sin causalidad por presupuestos diferentes.\n'
    notes += f"Casos favorables encontrados: {len(favorable)} seleccionados; desfavorables: {len(unfavorable)} seleccionados.\n"
    with (output/'evaluation_report.md').open('a',encoding='utf-8') as f:
        f.write(notes)
    print('Gráficos creados desde predicciones guardadas:',figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/phase6_preliminary')
    args = parser.parse_args()
    generate(args.output)


if __name__=='__main__':
    main()
