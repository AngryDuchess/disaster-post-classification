"""Paper figures, generated only from saved result files (PDF for LaTeX, PNG for preview).

Figure quality_cost: test macro-F1 against same-machine latency, (a) GPU batch 1, (b) CPU one thread.
Figure class_recall: per-class test recall for TF-IDF, the reference encoder and QLoRA.
Sources: results/test_analysis/test_comparison_official.json, results/test/*_test.predictions.jsonl,
results/cost_benchmark/inference_cost_gpu_dev.json, inference_cost_cpu_dev.json.
Palette: first three slots of the dataviz reference palette (validated all-pairs, light mode);
identity is also carried by marker shape and direct labels.
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import LABELS, ROOT, read_jsonl

OUT = ROOT / 'paper/figures'
TEST = json.loads((ROOT / 'results/test_analysis/test_comparison_official.json').read_text())
GPU = json.loads((ROOT / 'results/cost_benchmark/inference_cost_gpu_dev.json').read_text())['models']
CPU = json.loads((ROOT / 'results/cost_benchmark/inference_cost_cpu_dev.json').read_text())['models']
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 7.5, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})

ENCODERS = {'bert_tiny': 'BERT-tiny', 'bert_mini': 'BERT-mini', 'electra_small_disc': 'ELECTRA-s (disc.)',
            'electra_small_gen': 'ELECTRA-s (gen.)', 'albert_base': 'ALBERT-base',
            'xtremedistil_l6_h256': 'XtremeDistil-l6-h256', 'xtremedistil_l6_h384': 'XtremeDistil-l6-h384 (ref.)',
            'a2_tiny': 'CT-mini tiny', 'a2_small': 'CT-mini small', 'a2_medium': 'CT-mini medium'}
LLMS = {'llm_lora_r32': ('llm_lora_bf16_merged', 'LoRA (merged)'), 'llm_qlora_r32': ('llm_qlora_nf4', 'QLoRA'),
        'llm_zeroshot_bf16': ('llm_zeroshot_bf16', 'Zero-shot')}
YLIM = (0.70, 0.775)


def q(key):
    m = TEST['models'][key]
    return m['macro_f1_mean'], (m['macro_f1_sd'] or 0.0)


def style(ax):
    ax.grid(True, which='major', color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def point(ax, x, key, color, marker, label=None, dx=1.08, dy=0.0, ha='left'):
    y, sd = q(key)
    if sd:
        ax.errorbar(x, y, yerr=sd, color=color, linewidth=0.8, capsize=0, zorder=2)
    ax.scatter([x], [y], s=26, color=color, marker=marker, edgecolors='white', linewidths=0.8, zorder=3)
    if label:
        ax.annotate(label, (x, y), xytext=(x * dx, y + dy), color=INK, fontsize=6.5, va='center', ha=ha)


REF = 'xtremedistil_l6_h384'


def label(ax, x, y, text, dx=1.15, dy=0.0, ha='left'):
    ax.annotate(text, (x, y), xytext=(x * dx, y + dy), fontsize=6.5, color=INK, va='center', ha=ha)


def encoders(ax, xs):
    """All compact encoders as plain points; the reference encoder as a larger diamond.
    Only a few points are named; the rest are in the cost table."""
    for key in ENCODERS:
        y, _ = q(key)
        ref = key == REF
        ax.scatter([xs[key]], [y], s=34 if ref else 22, marker='D' if ref else 'o', color=BLUE,
                   edgecolors=INK if ref else 'white', linewidths=0.7, zorder=4 if ref else 3)


def fig_quality_cost():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True, gridspec_kw={'wspace': 0.06})
    # (a) GPU, one tweet.
    gx = {k: GPU[k]['gpu_batch1']['single_post_p50_ms_median_of_rounds'] for k in ENCODERS}
    encoders(a, gx)
    label(a, gx[REF], q(REF)[0], 'Reference encoder', dx=3.2, dy=-0.0040)
    a.annotate('', xy=(gx[REF] * 1.08, q(REF)[0] - 0.0004), xytext=(gx[REF] * 3.1, q(REF)[0] - 0.0036),
               arrowprops={'arrowstyle': '-', 'color': MUTED, 'lw': 0.5})
    label(a, gx['bert_tiny'], q('bert_tiny')[0], 'BERT-tiny')
    a.text(2.2, 0.7650, 'Compact encoders\n(2–9 ms)', fontsize=6.5, color=INK, ha='left', va='bottom')
    for key, (cost, name) in LLMS.items():
        x = GPU[cost]['gpu_batch1']['single_post_p50_ms_median_of_rounds']
        y, _ = q(key)
        if y < YLIM[0]:  # zero-shot: off-scale, drawn at the floor with an arrow and its value
            a.annotate('', xy=(x, YLIM[0] + 0.0005), xytext=(x, YLIM[0] + 0.0060),
                       arrowprops={'arrowstyle': '-|>', 'color': ORANGE, 'lw': 0.9})
            label(a, x, YLIM[0] + 0.0035, f'8B zero-shot: {y:.3f}\n(below the axis)', dx=1.2)
            continue
        a.scatter([x], [y], s=30, marker='^', color=ORANGE, edgecolors='white', linewidths=0.7, zorder=3)
        if 'qlora' in key:
            label(a, x, y, '8B QLoRA', dx=1.0, dy=0.0040, ha='center')
        else:
            label(a, x, y, '8B LoRA\n(merged)', dx=1.0, dy=-0.0055, ha='center')
    a.set_xscale('log')
    a.set_xlim(1.2, 6000)
    a.set_ylim(*YLIM)
    a.set_xlabel('GPU latency, one tweet (ms, log scale)')
    a.set_ylabel('Test macro-F1')
    a.set_title('(a) GPU', fontsize=7.5, loc='left', color=INK)  # hardware is named in Sect. 3.3 and Table 3
    # (b) CPU, one thread, one tweet: encoders and TF-IDF (8B model not run on CPU).
    cx = {k: CPU[k]['cpu_batch1']['single_post_p50_ms_median_of_rounds'] for k in ENCODERS}
    encoders(b, cx)
    label(b, cx[REF], q(REF)[0], 'Reference encoder', dx=1.0, dy=-0.0075, ha='center')
    b.annotate('', xy=(cx[REF], q(REF)[0] - 0.0007), xytext=(cx[REF], q(REF)[0] - 0.0062),
               arrowprops={'arrowstyle': '-', 'color': MUTED, 'lw': 0.5})
    label(b, cx['bert_tiny'], q('bert_tiny')[0], 'BERT-tiny')
    label(b, cx['albert_base'], q('albert_base')[0], 'ALBERT-base', dx=1.0, dy=-0.0045, ha='center')
    t = CPU['tfidf_logreg']['cpu_batch1']['single_post_p50_ms_median_of_rounds']
    b.scatter([t], [q('tfidf_logreg')[0]], s=24, marker='s', color=AQUA, edgecolors='white', linewidths=0.7, zorder=3)
    label(b, t, q('tfidf_logreg')[0], 'TF-IDF + LR')
    for key in ('llm_lora_r32', 'llm_qlora_r32'):
        b.axhline(q(key)[0], color=ORANGE, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
    b.text(0.17, 0.7652, '8B LoRA / QLoRA quality (not run on CPU)', fontsize=6.5, color=INK, va='bottom')
    b.set_xscale('log')
    b.set_xlim(0.15, 150)
    b.set_xlabel('CPU latency, one tweet, one thread (ms, log scale)')
    b.set_title('(b) CPU, one thread', fontsize=7.5, loc='left', color=INK)
    for ax in (a, b):
        style(ax)
    handles = [plt.Line2D([], [], marker='o', color=BLUE, linestyle='', markersize=5, label='Compact encoder'),
               plt.Line2D([], [], marker='D', color=BLUE, markeredgecolor=INK, linestyle='', markersize=5,
                          label='Reference encoder (XtremeDistil-l6-h384)'),
               plt.Line2D([], [], marker='^', color=ORANGE, linestyle='', markersize=5, label='Llama-3.1-8B'),
               plt.Line2D([], [], marker='s', color=AQUA, linestyle='', markersize=5, label='TF-IDF')]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(top=0.84, bottom=0.15, left=0.08, right=0.99)
    save(fig, 'quality_cost')


def recall_by_run(run):
    rows = read_jsonl(ROOT / 'results/test' / f'{run}_test.predictions.jsonl')
    gold = np.array([r['gold'] for r in rows])
    pred = np.array([r['prediction'] for r in rows])
    return {l: float((pred[gold == l] == l).mean()) for l in LABELS}, {l: int((gold == l).sum()) for l in LABELS}


def fig_class_recall():
    series = [('tfidf_logreg', 'TF-IDF + LR', AQUA, 's'),
              ('xtremedistil_l6_h384', 'XtremeDistil-l6-h384 (ref., 3 seeds)', BLUE, 'o'),
              ('llm_qlora_r32', 'Llama-3.1-8B QLoRA (2 seeds)', ORANGE, '^')]
    data, support = {}, None
    for key, *_ in series:
        recs = []
        for run in TEST['models'][key]['runs']:
            r, support = recall_by_run(run)
            recs.append(r)
        data[key] = {l: (np.mean([r[l] for r in recs]), min(r[l] for r in recs), max(r[l] for r in recs)) for l in LABELS}
    order = sorted(LABELS, key=lambda l: support[l])
    pretty = {'rescue_volunteering_or_donation_effort': 'Rescue/volunteer/donation',
              'other_relevant_information': 'Other relevant info.', 'sympathy_and_support': 'Sympathy & support',
              'infrastructure_and_utility_damage': 'Infrastructure damage', 'injured_or_dead_people': 'Injured/dead',
              'not_humanitarian': 'Not humanitarian', 'caution_and_advice': 'Caution & advice',
              'displaced_people_and_evacuations': 'Displaced/evacuations',
              'requests_or_urgent_needs': 'Urgent requests', 'missing_or_found_people': 'Missing/found people'}
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    offsets = {'tfidf_logreg': -0.22, 'xtremedistil_l6_h384': 0.0, 'llm_qlora_r32': 0.22}
    for key, name, color, marker in series:
        ys = np.arange(len(order)) + offsets[key]
        mean = [data[key][l][0] for l in order]
        lo = [data[key][l][0] - data[key][l][1] for l in order]
        hi = [data[key][l][2] - data[key][l][0] for l in order]
        ax.errorbar(mean, ys, xerr=[lo, hi], fmt='none', ecolor=color, elinewidth=0.8, zorder=2)
        ax.scatter(mean, ys, s=20, color=color, marker=marker, edgecolors='white', linewidths=0.7, zorder=3, label=name)
    labels = [f'{pretty[l]} ({support[l]:,})' for l in order]
    ax.set_yticks(range(len(order)), labels)
    for tick, l in zip(ax.get_yticklabels(), order):
        if l in ('requests_or_urgent_needs', 'missing_or_found_people'):
            tick.set_fontweight('bold')
    ax.set_xlim(0.35, 1.0)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel('Test recall (bar: range over seeds)')
    style(ax)
    ax.grid(False, axis='y')
    ax.legend(loc='upper left', bbox_to_anchor=(-0.55, -0.15), ncol=1, frameon=False, fontsize=6.5)
    fig.subplots_adjust(left=0.40, right=0.97, top=0.98, bottom=0.29)
    save(fig, 'class_recall')
    return {k: {l: data[k][l][0] for l in LABELS} for k in data}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(OUT / f'{name}.png', dpi=220, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def main():
    fig_quality_cost()
    recalls = fig_class_recall()
    (OUT / 'class_recall_values.json').write_text(json.dumps(recalls, indent=1))
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == '__main__':
    main()
