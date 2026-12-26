import { predictProbability } from '../engine/math';
import type { ModelParams, SingleParams, TrainingSnapshot } from '../engine/types';
import { fmt } from './format';

const SVG_H = 240;
const PAD_L = 40;
const PAD_T = 14;
const PLOT_W = 225;
const PLOT_H = 184;

// Padding domain slightly for XOR so corner samples at 0 and 1 sit comfortably inside the axes.
function domainForMode(mode: 'single' | 'mlp'): { min: number; max: number } {
  return mode === 'mlp' ? { min: -0.2, max: 1.2 } : { min: 0, max: 1 };
}

function toScreenX(v: number, dom: { min: number; max: number }): number {
  return PAD_L + ((v - dom.min) / (dom.max - dom.min)) * PLOT_W;
}

function toScreenY(v: number, dom: { min: number; max: number }): number {
  return PAD_T + (1 - (v - dom.min) / (dom.max - dom.min)) * PLOT_H;
}

function computeSingleLine(params: SingleParams, dom: { min: number; max: number }): string | null {
  const { w1, w2, b } = params;
  const pts: [number, number][] = [];
  if (Math.abs(w2) > 1e-6) {
    for (const x1 of [dom.min, dom.max]) {
      const x2 = -(w1 * x1 + b) / w2;
      if (x2 >= dom.min - 0.5 && x2 <= dom.max + 0.5) pts.push([x1, x2]);
    }
  }
  if (Math.abs(w1) > 1e-6) {
    for (const x2 of [dom.min, dom.max]) {
      const x1 = -(w2 * x2 + b) / w1;
      if (x1 >= dom.min - 0.5 && x1 <= dom.max + 0.5) pts.push([x1, x2]);
    }
  }
  if (pts.length < 2) return null;
  const clipped = pts.filter(
    ([x, y]) => x >= dom.min - 1e-4 && x <= dom.max + 1e-4 && y >= dom.min - 1e-4 && y <= dom.max + 1e-4,
  );
  if (clipped.length < 2) return null;
  const p1 = clipped[0]!;
  const p2 = clipped[clipped.length - 1]!;
  return `M ${toScreenX(p1[0], dom).toFixed(1)} ${toScreenY(p1[1], dom).toFixed(1)} L ${toScreenX(p2[0], dom).toFixed(1)} ${toScreenY(p2[1], dom).toFixed(1)}`;
}

function renderContourPath(params: ModelParams, dom: { min: number; max: number }, res = 22): string {
  if (params.mode === 'single') {
    return computeSingleLine(params, dom) ?? '';
  }
  // Simple marching-segments contour extraction for p = 0.5 isoline on XOR MLP
  const d: string[] = [];
  const step = (dom.max - dom.min) / res;
  const grid: number[][] = [];
  for (let iy = 0; iy <= res; iy += 1) {
    const row: number[] = [];
    const y = dom.min + iy * step;
    for (let ix = 0; ix <= res; ix += 1) {
      const x = dom.min + ix * step;
      row.push(predictProbability(params, x, y) - 0.5);
    }
    grid.push(row);
  }

  const interp = (a: number, b: number, va: number, vb: number): number => {
    const denom = va - vb;
    if (Math.abs(denom) < 1e-9) return (a + b) / 2;
    return a + (b - a) * (va / denom);
  };

  for (let iy = 0; iy < res; iy += 1) {
    const y0 = dom.min + iy * step;
    const y1 = y0 + step;
    for (let ix = 0; ix < res; ix += 1) {
      const x0 = dom.min + ix * step;
      const x1 = x0 + step;
      const v00 = grid[iy]![ix]!;
      const v10 = grid[iy]![ix + 1]!;
      const v11 = grid[iy + 1]![ix + 1]!;
      const v01 = grid[iy + 1]![ix]!;
      const cross: [number, number][] = [];
      if ((v00 >= 0) !== (v10 >= 0)) cross.push([interp(x0, x1, v00, v10), y0]);
      if ((v10 >= 0) !== (v11 >= 0)) cross.push([x1, interp(y0, y1, v10, v11)]);
      if ((v11 >= 0) !== (v01 >= 0)) cross.push([interp(x1, x0, v11, v01), y1]);
      if ((v01 >= 0) !== (v00 >= 0)) cross.push([x0, interp(y1, y0, v01, v00)]);
      if (cross.length >= 2) {
        d.push(
          `M ${toScreenX(cross[0]![0], dom).toFixed(1)} ${toScreenY(cross[0]![1], dom).toFixed(1)} L ${toScreenX(cross[1]![0], dom).toFixed(1)} ${toScreenY(cross[1]![1], dom).toFixed(1)}`,
        );
      }
      if (cross.length === 4) {
        d.push(
          `M ${toScreenX(cross[2]![0], dom).toFixed(1)} ${toScreenY(cross[2]![1], dom).toFixed(1)} L ${toScreenX(cross[3]![0], dom).toFixed(1)} ${toScreenY(cross[3]![1], dom).toFixed(1)}`,
        );
      }
    }
  }
  return d.join(' ');
}

function paintProbabilityField(
  canvas: HTMLCanvasElement,
  params: ModelParams,
  dom: { min: number; max: number },
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const w = 64;
  const h = 64;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const img = ctx.createImageData(w, h);
  const dark =
    document.querySelector('meta[name="color-scheme"]')?.getAttribute('content') === 'dark' ||
    (document.querySelector('meta[name="color-scheme"]')?.getAttribute('content') !== 'light' &&
      window.matchMedia('(prefers-color-scheme: dark)').matches);

  // RGB endpoints for coral (y=0) -> neutral -> teal (y=1)
  const negRgb = dark ? [190, 72, 62] : [206, 86, 75];
  const posRgb = dark ? [40, 158, 155] : [18, 128, 134];

  for (let py = 0; py < h; py += 1) {
    const x2 = dom.max - ((py + 0.5) / h) * (dom.max - dom.min);
    for (let px = 0; px < w; px += 1) {
      const x1 = dom.min + ((px + 0.5) / w) * (dom.max - dom.min);
      const prob = predictProbability(params, x1, x2);
      const dist = (prob - 0.5) * 2; // [-1, 1]
      const rgb = dist >= 0 ? posRgb : negRgb;
      const alpha = Math.min(dark ? 110 : 78, Math.round(Math.abs(dist) * (dark ? 120 : 88)));
      const idx = (py * w + px) * 4;
      img.data[idx] = rgb[0]!;
      img.data[idx + 1] = rgb[1]!;
      img.data[idx + 2] = rgb[2]!;
      img.data[idx + 3] = alpha;
    }
  }
  ctx.putImageData(img, 0, 0);
}

export function renderDecisionPlot(
  canvas: HTMLCanvasElement,
  svg: SVGSVGElement,
  readoutEl: HTMLElement,
  snap: TrainingSnapshot,
): void {
  const dom = domainForMode(snap.config.mode);
  paintProbabilityField(canvas, snap.params, dom);

  // Show up to 4 faint historical ghost boundaries across completed epochs
  const ghostIndices: number[] = [];
  const totalEp = snap.epochHistory.length;
  if (totalEp > 0) {
    const step = Math.max(1, Math.floor(totalEp / 4));
    for (let i = 0; i < totalEp; i += step) {
      if (i < totalEp - 1) ghostIndices.push(i);
    }
  }

  const ghostSvg = ghostIndices
    .map((idx) => {
      const rec = snap.epochHistory[idx]!;
      const path = renderContourPath(rec.paramsSnapshot, dom, 18);
      return path
        ? `<path d="${path}" fill="none" stroke="var(--plot-ghost)" stroke-width="1.3" stroke-dasharray="3 4"/>`
        : '';
    })
    .join('');

  const livePath = renderContourPath(snap.params, dom, 24);
  const activeId =
    snap.phase !== 'idle' && snap.phase !== 'epoch_end' && snap.phase !== 'complete'
      ? snap.activeTrace?.sample.id ?? -1
      : -1;

  const pointsSvg = snap.dataset.samples
    .map((sample) => {
      const cx = toScreenX(sample.x[0], dom);
      const cy = toScreenY(sample.x[1], dom);
      const isCurrent = sample.id === activeId;
      const ring = isCurrent
        ? `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="12" fill="none" stroke="var(--accent)" stroke-width="2.2" opacity="0.9"/>`
        : '';
      const marker =
        sample.y === 1
          ? `<rect x="${(cx - 5.5).toFixed(1)}" y="${(cy - 5.5).toFixed(1)}" width="11" height="11" rx="1.5" transform="rotate(45 ${cx.toFixed(1)} ${cy.toFixed(1)})" fill="var(--plot-pos)" stroke="var(--bg-surface)" stroke-width="1.8"/>`
          : `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6" fill="var(--bg-surface)" stroke="var(--plot-neg)" stroke-width="2.5"/>`;
      return `${ring}${marker}<text x="${cx.toFixed(1)}" y="${(cy - 10).toFixed(1)}" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" font-weight="700" fill="var(--text-primary)">${sample.label}</text>`;
    })
    .join('');

  const xLabel = snap.dataset.xLabels[0];
  const yLabel = snap.dataset.xLabels[1];

  svg.innerHTML = `
    <title>2D decision boundary for ${snap.dataset.name}</title>
    <desc>Shaded probability field with ${snap.dataset.samples.length} training samples. Accuracy is ${Math.round(snap.currentAccuracy * 100)}%.</desc>
    <defs>
      <clipPath id="boundary-clip">
        <rect x="${PAD_L}" y="${PAD_T}" width="${PLOT_W}" height="${PLOT_H}"/>
      </clipPath>
    </defs>
    <!-- Grid ticks -->
    <g stroke="var(--plot-grid)" stroke-width="1">
      <line x1="${PAD_L}" y1="${PAD_T}" x2="${PAD_L}" y2="${PAD_T + PLOT_H}"/>
      <line x1="${PAD_L}" y1="${PAD_T + PLOT_H}" x2="${PAD_L + PLOT_W}" y2="${PAD_T + PLOT_H}"/>
    </g>
    <g clip-path="url(#boundary-clip)">
      ${ghostSvg}
      ${livePath ? `<path d="${livePath}" fill="none" stroke="var(--plot-line)" stroke-width="2.4" stroke-linecap="round"/>` : ''}
    </g>
    <rect x="${PAD_L}" y="${PAD_T}" width="${PLOT_W}" height="${PLOT_H}" fill="none" stroke="var(--border-control)" stroke-width="1"/>
    ${pointsSvg}
    <!-- Axis labels -->
    <text x="${PAD_L + PLOT_W / 2}" y="${SVG_H - 10}" text-anchor="middle" font-size="11" font-weight="600" fill="var(--text-secondary)">${xLabel}</text>
    <text x="13" y="${PAD_T + PLOT_H / 2}" text-anchor="middle" font-size="11" font-weight="600" fill="var(--text-secondary)" transform="rotate(-90 13 ${PAD_T + PLOT_H / 2})">${yLabel}</text>
    <text x="${PAD_L}" y="${PAD_T + PLOT_H + 14}" font-family="var(--font-mono)" font-size="9.5" fill="var(--text-muted)">${snap.dataset.xAxisRanges[0][0]}</text>
    <text x="${PAD_L + PLOT_W}" y="${PAD_T + PLOT_H + 14}" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="var(--text-muted)">${snap.dataset.xAxisRanges[0][1]}</text>
    <text x="${PAD_L - 6}" y="${PAD_T + PLOT_H}" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="var(--text-muted)">${snap.dataset.xAxisRanges[1][0]}</text>
    <text x="${PAD_L - 6}" y="${PAD_T + 8}" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="var(--text-muted)">${snap.dataset.xAxisRanges[1][1]}</text>
  `;

  if (
    snap.activeTrace &&
    snap.phase !== 'idle' &&
    snap.phase !== 'epoch_end' &&
    snap.phase !== 'complete'
  ) {
    const s = snap.activeTrace.sample;
    readoutEl.textContent = `Active ${s.label}: (${s.display[0]}, ${s.display[1]}) → target y=${s.y}, predicted ŷ=${fmt(snap.activeTrace.forward.yHat, 3)}.`;
  } else if (snap.epochHistory.length > 0) {
    readoutEl.textContent = `Solid line: current boundary (p = 0.5). Dashed ghosts: ${ghostIndices.length} earlier epoch snapshots.`;
  } else {
    readoutEl.textContent =
      snap.config.mode === 'single'
        ? 'Watch the solid line rotate across epochs to separate Fail (○) from Pass (◆).'
        : 'A curved boundary emerges as hidden neurons h₁ and h₂ adapt across epochs.';
  }
}
