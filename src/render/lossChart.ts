import type { TrainingSnapshot } from '../engine/types';
import { fmt } from './format';

const W = 280;
const H = 210;
const PAD_L = 44;
const PAD_R = 14;
const PAD_T = 16;
const PAD_B = 34;
const PW = W - PAD_L - PAD_R;
const PH = H - PAD_T - PAD_B;

export function renderLossChart(
  svg: SVGSVGElement,
  readoutEl: HTMLElement,
  snap: TrainingSnapshot,
): void {
  const maxEpoch = Math.max(snap.totalEpochs, snap.epoch, 1);
  let maxLoss = Math.max(snap.initialLoss * 1.15, 0.35);
  for (const b of snap.batchHistory) {
    if (b.loss > maxLoss) maxLoss = b.loss * 1.1;
  }
  for (const e of snap.epochHistory) {
    if (e.loss > maxLoss) maxLoss = e.loss * 1.1;
  }
  maxLoss = Math.min(1.0, Math.ceil(maxLoss * 10) / 10);

  const sx = (epochFloat: number): number => PAD_L + (epochFloat / maxEpoch) * PW;
  const sy = (loss: number): number => PAD_T + (1 - Math.min(maxLoss, Math.max(0, loss)) / maxLoss) * PH;

  // Grid lines
  const gridTicks = [0, maxLoss * 0.5, maxLoss];
  const gridSvg = gridTicks
    .map((val) => {
      const y = sy(val).toFixed(1);
      return `
        <line x1="${PAD_L}" y1="${y}" x2="${PAD_L + PW}" y2="${y}" stroke="var(--plot-grid)" stroke-width="1"/>
        <text x="${PAD_L - 6}" y="${(Number(y) + 3.5).toFixed(1)}" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="var(--text-muted)">${fmt(val, 2)}</text>`;
    })
    .join('');

  // Subtle batch dots (positioned fractionally between epoch e-1 and e)
  const dotR = snap.batchHistory.length > 100 ? '1.8' : '2.3';
  const dotOpacity = snap.batchHistory.length > 100 ? '0.45' : '0.68';
  const batchDotsSvg = snap.batchHistory
    .slice(-600)
    .map((rec) => {
      const frac = (rec.batchIndex + 0.5) / snap.iterationsPerEpoch;
      const xPos = sx(Math.max(0, rec.epoch - 1) + frac);
      const yPos = sy(rec.loss);
      return `<circle cx="${xPos.toFixed(1)}" cy="${yPos.toFixed(1)}" r="${dotR}" fill="var(--phase-backward)" opacity="${dotOpacity}"/>`;
    })
    .join('');

  // Epoch polyline including E0 baseline
  const epochPts: [number, number][] = [[0, snap.initialLoss]];
  for (const rec of snap.epochHistory) {
    epochPts.push([rec.epoch, rec.loss]);
  }
  const polyD = epochPts
    .map(([ep, l], idx) => `${idx === 0 ? 'M' : 'L'} ${sx(ep).toFixed(1)} ${sy(l).toFixed(1)}`)
    .join(' ');

  const epochMarkers =
    epochPts.length <= 30
      ? epochPts
          .map(
            ([ep, l]) =>
              `<circle cx="${sx(ep).toFixed(1)}" cy="${sy(l).toFixed(1)}" r="${ep === snap.epochHistory.length ? 4 : 2.5}" fill="var(--accent)" stroke="var(--bg-surface)" stroke-width="1.2"/>`,
          )
          .join('')
      : `<circle cx="${sx(epochPts[epochPts.length - 1]![0]).toFixed(1)}" cy="${sy(epochPts[epochPts.length - 1]![1]).toFixed(1)}" r="4" fill="var(--accent)" stroke="var(--bg-surface)" stroke-width="1.2"/>`;

  svg.innerHTML = `
    <title>MSE loss curve across epochs</title>
    <desc>Starts at Epoch 0 MSE ${fmt(snap.initialLoss, 4)}. Current MSE is ${fmt(snap.currentDatasetLoss, 4)} across ${snap.epochHistory.length} completed epochs.</desc>
    ${gridSvg}
    <line x1="${PAD_L}" y1="${PAD_T}" x2="${PAD_L}" y2="${PAD_T + PH}" stroke="var(--border-control)" stroke-width="1"/>
    <line x1="${PAD_L}" y1="${PAD_T + PH}" x2="${PAD_L + PW}" y2="${PAD_T + PH}" stroke="var(--border-control)" stroke-width="1"/>
    ${batchDotsSvg}
    <path d="${polyD}" fill="none" stroke="var(--accent)" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>
    ${epochMarkers}
    <text x="${PAD_L + PW / 2}" y="${H - 8}" text-anchor="middle" font-size="11" font-weight="600" fill="var(--text-secondary)">Epoch (0 → ${maxEpoch})</text>
    <text x="${PAD_L}" y="${PAD_T + PH + 14}" font-family="var(--font-mono)" font-size="9.5" fill="var(--text-muted)">0</text>
    <text x="${PAD_L + PW}" y="${PAD_T + PH + 14}" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="var(--text-muted)">${maxEpoch}</text>
  `;

  if (snap.epochHistory.length === 0) {
    readoutEl.textContent = `Baseline Epoch 0 MSE: ${fmt(snap.initialLoss, 4)}. Amber dots appear after each batch update.`;
  } else {
    const latest = snap.epochHistory[snap.epochHistory.length - 1]!;
    readoutEl.textContent = `Epoch 0: ${fmt(snap.initialLoss, 4)} → Epoch ${latest.epoch}: ${fmt(latest.loss, 4)} (${snap.batchHistory.length} total batch updates).`;
  }
}
