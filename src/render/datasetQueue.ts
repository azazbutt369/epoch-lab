import type { QueueSlot, TrainingSnapshot } from '../engine/types';
import { escHtml, fmt } from './format';

function stateText(state: QueueSlot['state']): string {
  switch (state) {
    case 'active':
      return 'Active';
    case 'accumulated':
      return 'Grad saved';
    case 'done':
      return 'Done';
    default:
      return 'Queued';
  }
}

export function renderDatasetQueue(
  container: HTMLElement,
  titleEl: HTMLElement,
  metaEl: HTMLElement,
  snap: TrainingSnapshot,
): void {
  const n = snap.dataset.samples.length;
  titleEl.textContent = `${snap.dataset.name} Dataset (N = ${n})`;
  const orderSummary = snap.shuffledLastEpoch ? 'Shuffled this epoch · ' : 'Original order · ';
  metaEl.textContent = `${orderSummary}${snap.iterationsPerEpoch} ${
    snap.iterationsPerEpoch === 1 ? 'batch' : 'batches'
  } per epoch`;

  // Group queue slots into their batch lanes
  const groups = new Map<number, QueueSlot[]>();
  for (const slot of snap.queue) {
    const existing = groups.get(slot.batchIndex) ?? [];
    existing.push(slot);
    groups.set(slot.batchIndex, existing);
  }

  const activeBatchIdx = snap.batchNumber > 0 ? snap.batchNumber - 1 : -1;
  const html: string[] = [];

  for (const [batchIdx, slots] of groups.entries()) {
    const isActive =
      batchIdx === activeBatchIdx &&
      snap.phase !== 'idle' &&
      snap.phase !== 'epoch_end' &&
      snap.phase !== 'complete';
    const laneClass = isActive ? 'batch-lane is-active-batch' : 'batch-lane';
    const chips = slots
      .map((slot) => {
        const s = slot.sample;
        const lossPart =
          slot.sampleLoss !== null ? `L=${fmt(slot.sampleLoss, 3)}` : `y=${s.y}`;
        return `
          <div class="sample-chip" data-state="${slot.state}">
            <div class="chip-top">
              <span>${escHtml(s.label)}</span>
              <span class="chip-state">${stateText(slot.state)}</span>
            </div>
            <div class="chip-coords">(${escHtml(s.display[0])}, ${escHtml(s.display[1])}) · ${lossPart}</div>
          </div>`;
      })
      .join('');

    html.push(`
      <div class="${laneClass}">
        <div class="batch-lane-label">
          <span>Batch ${batchIdx + 1}</span>
          <span>${slots.length} ${slots.length === 1 ? 'sample' : 'samples'}</span>
        </div>
        <div class="batch-chips">${chips}</div>
      </div>`);
  }

  container.innerHTML = html.join('');
}
