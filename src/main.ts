import 'katex/dist/katex.min.css';
import './styles/tokens.css';
import './styles/base.css';
import './styles/layout.css';
import './styles/components.css';

import { getBatchOptionsForDataset } from './engine/datasets';
import { EpochTrainer } from './engine/trainer';
import type { NetworkMode, PlaybackSpeed, TrainingSnapshot } from './engine/types';
import { renderDatasetQueue } from './render/datasetQueue';
import { renderDecisionPlot } from './render/decisionPlot';
import { renderEquations, renderIterationsFormula } from './render/equations';
import { fmt, formatPhaseLabel } from './render/format';
import { renderLossChart } from './render/lossChart';
import { renderNetworkSvg } from './render/networkSvg';

type ThemePref = 'auto' | 'light' | 'dark';

const STORAGE_THEME_KEY = 'epochlab-theme';

function byId<T extends Element>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing required element #${id}`);
  return el as unknown as T;
}

const el = {
  modeSingle: byId<HTMLButtonElement>('btn-mode-single'),
  modeMlp: byId<HTMLButtonElement>('btn-mode-mlp'),
  btnTheme: byId<HTMLButtonElement>('btn-theme'),
  themeIcon: byId<HTMLElement>('theme-icon'),
  themeLabel: byId<HTMLElement>('theme-label'),
  liveAnnouncer: byId<HTMLElement>('live-announcer'),

  statEpoch: byId<HTMLElement>('stat-epoch'),
  statBatch: byId<HTMLElement>('stat-batch'),
  statSample: byId<HTMLElement>('stat-sample'),
  statLoss: byId<HTMLElement>('stat-loss'),
  statAcc: byId<HTMLElement>('stat-acc'),
  epochProgress: byId<HTMLProgressElement>('epoch-progress'),
  phaseBadge: byId<HTMLElement>('phase-badge'),
  phaseBadgeText: byId<HTMLElement>('phase-badge-text'),
  itersFormula: byId<HTMLElement>('iters-formula'),

  paramsDisclosure: byId<HTMLDetailsElement>('params-disclosure'),
  paramsSummaryValues: byId<HTMLElement>('params-summary-values'),
  batchOptions: byId<HTMLElement>('batch-options'),
  batchHint: byId<HTMLElement>('batch-hint'),
  inputLr: byId<HTMLInputElement>('input-lr'),
  outLr: byId<HTMLOutputElement>('out-lr'),
  inputEpochs: byId<HTMLInputElement>('input-epochs'),
  outEpochs: byId<HTMLOutputElement>('out-epochs'),
  inputShuffle: byId<HTMLInputElement>('input-shuffle'),
  shuffleHint: byId<HTMLElement>('shuffle-hint'),

  queueTitle: byId<HTMLElement>('queue-title'),
  queueMeta: byId<HTMLElement>('queue-meta'),
  datasetQueue: byId<HTMLElement>('dataset-queue'),

  networkTitle: byId<HTMLElement>('network-title'),
  networkMeta: byId<HTMLElement>('network-meta'),
  networkContainer: byId<HTMLElement>('network-container'),

  tabBoundary: byId<HTMLButtonElement>('tab-boundary'),
  tabLoss: byId<HTMLButtonElement>('tab-loss'),
  panelBoundary: byId<HTMLElement>('panel-boundary'),
  panelLoss: byId<HTMLElement>('panel-loss'),
  boundaryCanvas: byId<HTMLCanvasElement>('boundary-canvas'),
  boundarySvg: byId<SVGSVGElement>('boundary-svg'),
  boundaryReadout: byId<HTMLElement>('boundary-readout'),
  lossSvg: byId<SVGSVGElement>('loss-svg'),
  lossReadout: byId<HTMLElement>('loss-readout'),

  mathStepLabel: byId<HTMLElement>('math-step-label'),
  equationsContainer: byId<HTMLElement>('equations-container'),
  intuitionText: byId<HTMLElement>('intuition-text'),
  phasePills: Array.from(document.querySelectorAll<HTMLElement>('.phase-step-pill')),

  btnPlay: byId<HTMLButtonElement>('btn-play'),
  playIcon: byId<SVGSVGElement>('play-icon'),
  playLabel: byId<HTMLElement>('play-label'),
  btnStepPhase: byId<HTMLButtonElement>('btn-step-phase'),
  btnStepBatch: byId<HTMLButtonElement>('btn-step-batch'),
  btnStepEpoch: byId<HTMLButtonElement>('btn-step-epoch'),
  btnReset: byId<HTMLButtonElement>('btn-reset'),
  selectSpeed: byId<HTMLSelectElement>('select-speed'),
};

const trainer = new EpochTrainer({ mode: 'single' });
let isPlaying = false;
let rafId: number | null = null;
let lastTickMs = 0;
let speed: PlaybackSpeed = 'normal';
let themePref: ThemePref = loadThemePref();
let lastAnnouncedMilestone = '';

function loadThemePref(): ThemePref {
  try {
    const val = localStorage.getItem(STORAGE_THEME_KEY);
    if (val === 'light' || val === 'dark') return val;
  } catch {
    // Ignore storage access errors in restricted contexts.
  }
  return 'auto';
}

function saveThemePref(pref: ThemePref): void {
  try {
    if (pref === 'auto') {
      localStorage.removeItem(STORAGE_THEME_KEY);
    } else {
      localStorage.setItem(STORAGE_THEME_KEY, pref);
    }
  } catch {
    // Ignore storage errors.
  }
}

function themeIconSvg(pref: ThemePref): string {
  if (pref === 'light') {
    return '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>';
  }
  if (pref === 'dark') {
    return '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
  }
  return '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 3v18" /><path d="M12 3a9 9 0 0 1 0 18z" fill="currentColor" opacity="0.3"/></svg>';
}

function applyTheme(pref: ThemePref, redraw = true): void {
  themePref = pref;
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) {
    meta.setAttribute('content', pref === 'auto' ? 'light dark' : pref);
  }
  const label = pref === 'auto' ? 'Auto' : pref === 'light' ? 'Light' : 'Dark';
  const next = pref === 'auto' ? 'Light' : pref === 'light' ? 'Dark' : 'Auto';
  el.themeIcon.innerHTML = themeIconSvg(pref);
  el.themeLabel.textContent = label;
  el.btnTheme.setAttribute('aria-label', `Color theme: ${label}. Activate to switch to ${next}.`);
  if (redraw) {
    renderDecisionPlot(el.boundaryCanvas, el.boundarySvg, el.boundaryReadout, trainer.getSnapshot());
  }
}

function syncSliderVars(slider: HTMLInputElement): void {
  slider.style.setProperty('--attr-min', slider.min || '0');
  slider.style.setProperty('--attr-max', slider.max || '100');
  slider.style.setProperty('--control-value', slider.value);
}

function announce(message: string): void {
  if (message === lastAnnouncedMilestone) return;
  lastAnnouncedMilestone = message;
  el.liveAnnouncer.textContent = message;
}

function renderBatchButtons(snap: TrainingSnapshot): void {
  const n = snap.dataset.samples.length;
  const options = getBatchOptionsForDataset(n);
  el.batchOptions.innerHTML = options
    .map(
      (b) =>
        `<button type="button" class="seg-btn" data-batch="${b}" aria-pressed="${snap.config.batchSize === b}">${b}${b === n ? ' (Full)' : ''}</button>`,
    )
    .join('');

  el.batchOptions.querySelectorAll<HTMLButtonElement>('button[data-batch]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const nextB = Number(btn.dataset.batch);
      stopPlayback();
      const s = trainer.reset({ batchSize: nextB });
      render(s);
      announce(`Batch size set to ${nextB}. Training reset to Epoch 0.`);
    });
  });

  const label =
    snap.config.batchSize === 1
      ? 'SGD: 1 update per sample'
      : snap.config.batchSize === n
        ? 'Full-batch: 1 update per epoch'
        : `Mini-batch: ${snap.iterationsPerEpoch} updates/epoch`;
  el.batchHint.textContent = label;
}

function syncParameterControls(snap: TrainingSnapshot): void {
  if (snap.config.mode === 'mlp') {
    el.inputEpochs.min = '20';
    el.inputEpochs.max = '300';
    el.inputEpochs.step = '10';
    el.inputLr.max = '4.5';
  } else {
    el.inputEpochs.min = '5';
    el.inputEpochs.max = '60';
    el.inputEpochs.step = '5';
    el.inputLr.max = '4.0';
  }

  el.inputLr.value = snap.config.learningRate.toFixed(1);
  el.outLr.textContent = snap.config.learningRate.toFixed(2);
  syncSliderVars(el.inputLr);

  el.inputEpochs.value = String(snap.config.targetEpochs);
  el.outEpochs.textContent = String(snap.config.targetEpochs);
  syncSliderVars(el.inputEpochs);

  el.inputShuffle.checked = snap.config.shuffle;
  el.shuffleHint.textContent =
    snap.config.batchSize === snap.dataset.samples.length
      ? 'Full-batch sums all samples, so order does not change weights'
      : 'Reorders samples between epochs';

  el.paramsSummaryValues.textContent = `B = ${snap.config.batchSize} · η = ${snap.config.learningRate.toFixed(2)} · ${snap.config.targetEpochs} epochs · Shuffle ${snap.config.shuffle ? 'on' : 'off'}`;
}

function updatePlayButtonUi(): void {
  const snap = trainer.getSnapshot();
  el.btnPlay.setAttribute('aria-pressed', String(isPlaying));
  el.playLabel.textContent = isPlaying ? 'Pause' : snap.isComplete ? 'Done' : 'Play';
  el.playIcon.innerHTML = isPlaying
    ? '<rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/>'
    : '<path d="M8 5v14l11-7z"/>';

  el.btnPlay.disabled = snap.isComplete && !isPlaying;
  el.btnStepPhase.disabled = snap.isComplete;
  el.btnStepBatch.disabled = snap.isComplete;
  el.btnStepEpoch.disabled = snap.isComplete;
}

function render(snap: TrainingSnapshot): void {
  // Model toggle state
  el.modeSingle.setAttribute('aria-pressed', String(snap.config.mode === 'single'));
  el.modeMlp.setAttribute('aria-pressed', String(snap.config.mode === 'mlp'));

  // Status metrics
  el.statEpoch.textContent = `${snap.epoch} / ${snap.totalEpochs}`;
  el.statBatch.textContent = `${snap.batchNumber} / ${snap.iterationsPerEpoch}`;
  el.statSample.textContent = `${snap.sampleNumber} / ${snap.dataset.samples.length}`;
  el.statLoss.textContent = fmt(snap.currentDatasetLoss, 4);
  el.statAcc.textContent = `${Math.round(snap.currentAccuracy * 100)}%`;

  el.epochProgress.max = snap.dataset.samples.length;
  el.epochProgress.value = snap.sampleNumber;
  el.epochProgress.textContent = `${snap.sampleNumber} / ${snap.dataset.samples.length}`;

  el.phaseBadge.setAttribute('data-phase', snap.phase);
  el.phaseBadgeText.textContent = formatPhaseLabel(snap.phase);

  // Pipeline pills
  for (const pill of el.phasePills) {
    const isMatch = pill.dataset.step === snap.phase;
    pill.setAttribute('data-active', String(isMatch));
  }

  renderIterationsFormula(el.itersFormula, snap);
  renderBatchButtons(snap);
  syncParameterControls(snap);
  renderDatasetQueue(el.datasetQueue, el.queueTitle, el.queueMeta, snap);
  renderNetworkSvg(el.networkContainer, el.networkTitle, el.networkMeta, snap);
  renderEquations(el.equationsContainer, el.mathStepLabel, el.intuitionText, snap);
  renderDecisionPlot(el.boundaryCanvas, el.boundarySvg, el.boundaryReadout, snap);
  renderLossChart(el.lossSvg, el.lossReadout, snap);
  updatePlayButtonUi();
}

function tickIntervalMs(): number {
  const isMlp = trainer.getConfig().mode === 'mlp';
  if (speed === 'slow') return 950;
  if (speed === 'normal') return isMlp ? 180 : 480;
  return isMlp ? 45 : 110;
}

function loop(nowMs: number): void {
  if (!isPlaying) return;
  const interval = tickIntervalMs();
  if (nowMs - lastTickMs >= interval) {
    lastTickMs = nowMs;
    const isFastMlp = speed === 'fast' && trainer.getConfig().mode === 'mlp';
    const snap = isFastMlp ? trainer.stepEpoch() : trainer.stepPhase();
    render(snap);
    if (snap.phase === 'epoch_end') {
      announce(`Epoch ${snap.epoch} complete. Loss ${fmt(snap.currentDatasetLoss, 4)}.`);
    } else if (snap.isComplete) {
      announce(`Training complete after ${snap.epoch} epochs. Final loss ${fmt(snap.currentDatasetLoss, 4)}.`);
      stopPlayback();
      return;
    }
  }
  rafId = requestAnimationFrame(loop);
}

function startPlayback(): void {
  if (trainer.getSnapshot().isComplete) return;
  isPlaying = true;
  lastTickMs = performance.now();
  updatePlayButtonUi();
  rafId = requestAnimationFrame(loop);
}

function stopPlayback(): void {
  isPlaying = false;
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  updatePlayButtonUi();
}

function switchMode(mode: NetworkMode): void {
  if (trainer.getConfig().mode === mode) return;
  stopPlayback();
  const snap = trainer.reset({ mode });
  render(snap);
  announce(
    mode === 'single'
      ? 'Switched to Single Neuron model on Pass Exam dataset.'
      : 'Switched to 2-2-1 hidden layer MLP on XOR dataset.',
  );
}

function setPlotTab(tab: 'boundary' | 'loss', moveFocus = false): void {
  const isBoundary = tab === 'boundary';
  el.tabBoundary.setAttribute('aria-selected', String(isBoundary));
  el.tabLoss.setAttribute('aria-selected', String(!isBoundary));
  el.tabBoundary.tabIndex = isBoundary ? 0 : -1;
  el.tabLoss.tabIndex = isBoundary ? -1 : 0;
  el.panelBoundary.classList.toggle('is-active', isBoundary);
  el.panelLoss.classList.toggle('is-active', !isBoundary);
  if (moveFocus) {
    (isBoundary ? el.tabBoundary : el.tabLoss).focus();
  }
}

el.tabBoundary.tabIndex = 0;
el.tabLoss.tabIndex = -1;

// Event bindings
el.modeSingle.addEventListener('click', () => switchMode('single'));
el.modeMlp.addEventListener('click', () => switchMode('mlp'));

el.btnTheme.addEventListener('click', () => {
  const next: ThemePref = themePref === 'auto' ? 'light' : themePref === 'light' ? 'dark' : 'auto';
  saveThemePref(next);
  applyTheme(next);
  announce(`Color theme switched to ${next}.`);
});

window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
  if (themePref === 'auto') {
    renderDecisionPlot(el.boundaryCanvas, el.boundarySvg, el.boundaryReadout, trainer.getSnapshot());
  }
});

window.addEventListener('storage', (ev) => {
  if (ev.key === STORAGE_THEME_KEY) {
    applyTheme(loadThemePref());
  }
});

el.inputLr.addEventListener('input', () => {
  const val = Number(el.inputLr.value);
  syncSliderVars(el.inputLr);
  const snap = trainer.updateLiveSettings({ learningRate: val });
  el.outLr.textContent = snap.config.learningRate.toFixed(2);
  el.paramsSummaryValues.textContent = `B = ${snap.config.batchSize} · η = ${snap.config.learningRate.toFixed(2)} · ${snap.config.targetEpochs} epochs · Shuffle ${snap.config.shuffle ? 'on' : 'off'}`;
});

el.inputEpochs.addEventListener('input', () => {
  const val = Number(el.inputEpochs.value);
  syncSliderVars(el.inputEpochs);
  const snap = trainer.updateLiveSettings({ targetEpochs: val });
  render(snap);
});

el.inputShuffle.addEventListener('change', () => {
  const snap = trainer.updateLiveSettings({ shuffle: el.inputShuffle.checked });
  render(snap);
  announce(`Shuffle each epoch turned ${snap.config.shuffle ? 'on' : 'off'}.`);
});

el.btnPlay.addEventListener('click', () => {
  if (isPlaying) {
    stopPlayback();
  } else {
    startPlayback();
  }
});

el.btnStepPhase.addEventListener('click', () => {
  stopPlayback();
  const snap = trainer.stepPhase();
  render(snap);
  if (snap.phase === 'update') {
    announce(`Batch ${snap.batchNumber} updated weights.`);
  } else if (snap.phase === 'epoch_end' || snap.phase === 'complete') {
    announce(`Epoch ${snap.epoch} complete. Loss ${fmt(snap.currentDatasetLoss, 4)}.`);
  }
});

el.btnStepBatch.addEventListener('click', () => {
  stopPlayback();
  const snap = trainer.stepBatch();
  render(snap);
  announce(`Batch ${snap.batchNumber} of epoch ${snap.epoch} finished.`);
});

el.btnStepEpoch.addEventListener('click', () => {
  stopPlayback();
  const snap = trainer.stepEpoch();
  render(snap);
  announce(`Epoch ${snap.epoch} finished. MSE ${fmt(snap.currentDatasetLoss, 4)}, accuracy ${Math.round(snap.currentAccuracy * 100)}%.`);
});

el.btnReset.addEventListener('click', () => {
  stopPlayback();
  const snap = trainer.reset();
  render(snap);
  announce('Training reset to Epoch 0.');
});

el.selectSpeed.addEventListener('change', () => {
  speed = el.selectSpeed.value as PlaybackSpeed;
});

el.tabBoundary.addEventListener('click', () => setPlotTab('boundary'));
el.tabLoss.addEventListener('click', () => setPlotTab('loss'));
for (const tabBtn of [el.tabBoundary, el.tabLoss]) {
  tabBtn.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      setPlotTab(tabBtn === el.tabBoundary ? 'loss' : 'boundary', true);
    } else if (e.key === 'Home') {
      e.preventDefault();
      setPlotTab('boundary', true);
    } else if (e.key === 'End') {
      e.preventDefault();
      setPlotTab('loss', true);
    }
  });
}

// Keyboard shortcuts (ignored when focused inside inputs/selects/buttons with Space)
window.addEventListener('keydown', (e) => {
  const target = e.target as HTMLElement | null;
  if (target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName)) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;

  if (e.key === ' ' && target?.tagName !== 'BUTTON' && target?.tagName !== 'SUMMARY') {
    e.preventDefault();
    isPlaying ? stopPlayback() : startPlayback();
  } else if (e.key === 'ArrowRight') {
    e.preventDefault();
    stopPlayback();
    render(trainer.stepPhase());
  } else if (e.key === 'b' || e.key === 'B') {
    stopPlayback();
    render(trainer.stepBatch());
  } else if (e.key === 'e' || e.key === 'E') {
    stopPlayback();
    render(trainer.stepEpoch());
  } else if (e.key === 'r' || e.key === 'R') {
    stopPlayback();
    render(trainer.reset());
  }
});

// Default training setup disclosure open on tablet/desktop, collapsed on narrow phones.
if (window.matchMedia('(min-width: 48rem)').matches) {
  el.paramsDisclosure.open = true;
}

applyTheme(themePref, false);
render(trainer.getSnapshot());
