import type { MlpParams, SingleParams, TrainingSnapshot } from '../engine/types';
import { fmt } from './format';

function edgeStrokeWidth(weight: number): number {
  return Math.max(1.5, Math.min(5.2, 1.4 + Math.abs(weight) * 0.9));
}

function edgeColor(weight: number): string {
  return weight >= 0 ? 'var(--phase-forward)' : 'var(--phase-loss)';
}

function edgeDash(weight: number): string {
  return weight >= 0 ? '' : 'stroke-dasharray="5 4"';
}

function pulseClass(phase: string): string {
  if (phase === 'forward') return 'edge-pulse-forward';
  if (phase === 'backward') return 'edge-pulse-backward';
  return '';
}

function renderSingleSvg(snap: TrainingSnapshot): string {
  const p = snap.params as SingleParams;
  const f = snap.activeTrace?.forward.mode === 'single' ? snap.activeTrace.forward : null;
  const x = snap.activeTrace?.sample.x ?? null;
  const pulse = pulseClass(snap.phase);

  const edges = [
    { x1: 86, y1: 62, x2: 264, y2: 105, w: p.w1, label: `w₁=${fmt(p.w1, 2)}`, lx: 162, ly: 66 },
    { x1: 86, y1: 148, x2: 264, y2: 105, w: p.w2, label: `w₂=${fmt(p.w2, 2)}`, lx: 162, ly: 147 },
  ];

  const edgeSvg = edges
    .map(
      (e) => `
      <line x1="${e.x1}" y1="${e.y1}" x2="${e.x2}" y2="${e.y2}" stroke="${edgeColor(e.w)}" stroke-width="${edgeStrokeWidth(e.w)}" ${edgeDash(e.w)} stroke-linecap="round" opacity="0.88"/>
      ${pulse ? `<line x1="${e.x1}" y1="${e.y1}" x2="${e.x2}" y2="${e.y2}" stroke="var(--text-primary)" stroke-width="2.2" class="${pulse}" opacity="0.65"/>` : ''}
      <g transform="translate(${e.lx}, ${e.ly})">
        <rect x="-34" y="-11" width="68" height="21" rx="5" fill="var(--bg-surface)" stroke="var(--border-hairline)" stroke-width="1"/>
        <text x="0" y="4" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="600" fill="var(--text-primary)">${e.label}</text>
      </g>`,
    )
    .join('');

  const x1Val = x ? fmt(x[0], 2) : 'x₁';
  const x2Val = x ? fmt(x[1], 2) : 'x₂';
  const yHatVal = f ? fmt(f.yHat, 2) : 'σ(z)';
  const outBorder =
    snap.phase === 'loss'
      ? 'var(--phase-loss)'
      : snap.phase === 'backward'
        ? 'var(--phase-backward)'
        : snap.phase === 'update'
          ? 'var(--phase-update)'
          : 'var(--phase-forward)';

  return `
    <svg class="network-svg" viewBox="0 0 420 210" role="img">
      <title>Single neuron architecture showing live weights and activations</title>
      <desc>Two inputs x1 and x2 connect to one sigmoid neuron with w1=${fmt(p.w1, 2)}, w2=${fmt(p.w2, 2)}, and bias b=${fmt(p.b, 2)}.</desc>
      ${edgeSvg}
      <!-- Bias link -->
      <line x1="264" y1="42" x2="264" y2="75" stroke="var(--text-muted)" stroke-width="1.5" stroke-dasharray="3 3"/>
      <rect x="228" y="20" width="72" height="22" rx="5" fill="var(--bg-subtle)" stroke="var(--border-hairline)"/>
      <text x="264" y="35" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="600" fill="var(--text-primary)">b=${fmt(p.b, 2)}</text>

      <!-- Input 1 -->
      <circle cx="64" cy="62" r="24" fill="var(--bg-surface)" stroke="var(--phase-forward)" stroke-width="2"/>
      <text x="64" y="59" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text-secondary)">Study</text>
      <text x="64" y="73" text-anchor="middle" font-family="var(--font-mono)" font-size="11.5" font-weight="600" fill="var(--text-primary)">${x1Val}</text>

      <!-- Input 2 -->
      <circle cx="64" cy="148" r="24" fill="var(--bg-surface)" stroke="var(--phase-forward)" stroke-width="2"/>
      <text x="64" y="145" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text-secondary)">Sleep</text>
      <text x="64" y="159" text-anchor="middle" font-family="var(--font-mono)" font-size="11.5" font-weight="600" fill="var(--text-primary)">${x2Val}</text>

      <!-- Neuron -->
      <circle cx="264" cy="105" r="30" fill="var(--bg-surface)" stroke="${outBorder}" stroke-width="3"/>
      <text x="264" y="101" text-anchor="middle" font-size="11" font-weight="600" fill="var(--text-secondary)">∑ → σ</text>
      <text x="264" y="117" text-anchor="middle" font-family="var(--font-mono)" font-size="11.5" font-weight="700" fill="var(--text-primary)">${f ? `z=${fmt(f.z, 2)}` : 'neuron'}</text>

      <!-- Output arrow -->
      <line x1="294" y1="105" x2="344" y2="105" stroke="${outBorder}" stroke-width="2.5"/>
      <polygon points="344,100 354,105 344,110" fill="${outBorder}"/>
      <rect x="357" y="84" width="54" height="42" rx="8" fill="var(--bg-subtle)" stroke="${outBorder}" stroke-width="1.75"/>
      <text x="384" y="101" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--text-secondary)">ŷ</text>
      <text x="384" y="117" text-anchor="middle" font-family="var(--font-mono)" font-size="12" font-weight="700" fill="var(--text-primary)">${yHatVal}</text>

      ${
        snap.activeTrace
          ? `<text x="384" y="143" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" font-weight="600" fill="var(--text-secondary)">target y=${snap.activeTrace.sample.y}</text>`
          : ''
      }
    </svg>`;
}

function renderMlpSvg(snap: TrainingSnapshot): string {
  const p = snap.params as MlpParams;
  const f = snap.activeTrace?.forward.mode === 'mlp' ? snap.activeTrace.forward : null;
  const x = snap.activeTrace?.sample.x ?? null;
  const pulse = pulseClass(snap.phase);

  const lines = [
    { x1: 72, y1: 66, x2: 204, y2: 66, w: p.w11 },
    { x1: 72, y1: 66, x2: 204, y2: 154, w: p.w21 },
    { x1: 72, y1: 154, x2: 204, y2: 66, w: p.w12 },
    { x1: 72, y1: 154, x2: 204, y2: 154, w: p.w22 },
    { x1: 230, y1: 66, x2: 334, y2: 110, w: p.v1 },
    { x1: 230, y1: 154, x2: 334, y2: 110, w: p.v2 },
  ];

  const edgeSvg = lines
    .map(
      (e) => `
      <line x1="${e.x1}" y1="${e.y1}" x2="${e.x2}" y2="${e.y2}" stroke="${edgeColor(e.w)}" stroke-width="${edgeStrokeWidth(e.w)}" ${edgeDash(e.w)} opacity="0.88" stroke-linecap="round"/>
      ${pulse ? `<line x1="${e.x1}" y1="${e.y1}" x2="${e.x2}" y2="${e.y2}" stroke="var(--text-primary)" stroke-width="2" class="${pulse}" opacity="0.6"/>` : ''}`,
    )
    .join('');

  const outBorder =
    snap.phase === 'loss'
      ? 'var(--phase-loss)'
      : snap.phase === 'backward'
        ? 'var(--phase-backward)'
        : snap.phase === 'update'
          ? 'var(--phase-update)'
          : 'var(--phase-forward)';

  return `
    <svg class="network-svg" viewBox="0 0 460 220" role="img">
      <title>2-2-1 MLP neural network diagram for XOR</title>
      <desc>Two inputs connect to two hidden sigmoid neurons h1 and h2, feeding one output sigmoid neuron. Output weights v1=${fmt(p.v1, 2)}, v2=${fmt(p.v2, 2)}, bias bo=${fmt(p.bOut, 2)}.</desc>
      ${edgeSvg}

      <!-- Layer headers -->
      <text x="54" y="24" text-anchor="middle" font-size="10.5" font-weight="600" fill="var(--text-muted)">INPUT</text>
      <text x="218" y="24" text-anchor="middle" font-size="10.5" font-weight="600" fill="var(--text-muted)">HIDDEN</text>
      <text x="358" y="24" text-anchor="middle" font-size="10.5" font-weight="600" fill="var(--text-muted)">OUTPUT</text>

      <!-- Weight labels for clarity on output layer -->
      <rect x="255" y="61" width="54" height="19" rx="4" fill="var(--bg-surface)" stroke="var(--border-hairline)"/>
      <text x="282" y="74" text-anchor="middle" font-family="var(--font-mono)" font-size="10" font-weight="600" fill="var(--text-primary)">v₁=${fmt(p.v1, 2)}</text>
      <rect x="255" y="139" width="54" height="19" rx="4" fill="var(--bg-surface)" stroke="var(--border-hairline)"/>
      <text x="282" y="152" text-anchor="middle" font-family="var(--font-mono)" font-size="10" font-weight="600" fill="var(--text-primary)">v₂=${fmt(p.v2, 2)}</text>

      <!-- Inputs -->
      <circle cx="54" cy="66" r="22" fill="var(--bg-surface)" stroke="var(--phase-forward)" stroke-width="2"/>
      <text x="54" y="63" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-secondary)">x₁</text>
      <text x="54" y="76" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="600" fill="var(--text-primary)">${x ? x[0] : '–'}</text>

      <circle cx="54" cy="154" r="22" fill="var(--bg-surface)" stroke="var(--phase-forward)" stroke-width="2"/>
      <text x="54" y="151" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-secondary)">x₂</text>
      <text x="54" y="164" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="600" fill="var(--text-primary)">${x ? x[1] : '–'}</text>

      <!-- Hidden units -->
      <circle cx="218" cy="66" r="24" fill="var(--bg-surface)" stroke="var(--accent)" stroke-width="2.2"/>
      <text x="218" y="63" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-secondary)">h₁</text>
      <text x="218" y="77" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" font-weight="600" fill="var(--text-primary)">${f ? fmt(f.a1, 2) : `b=${fmt(p.b1, 1)}`}</text>

      <circle cx="218" cy="154" r="24" fill="var(--bg-surface)" stroke="var(--accent)" stroke-width="2.2"/>
      <text x="218" y="151" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-secondary)">h₂</text>
      <text x="218" y="165" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" font-weight="600" fill="var(--text-primary)">${f ? fmt(f.a2, 2) : `b=${fmt(p.b2, 1)}`}</text>

      <!-- Output -->
      <circle cx="358" cy="110" r="26" fill="var(--bg-surface)" stroke="${outBorder}" stroke-width="3"/>
      <text x="358" y="106" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--text-secondary)">ŷ</text>
      <text x="358" y="121" text-anchor="middle" font-family="var(--font-mono)" font-size="11.5" font-weight="700" fill="var(--text-primary)">${f ? fmt(f.yHat, 2) : 'σ'}</text>

      <text x="358" y="154" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" font-weight="600" fill="var(--text-secondary)">bₒ=${fmt(p.bOut, 2)}</text>
      ${
        snap.activeTrace
          ? `<text x="423" y="114" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="700" fill="var(--text-primary)">y=${snap.activeTrace.sample.y}</text>`
          : ''
      }
    </svg>`;
}

export function renderNetworkSvg(
  container: HTMLElement,
  titleEl: HTMLElement,
  metaEl: HTMLElement,
  snap: TrainingSnapshot,
): void {
  if (snap.config.mode === 'single') {
    titleEl.textContent = 'Single Neuron (2 → 1)';
    metaEl.textContent = '3 trainable parameters';
    container.innerHTML = renderSingleSvg(snap);
  } else {
    titleEl.textContent = 'Hidden-Layer MLP (2 → 2 → 1)';
    metaEl.textContent = '9 trainable parameters';
    container.innerHTML = renderMlpSvg(snap);
  }
}
