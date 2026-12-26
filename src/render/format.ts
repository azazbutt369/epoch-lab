import katex from 'katex';

export function fmt(n: number, digits = 3): string {
  const cleaned = Math.abs(n) < 1e-10 ? 0 : n;
  return cleaned.toFixed(digits);
}

export function fmtShort(n: number): string {
  const cleaned = Math.abs(n) < 1e-10 ? 0 : n;
  return cleaned.toFixed(2);
}

export function fmtParen(n: number, digits = 3): string {
  const s = fmt(n, digits);
  return n < 0 ? `(${s})` : s;
}

export function escHtml(raw: string): string {
  return raw
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

export function renderTex(tex: string, displayMode = true): string {
  return katex.renderToString(tex, {
    displayMode,
    output: 'htmlAndMathml',
    throwOnError: false,
    strict: false,
  });
}

export function formatPhaseLabel(phase: string): string {
  switch (phase) {
    case 'idle':
      return 'Ready to start';
    case 'forward':
      return '1. Forward Pass';
    case 'loss':
      return '2. Measure Loss (MSE)';
    case 'backward':
      return '3. Backprop & Accumulate';
    case 'update':
      return '4. Batch Weight Update';
    case 'epoch_end':
      return 'Epoch Complete';
    case 'complete':
      return 'Training Complete';
    default:
      return phase;
  }
}
