import type {
  MlpParams,
  SingleParams,
  TrainingSnapshot,
} from '../engine/types';
import { fmt, fmtParen, renderTex } from './format';

interface EqBlock {
  tone: 'neutral' | 'forward' | 'loss' | 'backward' | 'update';
  title: string;
  formulaTex: string;
  liveTex: string;
  note?: string | undefined;
}

function renderBlock(block: EqBlock): string {
  const noteHtml = block.note ? `<p class="eq-note">${block.note}</p>` : '';
  return `
    <div class="eq-block" data-tone="${block.tone}">
      <div class="eq-title">${block.title}</div>
      <div class="eq-scroll" role="region" tabindex="0" aria-label="${block.title} formula">
        ${renderTex(block.formulaTex, true)}
      </div>
      <div class="eq-scroll" role="region" tabindex="0" aria-label="${block.title} live values">
        ${renderTex(block.liveTex, true)}
      </div>
      ${noteHtml}
    </div>`;
}

export function renderIterationsFormula(el: HTMLElement, snap: TrainingSnapshot): void {
  const n = snap.dataset.samples.length;
  const b = snap.config.batchSize;
  const iters = snap.iterationsPerEpoch;
  const batchKind = b === 1 ? 'SGD' : b === n ? 'Full-Batch' : 'Mini-Batch';
  el.innerHTML = renderTex(
    `\\text{Iters / Epoch} = \\left\\lceil \\frac{N}{B} \\right\\rceil = \\left\\lceil \\frac{${n}}{${b}} \\right\\rceil = ${iters}\\;(\\text{${batchKind}})`,
    false,
  );
}

function buildSingleBlocks(snap: TrainingSnapshot): {
  blocks: EqBlock[];
  stepLabel: string;
  intuition: string;
} {
  const p = snap.params as SingleParams;
  const trace = snap.activeTrace;
  const upd = snap.lastUpdate;

  if (snap.phase === 'idle') {
    const x0 = snap.dataset.samples[0]!;
    return {
      stepLabel: 'Epoch 0 · Before training',
      blocks: [
        {
          tone: 'forward',
          title: 'Model Equation (Single Neuron)',
          formulaTex: '\\begin{aligned} z &= w_1 x_1 + w_2 x_2 + b \\\\ \\hat{y} &= \\sigma(z) = \\frac{1}{1 + e^{-z}} \\end{aligned}',
          liveTex: `w_1=${fmt(p.w1)},\\; w_2=${fmt(p.w2)},\\; b=${fmt(p.b)}`,
          note: `Starting MSE across all ${snap.dataset.samples.length} samples is ${fmt(snap.initialLoss, 4)} (${Math.round(snap.currentAccuracy * 100)}% correct).`,
        },
        {
          tone: 'loss',
          title: 'Epoch Objective (Mean Squared Error)',
          formulaTex: 'L_{\\text{epoch}} = \\frac{1}{N} \\sum_{i=1}^{N} (\\hat{y}_i - y_i)^2',
          liveTex: `L_0 = ${fmt(snap.initialLoss, 4)} \\quad (\\text{next: ${x0.label}})`,
        },
      ],
      intuition:
        'Before Epoch 1 begins, the neuron holds arbitrary initial weights that only get about a third of students right. Press Play or Next Step to walk through 1 sample, 1 batch update, and 1 full epoch.',
    };
  }

  if (snap.phase === 'epoch_end' || snap.phase === 'complete') {
    const last = snap.epochHistory[snap.epochHistory.length - 1]!;
    const prev = last.previousLoss ?? snap.initialLoss;
    const delta = last.loss - prev;
    const sign = delta <= 0 ? '' : '+';
    const doneTitle =
      snap.phase === 'complete'
        ? `Finished all ${snap.totalEpochs} epochs`
        : `Epoch ${last.epoch} of ${snap.totalEpochs} complete`;
    return {
      stepLabel: doneTitle,
      blocks: [
        {
          tone: 'update',
          title: 'Epoch Average Loss (Full Pass Over N Samples)',
          formulaTex: 'L_{\\text{epoch}} = \\frac{1}{N} \\sum_{i=1}^{N} (\\hat{y}_i - y_i)^2',
          liveTex: `L_{${last.epoch}} = ${fmt(last.loss, 4)} \\quad (\\Delta L = ${sign}${fmt(delta, 4)})`,
          note: `Accuracy is now ${Math.round(last.accuracy * 100)}% after ${snap.totalIterations} total weight updates.`,
        },
        {
          tone: 'neutral',
          title: 'Updated Parameters Entering Next Epoch',
          formulaTex: '\\theta = (w_1,\\; w_2,\\; b)',
          liveTex: `w_1=${fmt(p.w1)},\\; w_2=${fmt(p.w2)},\\; b=${fmt(p.b)}`,
        },
      ],
      intuition:
        snap.phase === 'complete'
          ? `Every epoch passed through all ${snap.dataset.samples.length} samples once, applying ${snap.iterationsPerEpoch} batch updates per epoch. Loss moved from ${fmt(snap.initialLoss, 4)} to ${fmt(last.loss, 4)}.`
          : `Epoch ${last.epoch} is complete because the network visited every sample exactly once across ${snap.iterationsPerEpoch} ${snap.iterationsPerEpoch === 1 ? 'batch' : 'batches'}. Starting Epoch ${last.epoch + 1} reuses the improved weights${snap.config.shuffle ? ' with a freshly shuffled sample order.' : '.'}`,
    };
  }

  if (snap.phase === 'update' && upd) {
    const bp = upd.paramsBefore as SingleParams;
    const ap = upd.paramsAfter as SingleParams;
    const g = upd.meanGrads as { mode: 'single'; w1: number; w2: number; b: number };
    const sampleNames = upd.batchSampleIds.map((id) => `S${id}`).join(', ');
    return {
      stepLabel: `Epoch ${upd.epoch} · Batch ${upd.batchIndex + 1} weight update`,
      blocks: [
        {
          tone: 'backward',
          title: `Mean Gradient Over Batch (${sampleNames})`,
          formulaTex: '\\bar{g}_\\theta = \\frac{1}{|B|} \\sum_{i \\in B} \\frac{\\partial L_i}{\\partial \\theta}',
          liveTex: `\\bar{g}_{w_1}=${fmt(g.w1)},\\; \\bar{g}_{w_2}=${fmt(g.w2)},\\; \\bar{g}_b=${fmt(g.b)}`,
          note: `Batch mean MSE: ${fmt(upd.batchLoss, 4)} (iteration #${snap.totalIterations}).`,
        },
        {
          tone: 'update',
          title: 'SGD Weight Update Step',
          formulaTex: '\\theta \\leftarrow \\theta - \\eta\\,\\bar{g}_\\theta',
          liveTex: `\\begin{aligned} w_1 &\\leftarrow ${fmt(bp.w1)} - ${fmt(upd.learningRate, 1)}\\cdot${fmtParen(g.w1)} = ${fmt(ap.w1)} \\\\ w_2 &\\leftarrow ${fmt(bp.w2)} - ${fmt(upd.learningRate, 1)}\\cdot${fmtParen(g.w2)} = ${fmt(ap.w2)} \\\\ b &\\leftarrow ${fmt(bp.b)} - ${fmt(upd.learningRate, 1)}\\cdot${fmtParen(g.b)} = ${fmt(ap.b)} \\end{aligned}`,
        },
      ],
      intuition: `That was 1 training iteration (batch update). All ${upd.batchSize} ${upd.batchSize === 1 ? 'sample' : 'samples'} in this batch contributed their gradients, which were averaged before nudging w₁, w₂, and b downhill.`,
    };
  }

  if (!trace || trace.forward.mode !== 'single' || trace.backward.mode !== 'single') {
    return { stepLabel: 'Ready', blocks: [], intuition: '' };
  }

  const tp = trace.paramsBefore as SingleParams;
  const f = trace.forward;
  const b = trace.backward;
  const s = trace.sample;
  const x1 = s.x[0];
  const x2 = s.x[1];

  const blocks: EqBlock[] = [
    {
      tone: 'forward',
      title: `1. Forward Pass (${s.label}: x₁=${fmt(x1, 2)}, x₂=${fmt(x2, 2)}, y=${s.y})`,
      formulaTex: 'z = w_1 x_1 + w_2 x_2 + b, \\quad \\hat{y} = \\sigma(z)',
      liveTex: `\\begin{aligned} z &= ${fmt(tp.w1)}(${fmt(x1, 2)}) + ${fmtParen(tp.w2)}(${fmt(x2, 2)}) + ${fmtParen(tp.b)} = ${fmt(f.z)} \\\\ \\hat{y} &= \\sigma(${fmt(f.z)}) = ${fmt(f.yHat)} \\end{aligned}`,
    },
  ];

  if (snap.phase === 'loss' || snap.phase === 'backward') {
    blocks.push({
      tone: 'loss',
      title: '2. Sample Loss (MSE)',
      formulaTex: 'L_i = (\\hat{y}_i - y_i)^2',
      liveTex: `L_{${s.id}} = (${fmt(f.yHat)} - ${s.y})^2 = ${fmt(trace.loss, 4)}`,
      note:
        snap.runningBatchLoss !== null
          ? `Running mean loss in Batch ${trace.batchIndex + 1}: ${fmt(snap.runningBatchLoss, 4)}.`
          : undefined,
    });
  }

  if (snap.phase === 'backward') {
    const acc = snap.accumulatedGrads as { mode: 'single'; w1: number; w2: number; b: number };
    blocks.push({
      tone: 'backward',
      title: `3. Backpropagation (${snap.accumulatedCount}/${Math.min(snap.config.batchSize, snap.dataset.samples.length)} in batch)`,
      formulaTex: '\\begin{aligned} \\delta &= 2(\\hat{y}-y)\\hat{y}(1-\\hat{y}) \\\\ \\tfrac{\\partial L_i}{\\partial w_k} &= \\delta x_k, \\quad \\tfrac{\\partial L_i}{\\partial b} = \\delta \\end{aligned}',
      liveTex: `\\begin{aligned} \\delta &= 2(${fmt(f.yHat - s.y)})(${fmt(f.yHat)})(${fmt(1 - f.yHat)}) = ${fmt(b.delta)} \\\\ g_{w_1} &= ${fmt(b.grads.w1)},\\; g_{w_2} = ${fmt(b.grads.w2)},\\; g_b = ${fmt(b.grads.b)} \\\\ \\Sigma g &= (${fmt(acc.w1)},\\; ${fmt(acc.w2)},\\; ${fmt(acc.b)}) \\end{aligned}`,
    });
  }

  const intuition =
    snap.phase === 'forward'
      ? `The neuron multiplies ${s.label}'s normalized Study (${fmt(x1, 2)}) and Sleep (${fmt(x2, 2)}) values by its weights, adds bias b, and squashes the score through sigmoid to predict ${fmt(f.yHat)} (target is ${s.y}).`
      : snap.phase === 'loss'
        ? `Mean Squared Error squares the gap between prediction (${fmt(f.yHat)}) and true label (${s.y}), giving ${fmt(trace.loss, 4)}. Larger mistakes produce much steeper error.`
        : `Backprop applies the chain rule to learn how much each weight caused ${s.label}'s error. Instead of updating immediately (unless B = 1), these gradients wait inside the batch accumulator until Batch ${trace.batchIndex + 1} completes.`;

  return {
    stepLabel: `Epoch ${snap.epoch} · Batch ${trace.batchIndex + 1}/${snap.iterationsPerEpoch} · ${s.label}`,
    blocks,
    intuition,
  };
}

function buildMlpBlocks(snap: TrainingSnapshot): {
  blocks: EqBlock[];
  stepLabel: string;
  intuition: string;
} {
  const p = snap.params as MlpParams;
  const trace = snap.activeTrace;
  const upd = snap.lastUpdate;

  if (snap.phase === 'idle') {
    return {
      stepLabel: 'Epoch 0 · XOR 2→2→1 MLP',
      blocks: [
        {
          tone: 'forward',
          title: 'Two-Layer Forward Equations (9 Params)',
          formulaTex: '\\begin{aligned} a_j &= \\sigma(w_{j1}x_1 + w_{j2}x_2 + b_j) \\\\ \\hat{y} &= \\sigma(v_1 a_1 + v_2 a_2 + b_o) \\end{aligned}',
          liveTex: `L_0 = ${fmt(snap.initialLoss, 4)} \\;\\;(${Math.round(snap.currentAccuracy * 100)}\\%\\text{ acc})`,
          note: 'A single straight line cannot separate XOR. Hidden units h₁ and h₂ combine two lines into a curved boundary over many epochs.',
        },
      ],
      intuition:
        'XOR outputs 1 only when the inputs differ. Notice Epoch 0 starts at 50% accuracy—no better than flipping a coin. Click Play (try Fast speed!) or + Epoch to watch gradients travel through the hidden layer.',
    };
  }

  if (snap.phase === 'epoch_end' || snap.phase === 'complete') {
    const last = snap.epochHistory[snap.epochHistory.length - 1]!;
    const prev = last.previousLoss ?? snap.initialLoss;
    const delta = last.loss - prev;
    const sign = delta <= 0 ? '' : '+';
    return {
      stepLabel: snap.phase === 'complete' ? `Finished ${snap.totalEpochs} epochs` : `Epoch ${last.epoch} complete`,
      blocks: [
        {
          tone: 'update',
          title: 'Epoch Average MSE (XOR)',
          formulaTex: 'L_{\\text{epoch}} = \\frac{1}{4} \\sum_{i=1}^{4} (\\hat{y}_i - y_i)^2',
          liveTex: `L_{${last.epoch}} = ${fmt(last.loss, 4)} \\quad (\\Delta L = ${sign}${fmt(delta, 4)})`,
          note: `Accuracy: ${Math.round(last.accuracy * 100)}% after ${snap.totalIterations} total weight updates.`,
        },
        {
          tone: 'neutral',
          title: 'Output Layer Weights',
          formulaTex: 'v_1,\\; v_2,\\; b_o',
          liveTex: `v_1=${fmt(p.v1)},\\; v_2=${fmt(p.v2)},\\; b_o=${fmt(p.bOut)}`,
        },
      ],
      intuition: `XOR takes dozens of epochs to bend both hidden units into complementary detectors. Right now accuracy is ${Math.round(last.accuracy * 100)}% and loss is ${fmt(last.loss, 4)}.`,
    };
  }

  if (snap.phase === 'update' && upd) {
    const bp = upd.paramsBefore as MlpParams;
    const ap = upd.paramsAfter as MlpParams;
    const g = upd.meanGrads as {
      mode: 'mlp';
      v1: number;
      v2: number;
      bOut: number;
      w11: number;
      w12: number;
      b1: number;
    };
    return {
      stepLabel: `Epoch ${upd.epoch} · Batch ${upd.batchIndex + 1} update`,
      blocks: [
        {
          tone: 'update',
          title: 'Output Layer Update (All 9 Params Updated)',
          formulaTex: '\\theta \\leftarrow \\theta - \\eta\\,\\bar{g}_\\theta',
          liveTex: `\\begin{aligned} v_1 &\\leftarrow ${fmt(bp.v1)} - ${fmt(upd.learningRate, 1)}\\cdot${fmtParen(g.v1)} = ${fmt(ap.v1)} \\\\ v_2 &\\leftarrow ${fmt(bp.v2)} - ${fmt(upd.learningRate, 1)}\\cdot${fmtParen(g.v2)} = ${fmt(ap.v2)} \\\\ b_o &\\leftarrow ${fmt(bp.bOut)} - ${fmt(upd.learningRate, 1)}\\cdot${fmtParen(g.bOut)} = ${fmt(ap.bOut)} \\end{aligned}`,
          note: `Hidden layer updated simultaneously (e.g. w₁₁: ${fmt(bp.w11)} → ${fmt(ap.w11)}). Batch MSE: ${fmt(upd.batchLoss, 4)}.`,
        },
      ],
      intuition: `After averaging gradients over ${upd.batchSize} ${upd.batchSize === 1 ? 'sample' : 'samples'}, every single weight and bias across both layers shifts simultaneously by −η · ḡ.`,
    };
  }

  if (!trace || trace.forward.mode !== 'mlp' || trace.backward.mode !== 'mlp') {
    return { stepLabel: 'Ready', blocks: [], intuition: '' };
  }

  const f = trace.forward;
  const b = trace.backward;
  const s = trace.sample;
  const blocks: EqBlock[] = [
    {
      tone: 'forward',
      title: `1. Forward Pass (${s.label}: x₁=${s.x[0]}, x₂=${s.x[1]}, y=${s.y})`,
      formulaTex: '\\begin{aligned} a_j &= \\sigma(z_j^{(1)}) \\\\ \\hat{y} &= \\sigma(v_1 a_1 + v_2 a_2 + b_o) \\end{aligned}',
      liveTex: `\\begin{aligned} a_1 &= ${fmt(f.a1)},\\; a_2 = ${fmt(f.a2)} \\\\ \\hat{y} &= \\sigma(${fmt(f.zOut)}) = ${fmt(f.yHat)} \\end{aligned}`,
    },
  ];

  if (snap.phase === 'loss' || snap.phase === 'backward') {
    blocks.push({
      tone: 'loss',
      title: '2. Sample Loss (MSE)',
      formulaTex: 'L_i = (\\hat{y}_i - y_i)^2',
      liveTex: `L_{${s.id}} = (${fmt(f.yHat)} - ${s.y})^2 = ${fmt(trace.loss, 4)}`,
    });
  }

  if (snap.phase === 'backward') {
    blocks.push({
      tone: 'backward',
      title: '3. Chain Rule Backprop Through Hidden Layer',
      formulaTex: '\\begin{aligned} \\delta_o &= 2(\\hat{y}-y)\\hat{y}(1-\\hat{y}) \\\\ \\delta_j &= \\delta_o v_j a_j(1-a_j) \\end{aligned}',
      liveTex: `\\begin{aligned} \\delta_o &= ${fmt(b.deltaOut)},\\; \\delta_1 = ${fmt(b.delta1)},\\; \\delta_2 = ${fmt(b.delta2)} \\\\ g_{v_1} &= ${fmt(b.grads.v1)},\\; g_{v_2} = ${fmt(b.grads.v2)} \\end{aligned}`,
    });
  }

  return {
    stepLabel: `Epoch ${snap.epoch} · Batch ${trace.batchIndex + 1}/${snap.iterationsPerEpoch} · ${s.label}`,
    blocks,
    intuition:
      snap.phase === 'forward'
        ? `Both hidden neurons compute intermediate features (a₁=${fmt(f.a1)}, a₂=${fmt(f.a2)}), then the output neuron combines them to predict ${fmt(f.yHat)}.`
        : snap.phase === 'loss'
          ? `MSE measures how far the prediction (${fmt(f.yHat)}) landed from target ${s.y}.`
          : `Error δ_o flows backward from the output through weights v₁ and v₂ to tell hidden neurons h₁ and h₂ how to adjust.`,
  };
}

export function renderEquations(
  container: HTMLElement,
  stepLabelEl: HTMLElement,
  intuitionEl: HTMLElement,
  snap: TrainingSnapshot,
): void {
  const result =
    snap.config.mode === 'single' ? buildSingleBlocks(snap) : buildMlpBlocks(snap);

  stepLabelEl.textContent = result.stepLabel;
  container.innerHTML = result.blocks.map(renderBlock).join('');
  intuitionEl.textContent = result.intuition;
}
