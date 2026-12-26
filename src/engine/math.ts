import type {
  BackwardCache,
  Dataset,
  ForwardCache,
  MlpBackward,
  MlpForward,
  MlpGrads,
  MlpParams,
  ModelGrads,
  ModelParams,
  NetworkMode,
  Sample,
  SingleBackward,
  SingleForward,
  SingleGrads,
  SingleParams,
} from './types';

/** Deterministic PRNG (Mulberry32) so training traces are reproducible. */
export function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffleIndices(indices: readonly number[], rng: () => number): number[] {
  const result = [...indices];
  for (let i = result.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    const current = result[i]!;
    result[i] = result[j]!;
    result[j] = current;
  }
  return result;
}

export function sigmoid(z: number): number {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

export function mseLoss(yHat: number, y: number): number {
  const diff = yHat - y;
  return diff * diff;
}

export function createInitialParams(mode: NetworkMode): ModelParams {
  if (mode === 'single') {
    // Intentionally tilted the wrong way at Epoch 0 so beginners clearly watch
    // the decision line rotate across epochs to separate Fail vs Pass.
    return {
      mode: 'single',
      w1: -0.6,
      w2: 0.4,
      b: -0.1,
    };
  }
  // Honest small-magnitude starting weights: starts at 50% accuracy (MSE ~0.348)
  // so beginners clearly watch hidden units bend the XOR boundary over epochs.
  return {
    mode: 'mlp',
    w11: 1.0,
    w12: 0.8,
    b1: -0.2,
    w21: 1.3,
    w22: 1.1,
    b2: -0.1,
    v1: 0.4,
    v2: 1.1,
    bOut: 0.5,
  };
}

export function cloneParams(params: ModelParams): ModelParams {
  if (params.mode === 'single') {
    return { ...params };
  }
  return { ...params };
}

export function createZeroGrads(mode: NetworkMode): ModelGrads {
  if (mode === 'single') {
    return { mode: 'single', w1: 0, w2: 0, b: 0 };
  }
  return {
    mode: 'mlp',
    w11: 0,
    w12: 0,
    b1: 0,
    w21: 0,
    w22: 0,
    b2: 0,
    v1: 0,
    v2: 0,
    bOut: 0,
  };
}

export function cloneGrads(grads: ModelGrads): ModelGrads {
  if (grads.mode === 'single') {
    return { ...grads };
  }
  return { ...grads };
}

export function forwardSingle(params: SingleParams, x: readonly [number, number]): SingleForward {
  const z = params.w1 * x[0] + params.w2 * x[1] + params.b;
  const yHat = sigmoid(z);
  return { mode: 'single', z, yHat };
}

export function forwardMlp(params: MlpParams, x: readonly [number, number]): MlpForward {
  const z1 = params.w11 * x[0] + params.w12 * x[1] + params.b1;
  const a1 = sigmoid(z1);
  const z2 = params.w21 * x[0] + params.w22 * x[1] + params.b2;
  const a2 = sigmoid(z2);
  const zOut = params.v1 * a1 + params.v2 * a2 + params.bOut;
  const yHat = sigmoid(zOut);
  return { mode: 'mlp', z1, a1, z2, a2, zOut, yHat };
}

export function forwardPass(params: ModelParams, x: readonly [number, number]): ForwardCache {
  if (params.mode === 'single') {
    return forwardSingle(params, x);
  }
  return forwardMlp(params, x);
}

export function backwardSingle(
  x: readonly [number, number],
  y: number,
  forward: SingleForward,
): SingleBackward {
  const dLossDyHat = 2 * (forward.yHat - y);
  const dSig = forward.yHat * (1 - forward.yHat);
  const delta = dLossDyHat * dSig;
  const grads: SingleGrads = {
    mode: 'single',
    w1: delta * x[0],
    w2: delta * x[1],
    b: delta,
  };
  return { mode: 'single', dLossDyHat, delta, grads };
}

export function backwardMlp(
  params: MlpParams,
  x: readonly [number, number],
  y: number,
  forward: MlpForward,
): MlpBackward {
  const dLossDyHat = 2 * (forward.yHat - y);
  const deltaOut = dLossDyHat * forward.yHat * (1 - forward.yHat);

  const delta1 = deltaOut * params.v1 * forward.a1 * (1 - forward.a1);
  const delta2 = deltaOut * params.v2 * forward.a2 * (1 - forward.a2);

  const grads: MlpGrads = {
    mode: 'mlp',
    w11: delta1 * x[0],
    w12: delta1 * x[1],
    b1: delta1,
    w21: delta2 * x[0],
    w22: delta2 * x[1],
    b2: delta2,
    v1: deltaOut * forward.a1,
    v2: deltaOut * forward.a2,
    bOut: deltaOut,
  };
  return { mode: 'mlp', dLossDyHat, deltaOut, delta1, delta2, grads };
}

export function backwardPass(
  params: ModelParams,
  sample: Sample,
  forward: ForwardCache,
): BackwardCache {
  if (params.mode === 'single' && forward.mode === 'single') {
    return backwardSingle(sample.x, sample.y, forward);
  }
  if (params.mode === 'mlp' && forward.mode === 'mlp') {
    return backwardMlp(params, sample.x, sample.y, forward);
  }
  throw new Error(`Mismatched mode between params (${params.mode}) and forward (${forward.mode})`);
}

export function accumulateGrads(acc: ModelGrads, add: ModelGrads): ModelGrads {
  if (acc.mode === 'single' && add.mode === 'single') {
    return {
      mode: 'single',
      w1: acc.w1 + add.w1,
      w2: acc.w2 + add.w2,
      b: acc.b + add.b,
    };
  }
  if (acc.mode === 'mlp' && add.mode === 'mlp') {
    return {
      mode: 'mlp',
      w11: acc.w11 + add.w11,
      w12: acc.w12 + add.w12,
      b1: acc.b1 + add.b1,
      w21: acc.w21 + add.w21,
      w22: acc.w22 + add.w22,
      b2: acc.b2 + add.b2,
      v1: acc.v1 + add.v1,
      v2: acc.v2 + add.v2,
      bOut: acc.bOut + add.bOut,
    };
  }
  throw new Error('Cannot accumulate gradients of different modes');
}

export function scaleGrads(grads: ModelGrads, divisor: number): ModelGrads {
  const safeDiv = divisor > 0 ? divisor : 1;
  if (grads.mode === 'single') {
    return {
      mode: 'single',
      w1: grads.w1 / safeDiv,
      w2: grads.w2 / safeDiv,
      b: grads.b / safeDiv,
    };
  }
  return {
    mode: 'mlp',
    w11: grads.w11 / safeDiv,
    w12: grads.w12 / safeDiv,
    b1: grads.b1 / safeDiv,
    w21: grads.w21 / safeDiv,
    w22: grads.w22 / safeDiv,
    b2: grads.b2 / safeDiv,
    v1: grads.v1 / safeDiv,
    v2: grads.v2 / safeDiv,
    bOut: grads.bOut / safeDiv,
  };
}

export function applySgdUpdate(
  params: ModelParams,
  meanGrads: ModelGrads,
  learningRate: number,
): ModelParams {
  if (params.mode === 'single' && meanGrads.mode === 'single') {
    return {
      mode: 'single',
      w1: params.w1 - learningRate * meanGrads.w1,
      w2: params.w2 - learningRate * meanGrads.w2,
      b: params.b - learningRate * meanGrads.b,
    };
  }
  if (params.mode === 'mlp' && meanGrads.mode === 'mlp') {
    return {
      mode: 'mlp',
      w11: params.w11 - learningRate * meanGrads.w11,
      w12: params.w12 - learningRate * meanGrads.w12,
      b1: params.b1 - learningRate * meanGrads.b1,
      w21: params.w21 - learningRate * meanGrads.w21,
      w22: params.w22 - learningRate * meanGrads.w22,
      b2: params.b2 - learningRate * meanGrads.b2,
      v1: params.v1 - learningRate * meanGrads.v1,
      v2: params.v2 - learningRate * meanGrads.v2,
      bOut: params.bOut - learningRate * meanGrads.bOut,
    };
  }
  throw new Error('Cannot apply gradients of different modes');
}

export function evaluateDataset(
  params: ModelParams,
  dataset: Dataset,
): { loss: number; accuracy: number } {
  let sumLoss = 0;
  let correct = 0;
  for (const sample of dataset.samples) {
    const out = forwardPass(params, sample.x);
    sumLoss += mseLoss(out.yHat, sample.y);
    const pred = out.yHat >= 0.5 ? 1 : 0;
    if (pred === sample.y) correct += 1;
  }
  const n = dataset.samples.length;
  return {
    loss: sumLoss / n,
    accuracy: correct / n,
  };
}

export function predictProbability(params: ModelParams, x1: number, x2: number): number {
  return forwardPass(params, [x1, x2]).yHat;
}
