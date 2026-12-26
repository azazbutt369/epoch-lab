import { describe, expect, it } from 'vitest';
import { PASS_EXAM_DATASET, XOR_DATASET } from '../../src/engine/datasets';
import {
  backwardMlp,
  backwardSingle,
  createInitialParams,
  evaluateDataset,
  forwardMlp,
  forwardSingle,
  mseLoss,
  sigmoid,
} from '../../src/engine/math';
import { EpochTrainer } from '../../src/engine/trainer';
import type { MlpParams, SingleParams } from '../../src/engine/types';

const EPS = 1e-6;

function numericLossSingle(params: SingleParams, x: readonly [number, number], y: number): number {
  return mseLoss(forwardSingle(params, x).yHat, y);
}

function numericLossMlp(params: MlpParams, x: readonly [number, number], y: number): number {
  return mseLoss(forwardMlp(params, x).yHat, y);
}

describe('ANN Math Primitives', () => {
  it('computes sigmoid accurately including extreme inputs', () => {
    expect(sigmoid(0)).toBeCloseTo(0.5, 10);
    expect(sigmoid(100)).toBeCloseTo(1, 10);
    expect(sigmoid(-100)).toBeCloseTo(0, 10);
    expect(sigmoid(2)).toBeCloseTo(1 / (1 + Math.exp(-2)), 10);
    expect(sigmoid(-2)).toBeCloseTo(1 / (1 + Math.exp(2)), 10);
  });

  it('matches hand-computed single neuron forward, MSE loss, and gradients', () => {
    const params: SingleParams = { mode: 'single', w1: 0.4, w2: -0.2, b: 0.1 };
    const x: readonly [number, number] = [1.0, 0.5];
    const y = 1;

    const fwd = forwardSingle(params, x);
    // z = 0.4*1.0 + (-0.2)*0.5 + 0.1 = 0.4
    expect(fwd.z).toBeCloseTo(0.4, 10);
    const expectedYHat = 1 / (1 + Math.exp(-0.4));
    expect(fwd.yHat).toBeCloseTo(expectedYHat, 10);

    const loss = mseLoss(fwd.yHat, y);
    expect(loss).toBeCloseTo((expectedYHat - 1) ** 2, 10);

    const bwd = backwardSingle(x, y, fwd);
    const expectedDelta = 2 * (expectedYHat - 1) * expectedYHat * (1 - expectedYHat);
    expect(bwd.delta).toBeCloseTo(expectedDelta, 10);
    expect(bwd.grads.w1).toBeCloseTo(expectedDelta * 1.0, 10);
    expect(bwd.grads.w2).toBeCloseTo(expectedDelta * 0.5, 10);
    expect(bwd.grads.b).toBeCloseTo(expectedDelta, 10);
  });

  it('passes central finite-difference gradient check for Single Neuron', () => {
    const params = createInitialParams('single') as SingleParams;
    const keys: readonly ('w1' | 'w2' | 'b')[] = ['w1', 'w2', 'b'];

    for (const sample of PASS_EXAM_DATASET.samples) {
      const fwd = forwardSingle(params, sample.x);
      const bwd = backwardSingle(sample.x, sample.y, fwd);
      for (const key of keys) {
        const plus: SingleParams = { ...params, [key]: params[key] + EPS };
        const minus: SingleParams = { ...params, [key]: params[key] - EPS };
        const numGrad =
          (numericLossSingle(plus, sample.x, sample.y) -
            numericLossSingle(minus, sample.x, sample.y)) /
          (2 * EPS);
        expect(Math.abs(bwd.grads[key] - numGrad)).toBeLessThan(1e-7);
      }
    }
  });

  it('passes central finite-difference gradient check for 2-2-1 MLP (XOR)', () => {
    const params = createInitialParams('mlp') as MlpParams;
    const keys: readonly (
      | 'w11'
      | 'w12'
      | 'b1'
      | 'w21'
      | 'w22'
      | 'b2'
      | 'v1'
      | 'v2'
      | 'bOut'
    )[] = ['w11', 'w12', 'b1', 'w21', 'w22', 'b2', 'v1', 'v2', 'bOut'];

    for (const sample of XOR_DATASET.samples) {
      const fwd = forwardMlp(params, sample.x);
      const bwd = backwardMlp(params, sample.x, sample.y, fwd);
      for (const key of keys) {
        const plus: MlpParams = { ...params, [key]: params[key] + EPS };
        const minus: MlpParams = { ...params, [key]: params[key] - EPS };
        const numGrad =
          (numericLossMlp(plus, sample.x, sample.y) -
            numericLossMlp(minus, sample.x, sample.y)) /
          (2 * EPS);
        expect(Math.abs(bwd.grads[key] - numGrad)).toBeLessThan(1e-6);
      }
    }
  });
});

describe('EpochTrainer Invariants', () => {
  it('visits every sample exactly once per epoch and obeys iterations = ceil(N / B)', () => {
    const batchSizes = [1, 2, 3, 4, 6];
    for (const batchSize of batchSizes) {
      const trainer = new EpochTrainer({
        mode: 'single',
        batchSize,
        shuffle: true,
        targetEpochs: 5,
      });
      const expectedIterations = Math.ceil(PASS_EXAM_DATASET.samples.length / batchSize);
      const seenSampleIds = new Set<number>();

      let snap = trainer.getSnapshot();
      expect(snap.iterationsPerEpoch).toBe(expectedIterations);

      while (snap.epoch <= 1 && snap.phase !== 'epoch_end' && snap.phase !== 'complete') {
        snap = trainer.stepPhase();
        if (snap.phase === 'forward' && snap.activeTrace) {
          seenSampleIds.add(snap.activeTrace.sample.id);
        }
      }

      expect(snap.epoch).toBe(1);
      expect(seenSampleIds.size).toBe(PASS_EXAM_DATASET.samples.length);
      expect(snap.totalIterations).toBe(expectedIterations);
      expect(snap.batchHistory).toHaveLength(expectedIterations);
      expect(snap.epochHistory).toHaveLength(1);
    }
  });

  it('produces identical full-batch updates regardless of shuffle order', () => {
    const ordered = new EpochTrainer({
      mode: 'single',
      batchSize: 6,
      shuffle: false,
      targetEpochs: 4,
    });
    const shuffled = new EpochTrainer({
      mode: 'single',
      batchSize: 6,
      shuffle: true,
      seed: 999,
      targetEpochs: 4,
    });

    const s1 = ordered.stepEpoch();
    const s2 = shuffled.stepEpoch();
    expect(s1.params.mode).toBe('single');
    expect(s2.params.mode).toBe('single');
    if (s1.params.mode === 'single' && s2.params.mode === 'single') {
      expect(s1.params.w1).toBeCloseTo(s2.params.w1, 10);
      expect(s1.params.w2).toBeCloseTo(s2.params.w2, 10);
      expect(s1.params.b).toBeCloseTo(s2.params.b, 10);
    }
  });

  it('converges cleanly on Pass Exam within 25 epochs', () => {
    const trainer = new EpochTrainer({
      mode: 'single',
      batchSize: 2,
      learningRate: 2.0,
      targetEpochs: 25,
      shuffle: true,
    });
    const startLoss = trainer.getSnapshot().initialLoss;
    let snap = trainer.getSnapshot();
    for (let i = 0; i < 25; i += 1) {
      snap = trainer.stepEpoch();
    }
    expect(snap.phase).toBe('complete');
    expect(snap.currentDatasetLoss).toBeLessThan(startLoss);
    expect(snap.currentDatasetLoss).toBeLessThan(0.12);
    expect(snap.currentAccuracy).toBe(1);
  });

  it('converges cleanly on XOR MLP from an initially imperfect state', () => {
    const trainer = new EpochTrainer({
      mode: 'mlp',
      batchSize: 1,
      learningRate: 2.5,
      targetEpochs: 150,
      shuffle: false,
    });
    const initEval = evaluateDataset(createInitialParams('mlp'), XOR_DATASET);
    expect(initEval.accuracy).toBe(0.5);
    expect(initEval.loss).toBeGreaterThan(0.25);

    let snap = trainer.getSnapshot();
    for (let i = 0; i < 150; i += 1) {
      snap = trainer.stepEpoch();
    }
    expect(snap.currentDatasetLoss).toBeLessThan(0.01);
    expect(snap.currentAccuracy).toBe(1);
  });

  it('is strictly deterministic across resets', () => {
    const trainer = new EpochTrainer({ mode: 'single', batchSize: 2, seed: 42, shuffle: true });
    trainer.stepEpoch();
    const run1 = trainer.stepEpoch();
    trainer.reset();
    const fresh = trainer.getSnapshot();
    expect(fresh.epoch).toBe(0);
    expect(fresh.totalIterations).toBe(0);
    expect(fresh.phase).toBe('idle');
    expect(fresh.currentDatasetLoss).toBeCloseTo(fresh.initialLoss, 10);

    trainer.stepEpoch();
    const run2 = trainer.stepEpoch();
    expect(run2.params).toEqual(run1.params);
    expect(run2.currentOrder).toEqual(run1.currentOrder);
  });

  it('handles stepSample cleanly including non-divisible batch sizes', () => {
    const trainer = new EpochTrainer({ mode: 'single', batchSize: 4, shuffle: false, targetEpochs: 2 });
    const s1 = trainer.stepSample();
    expect(s1.phase).toBe('backward');
    expect(s1.accumulatedCount).toBe(1);

    trainer.stepSample();
    trainer.stepSample();
    const s4 = trainer.stepSample();
    expect(s4.phase).toBe('update');
    expect(s4.lastUpdate?.batchSize).toBe(4);
    expect(s4.totalIterations).toBe(1);

    trainer.stepSample();
    const s6 = trainer.stepSample();
    expect(s6.phase).toBe('update');
    expect(s6.lastUpdate?.batchSize).toBe(2);
    expect(s6.totalIterations).toBe(2);

    const end = trainer.stepPhase();
    expect(end.phase).toBe('epoch_end');
    expect(end.epoch).toBe(1);
    expect(end.epochHistory).toHaveLength(1);
  });
});
