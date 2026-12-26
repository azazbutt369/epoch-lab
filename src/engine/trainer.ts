import { getDatasetForMode } from './datasets';
import {
  accumulateGrads,
  applySgdUpdate,
  backwardPass,
  cloneGrads,
  cloneParams,
  createInitialParams,
  createRng,
  createZeroGrads,
  evaluateDataset,
  forwardPass,
  mseLoss,
  scaleGrads,
  shuffleIndices,
} from './math';
import type {
  BatchRecord,
  BatchUpdateTrace,
  Dataset,
  EpochRecord,
  ModelGrads,
  ModelParams,
  NetworkMode,
  Phase,
  QueueSlot,
  StepTrace,
  TrainingConfig,
  TrainingSnapshot,
} from './types';

export function defaultConfigForMode(mode: NetworkMode): TrainingConfig {
  if (mode === 'single') {
    return {
      mode: 'single',
      batchSize: 2,
      learningRate: 1.5,
      targetEpochs: 25,
      shuffle: true,
      seed: 42,
    };
  }
  return {
    mode: 'mlp',
    batchSize: 1,
    learningRate: 2.5,
    targetEpochs: 150,
    shuffle: false,
    seed: 7,
  };
}

export class EpochTrainer {
  private config: TrainingConfig;
  private dataset: Dataset;
  private rng: () => number;
  private params: ModelParams;
  private initialLoss: number;
  private phase: Phase;
  private epoch: number;
  private totalIterations: number;
  private currentOrder: number[];
  private shuffledLastEpoch: boolean;
  private cursor: number;
  private sampleLosses: Map<number, number>;
  private batchSampleIds: number[];
  private batchLossSum: number;
  private accumulatedGrads: ModelGrads;
  private accumulatedCount: number;
  private activeTrace: StepTrace | null;
  private lastUpdate: BatchUpdateTrace | null;
  private batchHistory: BatchRecord[];
  private epochHistory: EpochRecord[];

  constructor(initialConfig?: Partial<TrainingConfig>) {
    const mode = initialConfig?.mode ?? 'single';
    this.config = { ...defaultConfigForMode(mode), ...initialConfig };
    this.dataset = getDatasetForMode(this.config.mode);
    this.config.batchSize = clampBatchSize(this.config.batchSize, this.dataset.samples.length);
    this.rng = createRng(this.config.seed);
    this.params = createInitialParams(this.config.mode);
    this.initialLoss = evaluateDataset(this.params, this.dataset).loss;
    this.phase = 'idle';
    this.epoch = 0;
    this.totalIterations = 0;
    this.currentOrder = this.dataset.samples.map((_, i) => i);
    this.shuffledLastEpoch = false;
    this.cursor = 0;
    this.sampleLosses = new Map();
    this.batchSampleIds = [];
    this.batchLossSum = 0;
    this.accumulatedGrads = createZeroGrads(this.config.mode);
    this.accumulatedCount = 0;
    this.activeTrace = null;
    this.lastUpdate = null;
    this.batchHistory = [];
    this.epochHistory = [];
  }

  public getConfig(): TrainingConfig {
    return { ...this.config };
  }

  public reset(overrides?: Partial<TrainingConfig>): TrainingSnapshot {
    const nextMode = overrides?.mode ?? this.config.mode;
    const base = nextMode !== this.config.mode ? defaultConfigForMode(nextMode) : this.config;
    this.config = { ...base, ...overrides };
    this.dataset = getDatasetForMode(this.config.mode);
    this.config.batchSize = clampBatchSize(this.config.batchSize, this.dataset.samples.length);
    this.rng = createRng(this.config.seed);
    this.params = createInitialParams(this.config.mode);
    this.initialLoss = evaluateDataset(this.params, this.dataset).loss;
    this.phase = 'idle';
    this.epoch = 0;
    this.totalIterations = 0;
    this.currentOrder = this.dataset.samples.map((_, i) => i);
    this.shuffledLastEpoch = false;
    this.cursor = 0;
    this.sampleLosses = new Map();
    this.batchSampleIds = [];
    this.batchLossSum = 0;
    this.accumulatedGrads = createZeroGrads(this.config.mode);
    this.accumulatedCount = 0;
    this.activeTrace = null;
    this.lastUpdate = null;
    this.batchHistory = [];
    this.epochHistory = [];
    return this.getSnapshot();
  }

  /** Adjust learning rate or target epochs in place without discarding progress. */
  public updateLiveSettings(partial: { learningRate?: number; targetEpochs?: number; shuffle?: boolean }): TrainingSnapshot {
    if (partial.learningRate !== undefined) {
      this.config.learningRate = Math.max(0.05, Math.min(5.0, partial.learningRate));
    }
    if (partial.targetEpochs !== undefined) {
      this.config.targetEpochs = Math.max(Math.max(1, this.epoch), Math.min(400, Math.round(partial.targetEpochs)));
      if (this.phase === 'complete' && this.epoch < this.config.targetEpochs) {
        this.phase = 'epoch_end';
      }
    }
    if (partial.shuffle !== undefined) {
      this.config.shuffle = partial.shuffle;
    }
    return this.getSnapshot();
  }

  /**
   * Advances by a single pedagogical micro-phase:
   * idle/epoch_end -> forward -> loss -> backward -> (next sample forward | update) -> (next batch forward | epoch_end | complete)
   */
  public stepPhase(): TrainingSnapshot {
    if (this.phase === 'complete') {
      return this.getSnapshot();
    }

    if (this.phase === 'idle' || this.phase === 'epoch_end') {
      if (this.epoch >= this.config.targetEpochs) {
        this.phase = 'complete';
        return this.getSnapshot();
      }
      this.startNextEpoch();
      this.prepareSampleForward();
      this.phase = 'forward';
      return this.getSnapshot();
    }

    if (this.phase === 'forward') {
      this.phase = 'loss';
      return this.getSnapshot();
    }

    if (this.phase === 'loss') {
      this.recordActiveSampleLoss();
      this.accumulateActiveGradient();
      this.phase = 'backward';
      return this.getSnapshot();
    }

    if (this.phase === 'backward') {
      if (this.isBatchCompleteAfterCurrentSample()) {
        this.applyBatchUpdate();
        this.phase = 'update';
      } else {
        this.cursor += 1;
        this.prepareSampleForward();
        this.phase = 'forward';
      }
      return this.getSnapshot();
    }

    if (this.phase === 'update') {
      this.cursor += 1;
      if (this.cursor >= this.dataset.samples.length) {
        this.finalizeEpoch();
        this.phase = this.epoch >= this.config.targetEpochs ? 'complete' : 'epoch_end';
      } else {
        this.prepareSampleForward();
        this.phase = 'forward';
      }
      return this.getSnapshot();
    }

    return this.getSnapshot();
  }

  /** Processes one full sample (stops at backward when mid-batch, or update when batch completes). */
  public stepSample(): TrainingSnapshot {
    if (this.phase === 'complete') return this.getSnapshot();
    if (this.phase === 'idle' || this.phase === 'epoch_end' || this.phase === 'update' || this.phase === 'backward') {
      this.stepPhase();
    }
    if (this.phase === 'forward') this.stepPhase();
    if (this.phase === 'loss') this.stepPhase();
    if (this.phase === 'backward' && this.isBatchCompleteAfterCurrentSample()) {
      this.stepPhase();
    }
    return this.getSnapshot();
  }

  /** Advances through the remaining samples of the current batch and applies the weight update. */
  public stepBatch(): TrainingSnapshot {
    let snap = this.getSnapshot();
    if (snap.phase === 'complete') return snap;
    if (snap.phase === 'update') {
      snap = this.stepPhase();
      if (snap.phase === 'epoch_end' || snap.phase === 'complete') {
        return snap;
      }
    }
    let guard = 0;
    const maxSteps = this.dataset.samples.length * 6;
    while (guard < maxSteps) {
      guard += 1;
      snap = this.stepPhase();
      if (snap.phase === 'update' || snap.phase === 'epoch_end' || snap.phase === 'complete') {
        break;
      }
    }
    return snap;
  }

  /** Advances to the end of the current epoch (or runs 1 complete new epoch if already at epoch_end/idle). */
  public stepEpoch(): TrainingSnapshot {
    let snap = this.getSnapshot();
    if (snap.phase === 'complete') return snap;
    const startingEpoch = snap.epoch;
    let guard = 0;
    const maxSteps = this.dataset.samples.length * 8 + 16;
    while (guard < maxSteps) {
      guard += 1;
      snap = this.stepPhase();
      if (
        (snap.phase === 'epoch_end' || snap.phase === 'complete') &&
        snap.epoch > startingEpoch
      ) {
        break;
      }
    }
    return snap;
  }

  private startNextEpoch(): void {
    this.epoch += 1;
    const baseOrder = this.dataset.samples.map((_, i) => i);
    if (this.config.shuffle && (this.epoch > 1 || this.config.batchSize < this.dataset.samples.length)) {
      const candidate = shuffleIndices(baseOrder, this.rng);
      // Avoid a no-op shuffle visually on small datasets when another permutation exists.
      if (
        candidate.length > 1 &&
        candidate.every((v, idx) => v === this.currentOrder[idx])
      ) {
        this.currentOrder = shuffleIndices(candidate, this.rng);
      } else {
        this.currentOrder = candidate;
      }
      this.shuffledLastEpoch = true;
    } else {
      this.currentOrder = baseOrder;
      this.shuffledLastEpoch = false;
    }
    this.cursor = 0;
    this.sampleLosses = new Map();
    this.batchSampleIds = [];
    this.batchLossSum = 0;
    this.accumulatedGrads = createZeroGrads(this.config.mode);
    this.accumulatedCount = 0;
    this.activeTrace = null;
    this.lastUpdate = null;
  }

  private prepareSampleForward(): void {
    const sampleIdx = this.currentOrder[this.cursor]!;
    const sample = this.dataset.samples[sampleIdx]!;
    const paramsBefore = cloneParams(this.params);
    const forward = forwardPass(paramsBefore, sample.x);
    const loss = mseLoss(forward.yHat, sample.y);
    const backward = backwardPass(paramsBefore, sample, forward);
    const batchIndex = Math.floor(this.cursor / this.config.batchSize);
    const indexInBatch = this.cursor % this.config.batchSize;

    this.activeTrace = {
      sample,
      orderIndex: this.cursor,
      batchIndex,
      indexInBatch,
      paramsBefore,
      forward,
      loss,
      backward,
    };
  }

  private recordActiveSampleLoss(): void {
    if (!this.activeTrace) return;
    if (!this.sampleLosses.has(this.activeTrace.sample.id)) {
      this.sampleLosses.set(this.activeTrace.sample.id, this.activeTrace.loss);
      this.batchSampleIds.push(this.activeTrace.sample.id);
      this.batchLossSum += this.activeTrace.loss;
    }
  }

  private accumulateActiveGradient(): void {
    if (!this.activeTrace) return;
    this.recordActiveSampleLoss();
    this.accumulatedGrads = accumulateGrads(this.accumulatedGrads, this.activeTrace.backward.grads);
    this.accumulatedCount += 1;
  }

  private isBatchCompleteAfterCurrentSample(): boolean {
    const isLastInBatch = (this.cursor + 1) % this.config.batchSize === 0;
    const isLastInEpoch = this.cursor + 1 >= this.dataset.samples.length;
    return isLastInBatch || isLastInEpoch;
  }

  private applyBatchUpdate(): void {
    const batchSize = this.accumulatedCount;
    const meanGrads = scaleGrads(this.accumulatedGrads, batchSize);
    const paramsBefore = cloneParams(this.params);
    const paramsAfter = applySgdUpdate(paramsBefore, meanGrads, this.config.learningRate);
    const batchLoss = batchSize > 0 ? this.batchLossSum / batchSize : 0;
    const batchIndex = Math.floor(this.cursor / this.config.batchSize);

    this.totalIterations += 1;
    this.params = paramsAfter;
    this.lastUpdate = {
      epoch: this.epoch,
      batchIndex,
      batchSampleIds: [...this.batchSampleIds],
      batchSize,
      batchLoss,
      paramsBefore,
      meanGrads,
      paramsAfter,
      learningRate: this.config.learningRate,
    };
    this.batchHistory.push({
      epoch: this.epoch,
      globalIteration: this.totalIterations,
      batchIndex,
      loss: batchLoss,
    });

    this.batchSampleIds = [];
    this.batchLossSum = 0;
    this.accumulatedGrads = createZeroGrads(this.config.mode);
    this.accumulatedCount = 0;
  }

  private finalizeEpoch(): void {
    const evalResult = evaluateDataset(this.params, this.dataset);
    const prev = this.epochHistory[this.epochHistory.length - 1] ?? null;
    this.epochHistory.push({
      epoch: this.epoch,
      loss: evalResult.loss,
      previousLoss: prev ? prev.loss : this.initialLoss,
      accuracy: evalResult.accuracy,
      paramsSnapshot: cloneParams(this.params),
    });
  }

  public getSnapshot(): TrainingSnapshot {
    const n = this.dataset.samples.length;
    const iterationsPerEpoch = Math.ceil(n / this.config.batchSize);
    const evalNow = evaluateDataset(this.params, this.dataset);

    const queue: QueueSlot[] = this.currentOrder.map((sampleIdx, orderIndex) => {
      const sample = this.dataset.samples[sampleIdx]!;
      const batchIndex = Math.floor(orderIndex / this.config.batchSize);
      const isEpochDone = this.phase === 'epoch_end' || this.phase === 'complete';
      let state: QueueSlot['state'] = 'queued';
      if (this.phase === 'idle') {
        state = 'queued';
      } else if (isEpochDone) {
        state = 'done';
      } else if (orderIndex < this.cursor) {
        const currentBatchIdx = Math.floor(this.cursor / this.config.batchSize);
        if (batchIndex < currentBatchIdx || (batchIndex === currentBatchIdx && this.phase === 'update')) {
          state = 'done';
        } else {
          state = 'accumulated';
        }
      } else if (orderIndex === this.cursor) {
        if (this.phase === 'update') {
          state = 'done';
        } else if (this.phase === 'backward') {
          state = 'accumulated';
        } else {
          state = 'active';
        }
      }

      const showLoss = this.sampleLosses.has(sample.id) &&
        !(this.phase === 'forward' && orderIndex === this.cursor);

      return {
        orderIndex,
        batchIndex,
        sample,
        state,
        sampleLoss: showLoss ? (this.sampleLosses.get(sample.id) ?? null) : null,
      };
    });

    const isEpochDone = this.phase === 'epoch_end' || this.phase === 'complete';
    const sampleNumber =
      this.phase === 'idle' ? 0 : isEpochDone ? n : Math.min(n, this.cursor + 1);
    const batchNumber =
      this.phase === 'idle'
        ? 0
        : isEpochDone
          ? iterationsPerEpoch
          : Math.min(iterationsPerEpoch, Math.floor(this.cursor / this.config.batchSize) + 1);

    const runningBatchLoss =
      this.batchSampleIds.length > 0
        ? this.batchLossSum / this.batchSampleIds.length
        : this.lastUpdate && this.phase === 'update'
          ? this.lastUpdate.batchLoss
          : null;

    return {
      config: { ...this.config },
      dataset: this.dataset,
      phase: this.phase,
      epoch: this.epoch,
      totalEpochs: this.config.targetEpochs,
      totalIterations: this.totalIterations,
      iterationsPerEpoch,
      batchNumber,
      sampleNumber,
      params: cloneParams(this.params),
      currentOrder: [...this.currentOrder],
      shuffledLastEpoch: this.shuffledLastEpoch,
      queue,
      activeTrace: this.activeTrace,
      accumulatedGrads: cloneGrads(this.accumulatedGrads),
      accumulatedCount: this.accumulatedCount,
      runningBatchLoss,
      lastUpdate: this.lastUpdate,
      batchHistory: [...this.batchHistory],
      epochHistory: [...this.epochHistory],
      initialLoss: this.initialLoss,
      currentDatasetLoss: evalNow.loss,
      currentAccuracy: evalNow.accuracy,
      isComplete: this.phase === 'complete',
    };
  }
}

function clampBatchSize(batchSize: number, maxN: number): number {
  const rounded = Math.round(batchSize);
  return Math.max(1, Math.min(maxN, rounded));
}
