export type NetworkMode = 'single' | 'mlp';

export type Phase =
  | 'idle'
  | 'forward'
  | 'loss'
  | 'backward'
  | 'update'
  | 'epoch_end'
  | 'complete';

export type PlaybackSpeed = 'slow' | 'normal' | 'fast';

export interface Sample {
  readonly id: number;
  readonly label: string;
  /** Normalized feature inputs in [0, 1]. */
  readonly x: readonly [number, number];
  /** Human-readable display values for beginners (e.g. "7h study", "8h sleep"). */
  readonly display: readonly [string, string];
  /** Target output in {0, 1}. */
  readonly y: 0 | 1;
  readonly outcomeLabel: string;
}

export interface Dataset {
  readonly id: 'pass-exam' | 'xor';
  readonly name: string;
  readonly xLabels: readonly [string, string];
  readonly xAxisRanges: readonly [readonly [number, number], readonly [number, number]];
  readonly samples: readonly Sample[];
  readonly positiveLabel: string;
  readonly negativeLabel: string;
}

export interface SingleParams {
  readonly mode: 'single';
  w1: number;
  w2: number;
  b: number;
}

export interface MlpParams {
  readonly mode: 'mlp';
  /** Hidden unit 1 weights [w11, w12] and bias b1. */
  w11: number;
  w12: number;
  b1: number;
  /** Hidden unit 2 weights [w21, w22] and bias b2. */
  w21: number;
  w22: number;
  b2: number;
  /** Output weights [v1, v2] and bias bOut. */
  v1: number;
  v2: number;
  bOut: number;
}

export type ModelParams = SingleParams | MlpParams;

export interface SingleGrads {
  readonly mode: 'single';
  w1: number;
  w2: number;
  b: number;
}

export interface MlpGrads {
  readonly mode: 'mlp';
  w11: number;
  w12: number;
  b1: number;
  w21: number;
  w22: number;
  b2: number;
  v1: number;
  v2: number;
  bOut: number;
}

export type ModelGrads = SingleGrads | MlpGrads;

export interface SingleForward {
  readonly mode: 'single';
  readonly z: number;
  readonly yHat: number;
}

export interface MlpForward {
  readonly mode: 'mlp';
  readonly z1: number;
  readonly a1: number;
  readonly z2: number;
  readonly a2: number;
  readonly zOut: number;
  readonly yHat: number;
}

export type ForwardCache = SingleForward | MlpForward;

export interface SingleBackward {
  readonly mode: 'single';
  readonly dLossDyHat: number;
  readonly delta: number;
  readonly grads: SingleGrads;
}

export interface MlpBackward {
  readonly mode: 'mlp';
  readonly dLossDyHat: number;
  readonly deltaOut: number;
  readonly delta1: number;
  readonly delta2: number;
  readonly grads: MlpGrads;
}

export type BackwardCache = SingleBackward | MlpBackward;

export interface StepTrace {
  readonly sample: Sample;
  readonly orderIndex: number;
  readonly batchIndex: number;
  readonly indexInBatch: number;
  readonly paramsBefore: ModelParams;
  readonly forward: ForwardCache;
  readonly loss: number;
  readonly backward: BackwardCache;
}

export interface BatchUpdateTrace {
  readonly epoch: number;
  readonly batchIndex: number;
  readonly batchSampleIds: readonly number[];
  readonly batchSize: number;
  readonly batchLoss: number;
  readonly paramsBefore: ModelParams;
  readonly meanGrads: ModelGrads;
  readonly paramsAfter: ModelParams;
  readonly learningRate: number;
}

export interface BatchRecord {
  readonly epoch: number;
  readonly globalIteration: number;
  readonly batchIndex: number;
  readonly loss: number;
}

export interface EpochRecord {
  readonly epoch: number;
  readonly loss: number;
  readonly previousLoss: number | null;
  readonly accuracy: number;
  readonly paramsSnapshot: ModelParams;
}

export interface TrainingConfig {
  mode: NetworkMode;
  batchSize: number;
  learningRate: number;
  targetEpochs: number;
  shuffle: boolean;
  seed: number;
}

export type SampleQueueState =
  | 'queued'
  | 'active'
  | 'accumulated'
  | 'done';

export interface QueueSlot {
  readonly orderIndex: number;
  readonly batchIndex: number;
  readonly sample: Sample;
  readonly state: SampleQueueState;
  readonly sampleLoss: number | null;
}

export interface TrainingSnapshot {
  readonly config: TrainingConfig;
  readonly dataset: Dataset;
  readonly phase: Phase;
  /** 1-based current epoch while running/paused, 0 before training starts. */
  readonly epoch: number;
  readonly totalEpochs: number;
  readonly totalIterations: number;
  readonly iterationsPerEpoch: number;
  /** 1-based current batch inside the current epoch (0 when idle). */
  readonly batchNumber: number;
  /** 1-based sample position inside the current epoch (0 when idle). */
  readonly sampleNumber: number;
  readonly params: ModelParams;
  readonly currentOrder: readonly number[];
  readonly shuffledLastEpoch: boolean;
  readonly queue: readonly QueueSlot[];
  readonly activeTrace: StepTrace | null;
  readonly accumulatedGrads: ModelGrads;
  readonly accumulatedCount: number;
  readonly runningBatchLoss: number | null;
  readonly lastUpdate: BatchUpdateTrace | null;
  readonly batchHistory: readonly BatchRecord[];
  readonly epochHistory: readonly EpochRecord[];
  readonly initialLoss: number;
  readonly currentDatasetLoss: number;
  readonly currentAccuracy: number;
  readonly isComplete: boolean;
}
