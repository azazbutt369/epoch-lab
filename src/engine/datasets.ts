import type { Dataset, NetworkMode } from './types';

export const PASS_EXAM_DATASET: Dataset = {
  id: 'pass-exam',
  name: 'Pass Exam',
  xLabels: ['Study hrs', 'Sleep hrs'],
  xAxisRanges: [
    [0, 10],
    [0, 10],
  ],
  positiveLabel: 'Pass (1)',
  negativeLabel: 'Fail (0)',
  samples: [
    { id: 1, label: 'S1', x: [0.15, 0.25], display: ['1.5h', '2.5h'], y: 0, outcomeLabel: 'Fail' },
    { id: 2, label: 'S2', x: [0.30, 0.45], display: ['3.0h', '4.5h'], y: 0, outcomeLabel: 'Fail' },
    { id: 3, label: 'S3', x: [0.20, 0.70], display: ['2.0h', '7.0h'], y: 0, outcomeLabel: 'Fail' },
    { id: 4, label: 'S4', x: [0.75, 0.40], display: ['7.5h', '4.0h'], y: 1, outcomeLabel: 'Pass' },
    { id: 5, label: 'S5', x: [0.65, 0.80], display: ['6.5h', '8.0h'], y: 1, outcomeLabel: 'Pass' },
    { id: 6, label: 'S6', x: [0.90, 0.75], display: ['9.0h', '7.5h'], y: 1, outcomeLabel: 'Pass' },
  ],
};

export const XOR_DATASET: Dataset = {
  id: 'xor',
  name: 'XOR Logic',
  xLabels: ['x₁', 'x₂'],
  xAxisRanges: [
    [0, 1],
    [0, 1],
  ],
  positiveLabel: 'True (1)',
  negativeLabel: 'False (0)',
  samples: [
    { id: 1, label: 'S1', x: [0, 0], display: ['0', '0'], y: 0, outcomeLabel: '0' },
    { id: 2, label: 'S2', x: [0, 1], display: ['0', '1'], y: 1, outcomeLabel: '1' },
    { id: 3, label: 'S3', x: [1, 0], display: ['1', '0'], y: 1, outcomeLabel: '1' },
    { id: 4, label: 'S4', x: [1, 1], display: ['1', '1'], y: 0, outcomeLabel: '0' },
  ],
};

export function getDatasetForMode(mode: NetworkMode): Dataset {
  return mode === 'single' ? PASS_EXAM_DATASET : XOR_DATASET;
}

export function getBatchOptionsForDataset(sampleCount: number): readonly number[] {
  if (sampleCount === 6) return [1, 2, 3, 6];
  if (sampleCount === 4) return [1, 2, 4];
  return [1, sampleCount];
}
