# EpochLab

An interactive, minimal, and fully responsive visual explorer built to help beginners understand **how an epoch works** during Artificial Neural Network (ANN) training—linking **Sample → Batch (Iteration) → Epoch** with live **KaTeX mathematical equations**.

## Features

- **Two Progressive Models**
  - **Single Neuron (`2 → 1`) — Pass Exam (`N = 6`)**: 3 parameters (`w₁, w₂, b`) simple enough to verify every calculation by hand.
  - **Hidden-Layer MLP (`2 → 2 → 1`) — XOR Logic (`N = 4`)**: 9 parameters showing backpropagation through a hidden layer as a curved boundary emerges from 50% to 100% accuracy.
- **Step-by-Step Epoch Lifecycle**: Advance by micro-phase (`Forward → Loss → Backprop → Batch Update → Epoch Complete`), batch iteration, full epoch, or continuous playback with adjustable speed.
- **Real-Time KaTeX Equations**: Renders symbolic formulas alongside live substituted values (Mean Squared Error, chain-rule gradients, mini-batch gradient averaging, SGD update, and `⌈N / B⌉` iterations per epoch).
- **Live Visualizations**:
  - Batch-grouped dataset queue showing every sample visited exactly once per epoch (plus visible shuffling between epochs).
  - Weight-scaled SVG neural network graph with directional phase pulses.
  - 2D probability field & decision boundary with dashed ghost traces of previous epochs.
  - Loss-vs-epoch curve displaying both smooth epoch MSE and noisy per-batch MSE dots.
- **Responsive & Accessible**: Adapts smoothly from `320 px` phones to tablets and desktop monitors with Auto/Light/Dark theme support, keyboard shortcuts (`Space`, `→`, `B`, `E`, `R`), OS text-scale opt-in, and zero critical/serious `axe-core` WCAG AA violations.

## Local Development & Verification

```bash
npm install
npm run dev          # Start local dev server
npm run typecheck    # Strict TypeScript check
npm run test:unit    # Vitest math & gradient checks
npm run build        # Production Vite build (dist/)
npm run test:e2e     # Playwright responsive, zoom, E2E & axe-core audits
```

## Architecture

- `src/engine/` — Pure deterministic math engine (`math.ts`), datasets (`datasets.ts`), and `EpochTrainer` state machine (`trainer.ts`).
- `src/render/` — KaTeX equation formatter, batch queue, SVG network diagram, 2D contour plot, and MSE loss chart.
- `src/styles/` — Layered Vanilla CSS design tokens, `light-dark()` theming, container queries, and cross-browser native controls.
- `tests/` — Vitest numerical gradient & epoch invariant suite + Playwright multi-viewport & accessibility suite.
