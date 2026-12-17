// Quality micro-benchmark read + manual trigger (Phase 4, OpenLLM
// quality-bench). Dashboard-session gated at the mount in app.ts; the
// unified /v1 key does not open these routes.
//
// GET  /api/quality-bench      — latest runs + latest DONE run detail +
//                                all-fail streaks (read-only).
// POST /api/quality-bench/run  — manual trigger. Body { dryRun?: boolean }
//                                defaults to dryRun true, so a bare POST
//                                only selects and lists — a real run needs
//                                an explicit { dryRun: false }. 409 while
//                                a run is already in flight.

import { Router } from 'express';
import type { Request, Response } from 'express';
import { z } from 'zod';
import {
  readQualityBench,
  runGuardedBench,
  isQualityBenchRunning,
} from '../services/quality-bench.js';

export const qualityBenchRouter = Router();

qualityBenchRouter.get('/', (req: Request, res: Response) => {
  try {
    const runs = typeof req.query.runs === 'string' ? Number(req.query.runs) : undefined;
    res.json(readQualityBench(runs === undefined || Number.isNaN(runs) ? {} : { runs }));
  } catch (e) {
    res.status(500).json({ error: { message: e instanceof Error ? e.message : String(e) } });
  }
});

const runBodySchema = z.object({
  dryRun: z.boolean().optional(),
}).strict();

qualityBenchRouter.post('/run', async (req: Request, res: Response) => {
  const parsed = runBodySchema.safeParse(req.body ?? {});
  if (!parsed.success) {
    res.status(400).json({ error: { message: parsed.error.issues.map((e) => e.message).join(', ') } });
    return;
  }
  if (isQualityBenchRunning()) {
    res.status(409).json({ error: { message: 'a quality bench run is already in flight' } });
    return;
  }
  try {
    // The guard lives in runGuardedBench, not in this pre-check: two
    // parallel POSTs would both pass the check above, so the shared
    // in-flight promise is what actually dedupes them.
    // Note: a manual trigger deliberately bypasses the weekly guard —
    // that is the recovery path for a run killed mid-flight (which stays
    // 'running' and would otherwise lock the week's scheduled retries).
    res.json(await runGuardedBench(parsed.data.dryRun ?? true));
  } catch (e) {
    res.status(500).json({ error: { message: e instanceof Error ? e.message : String(e) } });
  }
});
