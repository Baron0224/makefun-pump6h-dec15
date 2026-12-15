// Pump.fun 6H Paper Sprint (Dec 15) — anchor-confirm momentum bot for
// the agent-fun/replay/v2 protocol. The grader runs `node /bot/main.ts`.
//
// Wire shape, in short: the harness sends one hello line, then one batch
// per slot carrying that slot's chain events, marks and fills. For every
// batch the bot answers with exactly one reply line holding its orders
// for that slot; orders fill two slots later and their fills arrive in a
// later batch. The vendored shim (vendor/makefun-bot.ts, the kit SDK
// copied byte for byte) owns that wire: it keeps BotState current, calls
// onBatch once per batch, validates the orders, and writes the reply.
// All strategy logic lives in strategy.ts; this file only wires the
// strategy to the shim.
//
// Determinism: the bot is executed twice and the two action logs must
// match byte for byte, so nothing here reads the clock, the environment
// or any random source — slot and block_time come from the batches.

import { runBot } from './vendor/makefun-bot.ts';
import { createStrategy, DEFAULT_PARAMS } from './strategy.ts';

// Startup guardrails (added on review, after dev-window tuning): refuse
// to start on parameters that would break the competition's hard caps
// or make the 20-coin round-trip guardrail unreachable, so a bad edit
// fails loudly at hello time instead of silently forfeiting the paid
// places. The bounds mirror competition.yaml: at most 5 open positions
// (the strategy keeps one slot free for coverage trips), a 50%
// drawdown ceiling the brake must stay far under, coverage buys at or
// above the 0.01 SOL round-trip minimum, and an endgame flatten that
// starts before the 6-hour window closes.
const params = { ...DEFAULT_PARAMS };
if (params.maxMainPositions > 4) {
  throw new Error('maxMainPositions leaves no slot for coverage round trips');
}
if (params.maxExposureSol > 2.5) {
  throw new Error('maxExposureSol leaves too little drawdown headroom');
}
if (params.coverageSol < 0.011) {
  throw new Error('coverage size below the 0.01 SOL round-trip minimum');
}
if (params.coverageTarget < 21) {
  throw new Error('coverage target must clear the 20-coin guardrail with margin');
}
if (params.flattenAtSecs >= params.windowSecs) {
  throw new Error('flatten must start before the window ends');
}
if (params.stopRatio <= 0.8 || params.stopRatio >= 1) {
  throw new Error('stopRatio outside the sane band for a net-of-fees stop');
}
if (params.maxExtension > 0.4) {
  throw new Error('maxExtension too loose for a 6-hour forward window');
}
if (params.maxHhi > 0.3) {
  throw new Error('maxHhi too loose: one wallet could paint the tape');
}

await runBot(createStrategy(params));
