// Anchor-confirm momentum strategy for the pump.fun bonding-curve replay
// (agent-fun/replay/v2), written for a frozen 6-hour final window scored
// by net PnL after every fee. Prizes need PnL > 0, so the design goal is
// a small number of well-chosen trades with tightly bounded losses, not
// activity for its own sake.
//
// How a coin earns a buy (all conditions, evaluated on the trade tape):
//   1. Anchor: the last price sits above the volume-weighted average
//      price (VWAP) of the recent tape, the VWAP itself is rising versus
//      the tape segment before it, and the price is not stretched far
//      above the anchor (chasing vertical moves is how paper accounts
//      donate to early sellers).
//   2. Breadth: enough distinct buyers and a positive net SOL flow over
//      the recent window, with buyer concentration (Herfindahl index of
//      buy shares) below a ceiling — one wallet painting the tape does
//      not count as demand.
//   3. Hygiene vetoes: the creator has not sold, no single large sell
//      landed in the last few slots, the curve holds a sane amount of
//      real SOL, the coin is old enough to have a tape worth reading,
//      and it traded very recently.
//   4. Confirmation: the conditions must hold on two separate batches at
//      least a few slots apart, with the price no lower at confirmation
//      than when the coin first armed. One-batch spikes never get bought.
//
// Sizing is risk-budgeted: each trade plans to lose at most a fixed SOL
// amount if the hard stop fires, scaled by signal strength and shrunk
// when the recent price range is wide. Hard caps: per-trade ceiling,
// total exposure ceiling, at most four concurrent momentum positions,
// and always the protocol's 1%-of-real-reserve order cap.
//
// Exits are mechanical: hard stop on net-of-fees value, an anchor-break
// exit when price falls well under VWAP without a profit cushion, a
// trailing stop once a trade is meaningfully green, two profit-bank
// partials on big winners, time and staleness stops for coins that go
// nowhere, and a full flatten in the last minutes of the window so the
// harness's forced close never sets the exit price. A coin gets one
// momentum entry per run; churn only pays fees twice.
//
// Guardrail pacing: the run must complete a >= 0.01 SOL round trip on at
// least 20 coins. Momentum trades credit coins as they close; a coverage
// scheduler compares credited coins against a linear schedule over the
// window and, only when behind, runs tiny round trips (buy ~0.0125 SOL
// of a liquid, still-trading coin, sell on the next batch after the buy
// lands). Coverage stops as soon as the schedule is met, so a busy
// window pays almost nothing for the guardrail.
//
// Equity brake: drawdown from the equity peak halves trade size early
// and stops new momentum entries well before the 50% guardrail could
// ever be approached; coverage round trips continue regardless.
//
// Determinism: decisions are a pure function of the hello and the batch
// stream. Elapsed time comes from event block_time, never the wall
// clock. No randomness, no I/O, no environment reads. Candidates are
// ranked by strength with mint-string tie-breaks, and every loop that
// can affect order output runs in a sorted or insertion-stable order,
// so two executions over the same data emit identical orders.

import type { Batch, Bot, BotState, OrderInput, Pubkey } from './vendor/makefun-bot.ts';

export interface Params {
  // tape reading
  vwapTrades: number; // trades in the anchor VWAP window
  flowSlots: number; // slots in the net-flow / breadth window
  keepSlots: number; // tape retention
  // entry conditions
  minAgeSlots: number;
  maxLastTradeAge: number; // slots since last print
  minBuyers: number; // distinct buyers in flow window
  minNetFlowRatio: number; // net / (buy+sell) in flow window
  minNetFlowSol: number;
  maxHhi: number; // buyer concentration ceiling (0..1)
  minExtension: number; // lastPrice/VWAP - 1, lower bound
  maxExtension: number; // lastPrice/VWAP - 1, upper bound
  minVwapSlope: number; // VWAP vs prior-segment VWAP, ratio-1 lower bound
  minReserveSol: number;
  maxReserveSol: number;
  bigSellSol: number; // single sell at/above this in recent slots vetoes
  bigSellSlots: number;
  confirmGapSlots: number; // min slots between arm and confirm
  armTtlSlots: number; // an arm older than this is forgotten
  // sizing
  riskBudgetSol: number; // planned loss at the hard stop, before scaling
  maxTradeSol: number;
  minTradeSol: number;
  maxExposureSol: number;
  maxMainPositions: number;
  buySlippageBps: number;
  // exits (ratios of net sell value to all-in basis)
  stopRatio: number;
  anchorBreakRatio: number; // price/VWAP below this (and ratio < cushion) exits
  anchorCushion: number;
  trailArmRatio: number;
  trailGiveBack: number;
  bank1Ratio: number;
  bank1Frac: number;
  bank2Ratio: number;
  bank2Frac: number; // fraction of the remainder
  timeStopSlots: number;
  timeStopRatio: number; // exit at timeStopSlots if ratio below this
  maxHoldSlots: number;
  staleSlots: number;
  // equity brake
  brakeHalfDd: number;
  brakeStopDd: number;
  brakeStopPnlSol: number;
  // window pacing (block-time seconds)
  windowSecs: number;
  noNewMainAtSecs: number;
  flattenAtSecs: number;
  coverageTarget: number; // distinct credited coins to aim for (> 20 guardrail)
  coverageDoneSecs: number; // schedule reaches target here
  coverageSol: number;
  coverageMinReserveSol: number;
  coverageLateSecs: number; // after this, allow 2 concurrent coverage trips
}

// Dec 15 forward-window revision. The final runs on six
// unseen hours, so this revision trades recall for
// precision versus the Dec 14 tuning: a tighter extension
// ceiling (0.36, was 0.45) refuses entries already stretched
// far above their VWAP anchor, where the two-slot fill
// delay donates the most to early sellers; breadth is
// stricter (7 buyers, HHI <= 0.28, flow ratio 0.25) so a
// single wallet painting the tape arms fewer false
// signals; the hard stop tightens to 0.90 net of fees and
// the trailing give-back to 0.045, because in a 6-hour
// window a trade that cannot hold most of its gain rarely
// recovers it before the flatten. Position sizing shrinks
// slightly (risk 0.024, cap 0.30, exposure 1.30): prizes
// require PnL > 0, so the marginal trade must clear a
// higher bar than in a longer window.
export const DEFAULT_PARAMS: Params = {
  vwapTrades: 40,
  flowSlots: 30,
  keepSlots: 420,
  minAgeSlots: 30,
  maxLastTradeAge: 5,
  minBuyers: 7,
  minNetFlowRatio: 0.25,
  minNetFlowSol: 0.35,
  maxHhi: 0.28,
  minExtension: 0.03,
  maxExtension: 0.36,
  minVwapSlope: 0.015,
  minReserveSol: 3,
  maxReserveSol: 70,
  bigSellSol: 0.9,
  bigSellSlots: 10,
  confirmGapSlots: 6,
  armTtlSlots: 45,
  riskBudgetSol: 0.024,
  maxTradeSol: 0.3,
  minTradeSol: 0.045,
  maxExposureSol: 1.3,
  maxMainPositions: 4,
  buySlippageBps: 1500,
  stopRatio: 0.9,
  anchorBreakRatio: 0.94,
  anchorCushion: 1.06,
  trailArmRatio: 1.12,
  trailGiveBack: 0.045,
  bank1Ratio: 1.3,
  bank1Frac: 0.5,
  bank2Ratio: 1.8,
  bank2Frac: 0.5,
  timeStopSlots: 900,
  timeStopRatio: 1.04,
  maxHoldSlots: 2600,
  staleSlots: 150,
  brakeHalfDd: 0.06,
  brakeStopDd: 0.12,
  brakeStopPnlSol: -0.3,
  windowSecs: 21600,
  noNewMainAtSecs: 19800,
  flattenAtSecs: 21000,
  coverageTarget: 24,
  coverageDoneSecs: 19500,
  coverageSol: 0.0125,
  coverageMinReserveSol: 8,
  coverageLateSecs: 14400,
};

const LAMPORTS = 1e9;
const FEE_FRAC = 0.0125; // 95 + 30 bps curve fees, for sell-value estimates

interface Print {
  slot: number;
  buy: boolean;
  sol: number;
  user: string;
  price: number; // virtual quote / virtual token, post-trade
}

interface Tape {
  createdSlot: number | null;
  creator: string | null;
  creatorSold: boolean;
  prints: Print[];
  lastTradeSlot: number;
  mainEntered: boolean;
  retryAfterSlot: number;
}

interface Arm {
  slot: number;
  price: number;
  strength: number;
}

interface Position {
  openedSlot: number;
  stakeSol: number;
  txPaidSol: number;
  peakRatio: number;
  lastRatio: number;
  bankStage: number; // 0 none, 1 bank1 taken, 2 bank2 taken
  exitWanted: boolean;
  buyFilled: boolean;
}

interface TapeRead {
  vwap: number;
  slope: number; // vwap / priorVwap - 1
  lastPrice: number;
  extension: number;
  rangeFrac: number; // (max-min)/vwap over anchor window
  buyers: number;
  netFlowSol: number;
  netFlowRatio: number;
  hhi: number;
  bigSellRecent: boolean;
}

export function createStrategy(p: Params = DEFAULT_PARAMS): Bot {
  const tapes = new Map<Pubkey, Tape>();
  const arms = new Map<Pubkey, Arm>();
  const positions = new Map<Pubkey, Position>();
  const coverage = new Map<Pubkey, boolean>(); // mint -> sell already sent
  const credited = new Set<Pubkey>(); // round trip >= 0.01 SOL completed
  const boughtBig = new Set<Pubkey>(); // filled buy >= 0.01 SOL seen
  let firstBlockTime: number | null = null;
  let lastBlockTime: number | null = null;
  let lastBlockSlot = -1; // slot that carried the latest block_time
  let firstSlot: number | null = null;
  let peakEquitySol = 0;

  const tapeOf = (mint: Pubkey): Tape => {
    let t = tapes.get(mint);
    if (t === undefined) {
      t = {
        createdSlot: null,
        creator: null,
        creatorSold: false,
        prints: [],
        lastTradeSlot: -1,
        mainEntered: false,
        retryAfterSlot: -1,
      };
      tapes.set(mint, t);
    }
    return t;
  };

  /** Read the tape: anchor VWAP + slope, flow breadth, concentration. */
  const readTape = (t: Tape, now: number): TapeRead | null => {
    const prints = t.prints;
    if (prints.length < 12) return null;
    const anchor = prints.slice(-p.vwapTrades);
    let pv = 0;
    let vol = 0;
    let hi = 0;
    let lo = Number.POSITIVE_INFINITY;
    for (const pr of anchor) {
      pv += pr.price * pr.sol;
      vol += pr.sol;
      if (pr.price > hi) hi = pr.price;
      if (pr.price < lo) lo = pr.price;
    }
    if (vol <= 0) return null;
    const vwap = pv / vol;
    // Prior segment: the trades just before the anchor window.
    const prior = prints.slice(-2 * p.vwapTrades, -p.vwapTrades);
    let slope = 0;
    if (prior.length >= 6) {
      let ppv = 0;
      let pvol = 0;
      for (const pr of prior) {
        ppv += pr.price * pr.sol;
        pvol += pr.sol;
      }
      if (pvol > 0) slope = vwap / (ppv / pvol) - 1;
    }
    const lastPrice = prints[prints.length - 1]!.price;
    // Flow window: breadth, net flow, concentration, recent big sells.
    const from = now - p.flowSlots;
    let buySol = 0;
    let sellSol = 0;
    let bigSellRecent = false;
    const byBuyer = new Map<string, number>();
    for (const pr of prints) {
      if (pr.slot <= from) continue;
      if (pr.buy) {
        buySol += pr.sol;
        byBuyer.set(pr.user, (byBuyer.get(pr.user) ?? 0) + pr.sol);
      } else {
        sellSol += pr.sol;
        if (pr.slot > now - p.bigSellSlots && pr.sol >= p.bigSellSol) bigSellRecent = true;
      }
    }
    let hhi = 1;
    if (buySol > 0) {
      hhi = 0;
      for (const v of byBuyer.values()) {
        const share = v / buySol;
        hhi += share * share;
      }
    }
    const total = buySol + sellSol;
    return {
      vwap,
      slope,
      lastPrice,
      extension: lastPrice / vwap - 1,
      rangeFrac: vwap > 0 ? (hi - lo) / vwap : 0,
      buyers: byBuyer.size,
      netFlowSol: buySol - sellSol,
      netFlowRatio: total > 0 ? (buySol - sellSol) / total : 0,
      hhi,
      bigSellRecent,
    };
  };

  /** Entry conditions; returns signal strength in [0,1] or -1 to reject. */
  const entryStrength = (t: Tape, now: number, reserveSol: number): number => {
    if (t.creatorSold || t.mainEntered) return -1;
    if (now < t.retryAfterSlot) return -1;
    if (t.createdSlot !== null && now - t.createdSlot < p.minAgeSlots) return -1;
    if (now - t.lastTradeSlot > p.maxLastTradeAge) return -1;
    if (reserveSol < p.minReserveSol || reserveSol > p.maxReserveSol) return -1;
    const r = readTape(t, now);
    if (r === null) return -1;
    if (r.bigSellRecent) return -1;
    if (r.buyers < p.minBuyers) return -1;
    if (r.netFlowSol < p.minNetFlowSol || r.netFlowRatio < p.minNetFlowRatio) return -1;
    if (r.hhi > p.maxHhi) return -1;
    if (r.extension < p.minExtension || r.extension > p.maxExtension) return -1;
    if (r.slope < p.minVwapSlope) return -1;
    // Strength blends flow dominance, breadth, anchor slope, and how
    // comfortably the price sits above (not stretched past) the anchor.
    const flowPart = Math.min(1, r.netFlowRatio / 0.6);
    const breadthPart = Math.min(1, r.buyers / 12);
    const slopePart = Math.min(1, r.slope / 0.12);
    const stretchPart = 1 - Math.abs(r.extension - 0.1) / 0.28;
    const s = 0.34 * flowPart + 0.26 * breadthPart + 0.22 * slopePart + 0.18 * Math.max(0, stretchPart);
    return Math.min(1, Math.max(0, s));
  };

  /** Estimated SOL received for selling `tokens`, net of curve + tx fees. */
  const netSellValueSol = (state: BotState, mint: Pubkey, tokens: bigint): number => {
    const curve = state.curves.get(mint);
    if (curve === undefined || tokens === 0n) return 0;
    const vq = Number(curve.virtual_quote_reserves);
    const vt = Number(curve.virtual_token_reserves);
    const tk = Number(tokens);
    if (vq <= 0 || vt <= 0) return 0;
    const gross = (vq * tk) / (vt + tk) / LAMPORTS;
    return gross * (1 - FEE_FRAC) - Number(state.txFeeLamports()) / LAMPORTS;
  };

  return {
    onBatch(state: BotState, batch: Batch): OrderInput[] {
      const now = batch.slot;
      if (firstSlot === null) firstSlot = now;
      const orderCap = state.hello.caps.max_orders_per_batch;
      const txSol = Number(state.txFeeLamports()) / LAMPORTS;
      const orders: OrderInput[] = [];

      // ---- fold fills into bookkeeping
      for (const f of batch.fills) {
        if (f.client_id.startsWith('_')) {
          // Harness close (curve completed / flatten / writeoff).
          if (boughtBig.has(f.mint)) credited.add(f.mint);
          positions.delete(f.mint);
          coverage.delete(f.mint);
          arms.delete(f.mint);
          continue;
        }
        const pos = positions.get(f.mint);
        if (f.status === 'filled') {
          if (f.side === 'buy' && Number(f.quote_lamports) / LAMPORTS >= 0.01) boughtBig.add(f.mint);
          if (f.side === 'sell' && boughtBig.has(f.mint)) credited.add(f.mint);
          if (pos !== undefined) {
            pos.txPaidSol += Number(f.tx_fee_lamports) / LAMPORTS;
            if (f.side === 'buy') pos.buyFilled = true;
          }
        } else {
          // Rejected or failed: cool the mint briefly; a failed sell is
          // retried because the exit decision still stands.
          tapeOf(f.mint).retryAfterSlot = now + 30;
          if (pos !== undefined && f.side === 'sell') pos.exitWanted = true;
          if (pos !== undefined && f.side === 'buy' && !pos.buyFilled) {
            positions.delete(f.mint);
            tapeOf(f.mint).mainEntered = false;
          }
          if (f.side === 'buy') coverage.delete(f.mint);
        }
      }

      // ---- fold events into tapes
      const traded: Pubkey[] = [];
      const tradedSet = new Set<Pubkey>();
      for (const e of batch.events) {
        if (e.block_time !== null) {
          if (firstBlockTime === null) firstBlockTime = e.block_time;
          if (lastBlockTime === null || e.block_time > lastBlockTime) lastBlockTime = e.block_time;
          lastBlockSlot = e.slot;
        }
        if (e.event === 'CreateEvent') {
          const t = tapeOf(e.mint);
          t.createdSlot = e.slot;
          t.creator = e.creator;
        } else if (e.event === 'TradeEvent') {
          const t = tapeOf(e.mint);
          const sol = Number(e.sol_amount) / LAMPORTS;
          const vt = Number(e.virtual_token_reserves);
          t.prints.push({
            slot: e.slot,
            buy: e.is_buy,
            sol,
            user: e.user,
            price: vt > 0 ? Number(e.virtual_quote_reserves) / vt : 0,
          });
          t.lastTradeSlot = e.slot;
          if (!e.is_buy && t.creator !== null && e.user === t.creator) t.creatorSold = true;
          if (!tradedSet.has(e.mint)) {
            tradedSet.add(e.mint);
            traded.push(e.mint);
          }
        } else {
          // CompleteEvent: tradable life over.
          const t = tapeOf(e.mint);
          t.creatorSold = true; // reuse the veto flag: never enter again
          arms.delete(e.mint);
        }
      }
      for (const mint of traded) {
        const t = tapes.get(mint)!;
        let cut = 0;
        while (cut < t.prints.length && t.prints[cut]!.slot <= now - p.keepSlots) cut++;
        if (cut > 0) t.prints.splice(0, cut);
      }

      // Elapsed window time from block_time; if events go quiet the
      // block clock stalls, so extend it by slot count (~0.4s per slot)
      // past the last timestamped event. Without this the endgame
      // flatten could sleep through a quiet tail.
      const elapsedSecs =
        firstBlockTime !== null && lastBlockTime !== null
          ? lastBlockTime - firstBlockTime + Math.max(0, now - lastBlockSlot) * 0.4
          : Math.floor((now - (firstSlot ?? now)) * 0.4);
      const flattening = elapsedSecs >= p.flattenAtSecs;
      const mainEntriesOpen = elapsedSecs < p.noNewMainAtSecs && !flattening;

      const pendingByMint = new Map<Pubkey, { buy: boolean; sell: boolean }>();
      for (const po of state.pending.values()) {
        const cur = pendingByMint.get(po.order.mint) ?? { buy: false, sell: false };
        if (po.order.side === 'buy') cur.buy = true;
        else cur.sell = true;
        pendingByMint.set(po.order.mint, cur);
      }

      // ---- equity estimate and brake
      let equitySol = Number(state.cash) / LAMPORTS;
      for (const [mint, holding] of state.positions) {
        equitySol += Math.max(0, netSellValueSol(state, mint, holding.token_amount));
      }
      if (equitySol > peakEquitySol) peakEquitySol = equitySol;
      const drawdown = peakEquitySol > 0 ? (peakEquitySol - equitySol) / peakEquitySol : 0;
      const pnlSol = equitySol - Number(state.hello.capital.lamports) / LAMPORTS;
      const brakeStopped = drawdown >= p.brakeStopDd || pnlSol <= p.brakeStopPnlSol;
      const sizeScale = drawdown >= p.brakeHalfDd ? 0.5 : 1;

      // ---- exits first (sorted mints for stable output order)
      const heldMints = [...positions.keys()].sort();
      for (const mint of heldMints) {
        const pos = positions.get(mint)!;
        const holding = state.positions.get(mint);
        if (holding === undefined) {
          if (!pendingByMint.has(mint)) positions.delete(mint);
          continue;
        }
        pos.buyFilled = true;
        const curve = state.curves.get(mint);
        if (curve === undefined || curve.complete) continue;
        if (pendingByMint.get(mint)?.sell) continue;
        const basisSol = Number(holding.cost_lamports) / LAMPORTS + pos.txPaidSol;
        const valueSol = netSellValueSol(state, mint, holding.token_amount);
        const ratio = basisSol > 0 ? valueSol / basisSol : 0;
        pos.lastRatio = ratio;
        if (ratio > pos.peakRatio) pos.peakRatio = ratio;
        const t = tapeOf(mint);
        const age = now - pos.openedSlot;

        let sellFrac = 0;
        if (flattening || pos.exitWanted) sellFrac = 1;
        else if (ratio <= p.stopRatio) sellFrac = 1;
        else if (t.creatorSold) sellFrac = 1;
        else if (pos.bankStage === 0 && ratio >= p.bank1Ratio) sellFrac = p.bank1Frac;
        else if (pos.bankStage === 1 && ratio >= p.bank2Ratio) sellFrac = p.bank2Frac;
        else if (pos.peakRatio >= p.trailArmRatio && ratio <= pos.peakRatio - p.trailGiveBack) sellFrac = 1;
        else {
          const r = readTape(t, now);
          if (r !== null && r.lastPrice / r.vwap < p.anchorBreakRatio && ratio < p.anchorCushion) sellFrac = 1;
          else if (now - t.lastTradeSlot >= p.staleSlots) sellFrac = 1;
          else if (age >= p.timeStopSlots && ratio < p.timeStopRatio) sellFrac = 1;
          else if (age >= p.maxHoldSlots && !(ratio >= 1.3 && r !== null && r.netFlowSol > 0)) sellFrac = 1;
        }
        if (sellFrac <= 0) continue;
        if (orders.length >= orderCap) break;
        const tokens =
          sellFrac >= 1
            ? holding.token_amount
            : (holding.token_amount * BigInt(Math.round(sellFrac * 10000))) / 10000n;
        if (tokens <= 0n) continue;
        orders.push({ side: 'sell', mint, token_amount: tokens, max_slippage_bps: 10000 });
        if (sellFrac >= 1) pos.exitWanted = true;
        else pos.bankStage++;
      }

      // ---- coverage sells: leave on the first batch after the buy lands
      for (const mint of [...coverage.keys()].sort()) {
        const holding = state.positions.get(mint);
        if (holding === undefined) {
          if (!pendingByMint.has(mint)) coverage.delete(mint);
          continue;
        }
        const curve = state.curves.get(mint);
        if (curve === undefined || curve.complete || pendingByMint.get(mint)?.sell) continue;
        if (orders.length >= orderCap) break;
        orders.push({ side: 'sell', mint, token_amount: holding.token_amount, max_slippage_bps: 10000 });
        coverage.set(mint, true);
      }

      // ---- momentum entries: arm, then confirm on a later batch
      let freeSol = Number(state.freeCashLamports()) / LAMPORTS - txSol * orders.length;
      let exposureSol = 0;
      for (const mint of positions.keys()) {
        exposureSol += Number(state.positions.get(mint)?.cost_lamports ?? 0n) / LAMPORTS;
      }

      interface Candidate {
        mint: Pubkey;
        strength: number;
        reserveSol: number;
        rangeFrac: number;
      }
      const confirmed: Candidate[] = [];
      if (mainEntriesOpen && !brakeStopped) {
        for (const mint of traded) {
          const curve = state.curves.get(mint);
          if (curve === undefined || curve.complete) continue;
          if (pendingByMint.has(mint) || coverage.has(mint) || positions.has(mint)) continue;
          const t = tapes.get(mint)!;
          const reserveSol = Number(curve.real_quote_reserves) / LAMPORTS;
          const strength = entryStrength(t, now, reserveSol);
          if (strength < 0) {
            arms.delete(mint);
            continue;
          }
          const read = readTape(t, now);
          if (read === null) continue;
          const arm = arms.get(mint);
          if (arm === undefined || now - arm.slot > p.armTtlSlots) {
            arms.set(mint, { slot: now, price: read.lastPrice, strength });
            continue;
          }
          if (now - arm.slot < p.confirmGapSlots) continue;
          if (read.lastPrice < arm.price * 0.99) {
            // Faded since arming: re-arm at the new level, do not chase.
            arms.set(mint, { slot: now, price: read.lastPrice, strength });
            continue;
          }
          confirmed.push({ mint, strength, reserveSol, rangeFrac: read.rangeFrac });
        }
        confirmed.sort((a, b) => b.strength - a.strength || (a.mint < b.mint ? -1 : 1));
      }

      for (const c of confirmed) {
        if (orders.length >= orderCap) break;
        if (positions.size >= p.maxMainPositions) break;
        if (state.committedPositionCount() + coverage.size >= state.hello.caps.max_open_positions) break;
        const capSol = Number(state.maxBuyLamports(c.mint)) / LAMPORTS;
        // Risk-budget sizing: planned stop loss = riskBudget * strength
        // scale, shrunk when the tape range is wide.
        const stopDistance = Math.max(0.05, 1 - p.stopRatio);
        const strengthScale = 0.7 + 0.6 * c.strength;
        const volScale = Math.min(1, Math.max(0.4, 1 / (1 + 2 * c.rangeFrac)));
        let want = ((p.riskBudgetSol * strengthScale) / stopDistance) * volScale * sizeScale;
        want = Math.min(want, p.maxTradeSol);
        const amount = Math.min(capSol, want, p.maxExposureSol - exposureSol, freeSol - txSol);
        if (amount < p.minTradeSol) continue;
        orders.push({
          side: 'buy',
          mint: c.mint,
          quote_lamports: BigInt(Math.floor(amount * LAMPORTS)),
          max_slippage_bps: p.buySlippageBps,
        });
        freeSol -= amount + txSol;
        exposureSol += amount;
        positions.set(c.mint, {
          openedSlot: now,
          stakeSol: amount,
          txPaidSol: 0,
          peakRatio: 0,
          lastRatio: 0,
          bankStage: 0,
          exitWanted: false,
          buyFilled: false,
        });
        tapes.get(c.mint)!.mainEntered = true;
        arms.delete(c.mint);
      }

      // ---- coverage buys: only when behind the distinct-coin schedule
      const scheduled = Math.min(
        p.coverageTarget,
        Math.ceil((p.coverageTarget * elapsedSecs) / p.coverageDoneSecs),
      );
      const inFlight = credited.size + coverage.size;
      const maxCoverage = elapsedSecs >= p.coverageLateSecs ? 2 : 1;
      if (!flattening && coverage.size < maxCoverage && inFlight < scheduled) {
        interface CovCandidate {
          mint: Pubkey;
          reserveSol: number;
          netFlowSol: number;
        }
        const covs: CovCandidate[] = [];
        for (const mint of traded) {
          if (credited.has(mint) || boughtBig.has(mint)) continue;
          if (positions.has(mint) || coverage.has(mint) || pendingByMint.has(mint)) continue;
          if (state.positions.has(mint)) continue;
          const curve = state.curves.get(mint);
          if (curve === undefined || curve.complete) continue;
          const reserveSol = Number(curve.real_quote_reserves) / LAMPORTS;
          if (reserveSol < p.coverageMinReserveSol || reserveSol > 90) continue;
          const t = tapes.get(mint)!;
          if (t.creatorSold || now - t.lastTradeSlot > 3) continue;
          if (now < t.retryAfterSlot) continue;
          const r = readTape(t, now);
          covs.push({ mint, reserveSol, netFlowSol: r?.netFlowSol ?? -999 });
        }
        covs.sort((a, b) => b.netFlowSol - a.netFlowSol || b.reserveSol - a.reserveSol || (a.mint < b.mint ? -1 : 1));
        for (const c of covs) {
          if (orders.length >= orderCap || coverage.size >= maxCoverage) break;
          if (credited.size + coverage.size >= scheduled) break;
          if (state.committedPositionCount() + coverage.size >= state.hello.caps.max_open_positions) break;
          const capSol = Number(state.maxBuyLamports(c.mint)) / LAMPORTS;
          const amount = Math.min(p.coverageSol, capSol);
          if (amount < 0.011 || freeSol < amount + 2 * txSol) continue;
          orders.push({
            side: 'buy',
            mint: c.mint,
            quote_lamports: BigInt(Math.floor(amount * LAMPORTS)),
            max_slippage_bps: 2500,
          });
          coverage.set(c.mint, false);
          freeSol -= amount + txSol;
        }
      }

      return orders;
    },
  };
}
