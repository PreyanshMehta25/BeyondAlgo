# Campaign 20261103T120734Z_3d181adf — execution provenance

Derived from git history, status.json sessions and on-chain anchor block timestamps (IST).

| Experiments | Anchored (IST) | Code commit in effect |
|---|---|---|
| bollinger BTC..TRX (11) | 17:38–17:50 | 6d51937 (campaign manifest) |
| bollinger VET (rerun after interruption) | 18:04 | 157df6b |
| macd BTC..VET, tsmom all, ema all (36) | 18:46–19:46 | a175aa2 |
| campaign root | after 19:46 | a175aa2 |

## Differences in result-producing code between 6d51937 and a175aa2
```
 src/beyondalgo/strategies/base.py | 4 +++-
 1 file changed, 3 insertions(+), 1 deletion(-)
```

The only change is the default capacity of the IndicatorCache memo (4096 -> 256 entries), a pure
performance/memory fix. Orchestration changes (campaign.py, audit labels) do not affect task outputs.
Equivalence is verified empirically in reproducibility.json: re-executing tasks with current code
(including Bollinger tasks first produced under 6d51937) reproduces stored outputs bit-for-bit, and
the interrupted bollinger_VET attempt equals its rerun exactly.

## Interruptions and failures (see failures.jsonl)
1. Host session ended during bollinger_VET (written, not anchored) -> preserved in interrupted/bollinger_VET.
2. MACD batch at 4096-entry cache exhausted RAM: 7 tasks of macd_BTC raised MemoryError; the partial experiment
   was anchored as INCOMPLETE under label .../macd_BTC (preserved, verifies at interrupted/macd_BTC_20261103T131206Z).
3. Rerun attempt hit AlreadyAnchored (write-once contract); preserved at interrupted/macd_BTC_20261103T131506Z
   (never anchored, correctly reported as not matching the chain). Final macd_BTC anchored under .../macd_BTC/attempt-<utc>.
