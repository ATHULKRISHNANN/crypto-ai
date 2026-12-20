Scripts behind docs/research-2026-12.md, run in this order from a folder containing
`data/` (git worktree of the `data` branch) and `st/` (worktree of the `state` branch):

1. gen.py N       - all signals over 2 years with research features -> sig2y.pkl
2. outc.py        - outcomes under every exit plan, latency 0 and 60 min -> res2y.pkl
3. cf.py          - the 41 Dec futures signals with/without the detection delay
4. an1-an4.py     - train/validate analysis (holdout excluded), candidate rules, sensitivity
5. holdout.py     - the single final-holdout evaluation
6. port.py, mc.py - portfolio replay with the paper limits, cost stress, Monte Carlo
