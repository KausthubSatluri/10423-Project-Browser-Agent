# Positions experiments: rules written BEFORE any paid result (2026-11-30)

**Finding behind it.** Episodes using mouse x, y won 1/120 (baseline), 1/125 (note), 3/121 (page state). Same
5 seeds, so not independent. Almost all note steps follow mouse actions. The page text never says where things are.

**Change.** Same model, same action list, text only, temperature 0.1, 10 steps. `--positions boxes` = AgentLab's
boxes + a short general guide. `--positions shapes` = the same, but SVG shapes are listed with measured positions.

**Tasks, fixed now.**
- Targets: the 28 tasks where the baseline run used a mouse x, y action in at least one episode.
- At-risk controls (8, won by the baseline, broken by `coordinates` or `planning`): form-sequence-3, order-food,
  social-media-some, book-flight-nodelay, enter-date, use-colorwheel-2, guess-number, email-inbox-nl-turk.
- Fresh-seed check: all 28 targets x 2 NEW seeds, plus 28 other tasks picked at random (random.Random(10423)
  from the 97 non-target tasks) x 1 new seed. New seeds come from random.Random(20261130) and never repeat a dev seed.

**Comparison.** A fresh leaderboard baseline in the same run, on this Mac, alternating arms within each task
(order rotates by task). Paired by task and seed. Errored episodes are dropped in pairs and reported, never losses.

**Stage 1 (dev, first of the 5 seeds).** leaderboard vs boxes vs shapes: 36 tasks x 3 arms = 108 episodes.
An arm goes forward only if target wins are at least 3 net above the fresh baseline AND it has at most 1 net
control loss. If both pass, take more target wins; on a tie, the cheaper one.
**Stage 2 (dev).** Read the remaining failures; test a change (such as adding page state) on dev seeds only.
**Stage 3 (new seeds, one time, code frozen).** Final version vs baseline. "Decently confident" means ALL of:
1. targets: more wins than baseline, exact two-sided sign test p < 0.05;
2. still true (more wins, p < 0.05) without circle-center (accepts any click inside the circle) and terminal;
3. random other tasks: at most 1 net loss;
4. gains in at least 4 different tasks, and replies that use the positions.
No tuning on the new seeds. If it fails, report that it failed.

**Money.** At most $2.00 in total (estimated cost, and real balance drop from $4.03). No full run.

## Stage 2 rules (written after reading stage 1, BEFORE any stage 2 result)
Stage 1: baseline 2/28 targets, boxes 11 (p=0.023), shapes 16 (p=0.001); all arms 8/8 controls. Shapes goes forward.
New finding: 3+ identical mouse_moves in a row = 87 episodes in four full runs, 0 wins. The page never shows the
mouse position or a held button.
**Arms (dev seed 2 of 5, not read so far in this loop; same 36 tasks):** shapes; shapes+pointer;
shapes+pointer+page_state.
**Decision:** start from shapes. Add pointer only if shapes+pointer has at least 2 net more target wins than shapes
and at most 1 net control loss. Then add page_state only if it has at least 2 net more target wins than the version
chosen so far and at most 1 net control loss. Otherwise keep the simpler version. These are small samples, so this
only picks the stage 3 version; it isn't proof that an add-on helps. Stage 3 rules don't change.
