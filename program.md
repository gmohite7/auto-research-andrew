# autoresearch: ML Regression

This is an experiment to have an AI agent do its own applied ML research --
cleaning, feature engineering, and model selection, entirely on its own.

## Setup

To set up a new experiment, work with the human to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `jul3`).
   The branch `autoresearch/<tag>` must not already exist -- this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: the repo is small. Read these for full context:
   - `README.md` -- repository context.
   - `config.py` -- fixed settings (data path, target column, split, seed). Do not modify.
   - `prepare.py` -- fixed data split, golden test target, evaluation function. Do not modify.
   - `model.py` -- the file you modify. Cleaning, feature engineering, model choice.
4. **Verify data exists**: check that `data/train.csv`, `data/test_features.csv`,
   and `data/test_target_LOCKED.csv` exist. If not, tell the human to run
   `python prepare.py` first.
5. **Initialize results.tsv**: create `results.tsv` with just the header row.
   The baseline will be recorded after the first run.
6. **Confirm and go**: confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

You launch each experiment simply as: `python model.py`

**What you CAN do:**
- Modify `model.py` -- this is the only file you edit. Everything is fair
  game: missing value handling, outlier handling, encoding categorical
  columns, scaling, feature engineering, and model choice (linear/ridge/
  lasso regression, random forest, gradient boosting, SVR, or anything
  else available in scikit-learn), plus that model's hyperparameters.

**What you CANNOT do:**
- Modify `prepare.py` or `config.py`. They are read-only. They contain the
  fixed train/test split, the locked test target, and the evaluation function.
- Read `data/test_target_LOCKED.csv` from anywhere, including from inside
  `model.py`. Fit everything using ONLY `train_df`. If you need to validate
  an idea before committing to it, split `train_df` itself into a smaller
  train/validation split inside `train_and_predict` -- never touch the real
  locked test target.
- Install new packages beyond pandas, numpy, and scikit-learn without
  telling the human first.

**The goal is simple: get the highest R^2.** Everything is fair game within
`model.py` -- change the cleaning, the features, the encoding, the model,
the hyperparameters. The only constraint is that the code runs without
crashing and never touches the locked test target.

**Simplicity criterion**: all else being equal, simpler is better. A small
R^2 improvement that adds ugly, hard-to-follow complexity is not worth it.
Conversely, removing something and getting equal or better results is a
great outcome -- that's a simplification win. When evaluating whether to
keep a change, weigh the complexity cost against the improvement magnitude.
An R^2 improvement of 0.001 that adds 30 lines of hacky feature code?
Probably not worth it. The same improvement from deleting code or
simplifying a pipeline? Definitely keep.

**The first run**: your very first run should always be to establish the
baseline, so run `model.py` as-is before changing anything.

## Output format

Once the script finishes it prints a summary like this:
```
---
r2:               -0.0228
runtime_seconds:  0.31
---
```
You can extract the key metric from the log file:
```
grep "^r2:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT
comma-separated -- commas break in descriptions).

The TSV has a header row and 4 columns:
```
commit	r2	runtime_seconds	status	description
```
1. git commit hash (short, 7 chars)
2. r2 achieved (e.g. 0.964500) -- use -9.999999 for crashes
3. runtime in seconds, round to .2f -- use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:
```
commit	r2	runtime_seconds	status	description
a1b2c3d	-0.022800	0.31	keep	baseline (predict the mean)
b2c3d4e	0.812300	0.44	keep	linear regression, one-hot encode categoricals
c3d4e5f	0.804100	0.51	discard	added polynomial features, no real gain
d4e5f6g	0.964500	1.20	keep	switch to GradientBoostingRegressor
e5f6g7h	-9.999999	0.0	crash	tried target encoding, wrong column name
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/jul3`).

LOOP FOREVER:
1. Look at the git state: the current branch/commit we're on.
2. Tune `model.py` with an experimental idea by directly editing the code.
3. `git commit`
4. Run the experiment: `python model.py > run.log 2>&1` (redirect
   everything -- do NOT let output flood your context)
5. Read out the result: `grep "^r2:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log`
   to read the Python stack trace and attempt a fix. If you can't get
   things to work after a few attempts, give up on that idea.
7. Record the result in the tsv (NOTE: do not commit `results.tsv`, leave
   it untracked by git).
8. If R^2 improved (higher), you "advance" the branch, keeping the git commit.
9. If R^2 is equal or worse, you `git reset` back to where you started.

The idea is that you are a completely autonomous researcher trying things
out. If they work, keep. If they don't, discard. And you're advancing the
branch so that you can iterate. If you feel like you're getting stuck in
some way, you can rewind, but you should do this very sparingly.

**Crashes**: if a run crashes (bad column name, a bug, etc.), use your
judgment: if it's something dumb and easy to fix (a typo, a wrong column
name), fix it and re-run. If the idea itself is fundamentally broken, skip
it, log "crash" as the status in the tsv, and move on.

**Run this for 15-20 experiments**, or until R^2 stops improving for 5
consecutive tries, then stop and give the human a summary: how many
experiments you ran, the best R^2 achieved (vs. the baseline), and which
single change had the biggest impact.

## A known limitation, worth understanding (not fixing)

Because `model.py` scores against the real test set on every single
experiment, repeatedly trying ideas and keeping whatever scores highest is
itself a very mild form of overfitting to the test set -- similar to why
real Kaggle competitions keep a hidden "private leaderboard" separate from
the public one. For a learning exercise this is an acceptable
simplification, but it's worth explicitly discussing with your class: in
real production ML work, you would use a separate validation set for this
kind of iterative search, and only check the true test set once, at the
very end.
