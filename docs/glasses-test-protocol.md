# Glasses test set: recording protocol (E4, PRD §8.2)

This is the only real-glasses data in the project. It measures how well the model does on what
the glasses actually see, so it is a **test set only**: never train, tune, calibrate, pick τ, pick
a model, or pick a keypoint set on it. Decide those on ASL Citizen val first, then run this once.

## Before any recording

1. **IRB gate.** Record other people only after Dr. Zhou has answered PRD Q2, and Q8 if the ML
   teammate records or handles the data, and any required approval is in place. Until then, only
   the author may be recorded, labeled in every table as **"author, non-fluent signer"**.
2. **Written consent** from every signer, before recording. The form says:
   - what is recorded: landmarks (body, hand and face point coordinates), never video;
   - what it is used for (evaluating this course project) and who can access it (the project team);
   - how long it is kept, and that the signer can withdraw at any time and have their data deleted;
   - that participation is voluntary.
   Keep signed forms on paper or in private storage, never in the repo or the data folder.
3. **Pseudonymous codes.** Each signer gets a code (`S1`, `S2`, …; the author is `A0`). The key
   linking codes to names stays with the consent forms, never with the data. Record each code's
   ASL fluency (fluent, learner, non-fluent) on the form; it is reported, not used as a filter.

## Setup

- **Who wears the glasses:** a wearer stands facing the signer at **1–2 m**, head level, looking
  at the signer's upper body as in a normal conversation. To record yourself, put the glasses on
  a stand or shelf at about eye height (~1.6 m) facing you; note it in the session notes.
- **Framing:** the signer's head, both hands and elbows in view when signing at rest. Check once
  with the app's glasses preview before starting.
- **Lighting:** two conditions per signer, recorded as separate sessions.
  - `bright`: normal indoor room lighting, all lights on.
  - `dim`: one light source only (e.g. one lamp, or overhead lights off with daylight from one side).
- **Laptop:** start the server with the store on, using the model and settings fixed in advance:

  ```bash
  cd backend
  ASL_LANDMARK_STORE=$ASL_DATA_ROOT/glasses/store ASL_ASPECT_REF=4:3 \
    ASL_MODEL_DIR=$ASL_ARTIFACTS_ROOT/models/<model_id> \
    uv run uvicorn asl_server.main:app --host 0.0.0.0 --port 8001
  ```

  The store keeps raw landmarks, so the model and aspect setting used while recording do not
  affect the test set. They only change what the app says during the session.
- **App:** Settings → Camera input **Glasses camera**, Capture window **2.5 s**, **Test-set
  recording On** (a yellow banner then shows on every screen; it turns off when the app restarts).
  Test connection should report the model.

## Sign list

`backend/configs/glasses_signs.json`: 50 signs, a uniform random sample of the 250-sign vocabulary
(`python -m asl_ml.glasses signs --n 50 --seed 0`). It was chosen by seed, not by how well the
model does on them; the PRD's "stratified" subset was simplified to this. The recorder shows each
sign's English word and its ASL Citizen gloss. If a signer uses a different variant of a sign,
let them sign their own and note it (skip with a reason only if they don't know the sign).

## Session

One session = one signer × one lighting condition = 50 prompts, one take each, in an order
shuffled per signer and lighting. About 15–20 minutes. Per signer: 2 sessions, 100 clips.
Target: 3 signers (≈300 clips); minimum: 2 signers × 30 signs × 2 (PRD §8.2).

```bash
cd backend
uv run python -m asl_ml.glasses record --store $ASL_DATA_ROOT/glasses/store \
    --signer S1 --lighting bright
```

For each prompt:

1. The operator at the laptop reads the sign aloud (or shows the screen) to the signer.
2. Signer at rest, hands down. The wearer taps **Listen**, waits for the countdown, and the
   signer signs **once** at a natural pace, then returns to rest.
3. The recorder prints what arrived (frame count, fps, frame size). The operator chooses:
   - **Enter, keep:** the default. Keep it even if the app's answer was wrong or said it
     didn't see hands; those are exactly what the test set measures.
   - **r, redo,** only for signer error (wrong or unfinished sign, started before the window
     opened) or a capture problem (window ended early, app error, glasses disconnected). Type
     the reason.
   - **s, skip,** if the signer doesn't know the sign. Type the reason. It is asked again in the
     next session for this signer and lighting.
   - **q** quits. Ctrl+C also stops; rerunning the same command resumes where it stopped.

**Don't look at the app's result when deciding keep or redo.** The wearer should keep the phone
screen away from the operator, or the operator decides before the result appears. Redoing because
a result looked wrong would remove exactly the hard cases.

## Outputs (outside git, under `$ASL_DATA_ROOT/glasses/store/`)

| File | Contents |
|---|---|
| `<request_id>.npz` | raw Holistic landmarks + frame size for one window (cache format) |
| `index.jsonl` | every stored request (also redone ones): ids, source, fps, frame size, frame count |
| `labels.csv` | kept clips: signer code, file, gloss, lighting, take (a split CSV for `evaluate`) |
| `attempts.csv` | every attempt with keep / redo / skip / quit and the reason |

Nothing here is ever committed or shared beyond the people the consent form names. To delete a
signer's data on request: remove their rows from `labels.csv` and `attempts.csv` and the `.npz`
files those rows name.

## Evaluation (once, after recording is finished)

```bash
cd backend
uv run python -m asl_ml.evaluate --model-dir $ASL_ARTIFACTS_ROOT/models/<model_id> \
  --condition glasses=glasses/store,glasses/store/labels.csv \
  --condition glasses_aspect=glasses/store,glasses/store/labels.csv,aspect=4:3 \
  --reference glasses
```

This reports top-1/top-5 with CIs, coverage and accuracy at the model's τ (from val, unchanged),
and the paired effect of the aspect correction on the same clips. For the report, also give
results per signer (with fluency) and per lighting condition. Filter `labels.csv` by those columns
into separate CSVs and pass each as its own condition. Copy the generated tables into
`docs/results/e4/` with a README of what was run. Compare against the same model's clean and
`glasses_like` numbers on ASL Citizen test signers.
