# PRD: GlassSign — Isolated ASL-to-Speech on Oakley Meta HSTN Glasses

| | |
|---|---|
| **Course** | CS 457 Intro to AI, Boise State University, Fall 2026 (instructor: Dr. Xinyi Zhou) |
| **Team** | Jason Do (author: app, server, integration) and an ML teammate (models, data, evaluation; joined 2026-11-14) |
| **Status** | Draft v0.1, 2026-11-07 |
| **Hard deadline** | Final project due **Fri 2026-12-11** (last day of classes) |
| **Source brief** | [`ASL_Glasses_PRD_Brief.md`](./ASL_Glasses_PRD_Brief.md) |
| **API contract** | [`../contracts/openapi.yaml`](../contracts/openapi.yaml) |

> Notation: **[DECIDED]** = fixed by the brief or confirmed by the author. **[ASSUMPTION]** = Claude's proposal, needs confirmation. **[VERIFY]** = could not be fully confirmed during the 2026-11-07 literature/doc check.

---

## 0. Rubric mapping (CS 457 proposal, 50 pts)

| Rubric item | PRD section |
|---|---|
| Title | Header |
| Team members | Header |
| Significance | §1 Problem and users |
| Novelty and gap | §2 Novelty and gap |
| Goal (one sentence) + 2–3 measurable objectives | §3 Goals and non-goals |
| Methodology and feasibility (how, when, minimum, stretch, scope) | §6–§10, §11 Milestones |
| Course and AI relevance | §13 |
| Ethics paragraph | §12 |
| References | §16 |
| AI disclosure statement | §15 |

---

## 1. Problem and users

Most hearing people don't know ASL, and interpreters are not always available. Many short everyday exchanges, like a coffee order, a question at a front desk, or a classmate asking for a pen, happen without an interpreter and fall back on gestures, typing on a phone, or not happening at all. Commodity smart glasses now have an outward-facing camera, speakers, and (as of the Meta Wearables Device Access Toolkit) a developer API. A hearing person can wear them, look at a signer, and hear a spoken guess at what was signed.

This project builds a research prototype of that idea and **measures how well it actually works** on real, low-bitrate glasses footage. Published ASL recognition models are trained and tested almost entirely on clean, signer-facing webcam video.

**Primary user (wearer):** a hearing non-signer wearing Oakley Meta HSTN glasses, paired to an iPhone.
**Primary user (subject):** a Deaf or ASL-fluent signer who chooses to communicate a short sign to the wearer.
**Secondary user (stretch):** a Deaf wearer who wants captions of nearby speech on the phone.

## 2. Novelty and gap

Literature check done 2026-11-07 (targeted search for egocentric/wearable sign recognition):

- **SignGlass** (UIST 2025) and **TransASL** (2023) are glasses-based ASL systems. Both use **custom multi-sensor hardware worn by the signer** (SignGlass: three cameras capturing the wearer's own manual and non-manual markers). [VERIFY: full text was paywalled. Claims are from abstracts and indexes.]
- **ASL Citizen** and the Kaggle ISLR models are trained on signer-facing webcam/phone video.
- We found **no work evaluating an ISLR model on commodity, single-camera, consumer glasses worn by an *observer*** and streamed over Bluetooth at ≤720p with adaptive quality, and few papers report **end-to-end latency**.

Second check, 2026-12-05 (peer-reviewed venues 2022–2026: CVPR, ICCV, ECCV, WACV, NeurIPS, ICLR, ICML, FG, ASSETS, TACCESS, BMVC, the LREC sign-language workshop, SLTAT, ACL, EMNLP, CHI, UIST; abstracts only):

- We found no paper that measures isolated sign recognition from a head-worn or glasses camera of an observer. The nearest work is studio multi-view ISLR (MM-WLAuslan, NeurIPS 2024 D&B; Dinh et al., WACV 2025; Shen et al., ICCV 2025, view synthesis), egocentric hand pose (V-HPOT, WACV 2026; EgoSSA, FG 2026, stereo ASL hand reconstruction), and an egocentric ASL tutor that trains and tests in the same view (CHI 2026).
- We found no paper that studies abstention or threshold transfer for sign recognition. General selective-classification work (NeurIPS 2024, NeurIPS 2025, ICML 2026) is the nearest.
- Write the claim as "we found no prior work", and cite the nearest work above.

**The gap we claim (narrowed after the check):** quantify the *webcam-to-observer-glasses domain gap* for pose-based isolated sign recognition, test whether simulation-based augmentation closes it, and report the end-to-end latency of a working consumer-hardware pipeline. Don't claim to be "the first glasses ASL system". SignGlass and TransASL exist and must be cited.

## 3. Goals and non-goals

**One-sentence goal:** Build and evaluate a prototype that recognizes ~250 isolated ASL signs from Oakley Meta glasses footage and speaks them aloud, and measure how much accuracy is lost moving from webcam to glasses video.

**Measurable objectives** (targets are [ASSUMPTION] and get re-baselined after the Week 2 baseline, see §9):

| # | Objective | Metric | Target |
|---|---|---|---|
| O1 | Isolated-sign recognizer on the ~250-sign subset | Top-1 / Top-5 accuracy on ASL Citizen **test-split signers** (unseen in training) | Best model ≥ 70% top-1, ≥ 90% top-5, and beats the retrained ST-GCN baseline |
| O2 | Domain-gap study | Accuracy drop from clean to each degradation level, and on the real glasses test set. Fraction of the drop recovered by augmentation | Report every condition. Augmentation recovers ≥ 25% of the clean→degraded drop |
| O3 | Live demo on real hardware | End-to-end latency (sign end → speech start) | Median ≤ 1.5 s, p90 ≤ 2.5 s on the laptop-server path over local Wi-Fi |

**Non-goals:** continuous signing / translation; facial grammar and non-manual markers; a signing avatar; lip reading; publishing to the App Store; any claim of deployment-ready accuracy; replacing interpreters.

## 4. User stories

**Hearing non-signer (wearer)**
- US1. As a wearer, I tap **Listen** on my phone, the signer signs one sign, and I hear the English word through my glasses within about 1.5 s.
- US2. As a wearer, when the system isn't confident, I hear "Sorry, I didn't catch that" instead of a wrong word, so I know to ask again.
- US3. As a wearer, I can see the top-3 guesses and their confidence on my phone screen if I want more context.
- US4. As a wearer, if the glasses stream fails, I can switch to the phone's own camera and keep going.

**Deaf / ASL-fluent signer (subject)**
- US5. As a signer, I know when I'm being recorded and recognized, because the wearer's app shows a clear "recognizing" state and no video is stored by default.
- US6. As a signer, I can see the phone screen to check what was recognized and correct it by signing again.
- US7 (stretch). As a Deaf wearer, I can read live captions of a hearing person's speech on my phone.

**Researcher (the author)**
- US8. As the researcher, I can run one command to evaluate any model on any test condition (clean / degraded level / glasses set) and get a results table.

## 5. Functional requirements

| ID | Requirement | Tier |
|---|---|---|
| FR1 | Mobile app connects to Oakley Meta HSTN glasses through the Device Access Toolkit (DAT) and shows a live preview | Must |
| FR2 | **Push-to-recognize**: wearer taps to start a capture window (default 2.5 s max, tap again to end early). Frames are downsampled (≤ 640 px long side by default, up to 1280 px with the glasses' Medium/High resolution setting; ~15 fps, JPEG q≈70) and sent to the server | Must |
| FR3 | Server extracts MediaPipe Holistic landmarks, classifies the sign, and returns top-k glosses with scores (`POST /v1/recognize/frames`) | Must |
| FR4 | If top-1 score < confidence threshold τ, or no hands are detected, the server returns `low_confidence` / `no_hands` and the app speaks a fallback phrase | Must |
| FR5 | App speaks `speak_text` via on-device TTS. Audio routes to the glasses as the Bluetooth audio output | Must |
| FR6 | App shows top-3 guesses, confidence, and status on screen | Must |
| FR7 | Input-source switch: `glasses` / `phone_camera` / `mock` (bundled sample frames, for emulator and CI) | Must |
| FR8 | App reports per-request client timestamps to `POST /v1/telemetry/latency` for the latency study | Must |
| FR9 | Server exposes `GET /v1/health`, `GET /v1/model`, `GET /v1/vocabulary` | Must |
| FR10 | Offline eval CLI: degrade → extract → evaluate, producing top-1/top-5 tables per condition | Must |
| FR11 | `POST /v1/recognize/landmarks` accepts landmark sequences directly (used by tests, by Kaggle-format data, and by the on-device-landmarks stretch) | Must (server), Stretch (client use) |
| FR12 | **Chosen stretch goal.** Always-on listening mode with automatic sign segmentation. The wearer turns it on and off with a toggle; it is off by default on every launch and times out automatically. While it is on, the app streams short overlapping chunks to a server session. The server segments on hand presence and motion, classifies each segment with the isolated model, and returns finished signs as they are found; the app speaks each one. Push-to-recognize stays the default mode. Planned for W4, after E1–E3 and the latency trials | Stretch |
| FR13 | On-device inference (landmarks + classifier on iPhone, TFLite/Core ML). Latency compared with the server path | Stretch |
| FR14 | LLM post-processing: sequence of glosses → English sentence (`POST /v1/sentence`) | Stretch |
| FR15 | Fingerspelling recognition | Stretch |
| FR16 | Caption mode: speech-to-text (e.g., Whisper) shown on the phone for a Deaf wearer | Stretch |

## 6. Non-functional requirements

- **Latency:** see O3. Measured as `tts_start − capture_end` on the client, with server stage timings (`decode_ms`, `landmarks_ms`, `inference_ms`) logged per request.
- **Accuracy:** see O1/O2. Always on signers unseen in training. Never report accuracy on training signers as a headline number.
- **Safety:** fallback phrase below threshold (FR4). τ is chosen on the validation split to hit a target precision (e.g., ≥ 90% precision on accepted predictions) and reported with its coverage.
- **Privacy:**
  - The server processes frames in memory and **does not persist raw frames by default**. Landmark logging is opt-in per session.
  - Glasses test recordings are stored outside git, on an encrypted disk, and deleted at the end of the course unless consent says otherwise.
  - No cloud inference. The server runs on the author's laptop on the local network.
- **Licensing:** ASL Citizen is licensed for non-commercial research only, and the data **and modifications** (including extracted landmarks) can't be redistributed. Never commit dataset files or derived landmarks to the repo.
- **Reproducibility:** pinned dependencies (uv lockfile, npm lockfile), seeded training, configs in version control, results tables generated by script.
- **Cost:** about $99 total (Apple Developer Program). Everything else uses free tiers or local compute, see §10.4.

## 7. System architecture

### 7.1 Platform decision [DECIDED with author, 2026-11-07]

| Decision | Choice | Why |
|---|---|---|
| Mobile framework | **React Native + Expo (dev client), TypeScript** | One codebase for iOS (the author's only phone) and Android (emulator for development). The author develops on Windows. |
| Glasses SDK bridge | Community Expo module **`@chrisgocode/expo-meta-wearables-dat`** (v2.2.0, wraps DAT 1.0). **Fallback:** our own thin Expo native module around Meta's Swift package | Meta ships only native Kotlin/Swift SDKs. The wrapper is unaffiliated and lists Oakley HSTN as "untested" [VERIFY in the Week 1 spike] |
| Demo device | **iPhone + Oakley Meta HSTN (00TM)** | Author's hardware |
| iOS builds | **EAS Build (cloud)** + Apple Developer Program ($99/yr) | No Mac. Installing a cloud-signed build on a physical iPhone needs a paid account |
| Dev loop without hardware | Android emulator on Windows + `mock` frame source + Prism mock server | The iOS Simulator needs a Mac. JS changes hot-reload through the dev client, with no rebuild |
| Inference location | **Laptop server first** (FastAPI + PyTorch, RTX 4060). **On-device is a stretch** | Fast model iteration in PyTorch, no model conversion on the critical path. Clean contract between the mobile and backend workstreams |
| Landmarks | **MediaPipe Holistic** (same family used by ASL Citizen's ST-GCN and the Kaggle data) | Consistency with baselines and datasets |

### 7.2 Pipeline

```
 Oakley Meta HSTN camera
        │  Bluetooth (DAT stream, ≤720p@30, adaptive)
        ▼
 iPhone — Expo app ───────────────────────────────────────────────┐
   frame source: glasses | phone_camera | mock                    │
   push-to-recognize window → downsample (≤640px, ~15fps, JPEG)   │
        │  HTTP multipart, local Wi-Fi / hotspot                  │
        ▼                                                         │
 Laptop — FastAPI server (contracts/openapi.yaml)                 │
   decode → MediaPipe Holistic → normalize/select keypoints       │
   → classifier (ST-GCN | transformer) → top-k + threshold        │
        │  JSON RecognitionResult (+ stage timings)               │
        ▼                                                         │
 iPhone: show top-3, speak `speak_text` via on-device TTS ────────┘
        │  Bluetooth audio
        ▼
 Glasses speakers → hearing wearer
```

### 7.3 Interfaces

- **Mobile ↔ server:** `contracts/openapi.yaml` (OpenAPI 3.1) is the single source of truth. The mobile app uses generated TypeScript types, and the server has contract tests. See `AGENTS.md`.
- **Training ↔ serving:** a model artifact directory `artifacts/models/<model_id>/` with `model.pt` (TorchScript) or `model.onnx`, `labels.json`, and `config.json` (keypoint selection, normalization, frame count). The server loads whatever `ASL_MODEL_DIR` points to.

## 8. Data plan

| Dataset | Use | Notes |
|---|---|---|
| **ASL Citizen** (Desai et al., NeurIPS 2023 D&B) | **Primary** train/val/test | 83,399 videos, 2,731 signs, 52 signers. Official split: 35 train / 6 val / 11 test signers (verified). Raw video, so it can be degraded. Non-commercial research license with no redistribution |
| **Kaggle Google ISLR** (asl-signs, 2023) | Defines the 250-sign vocabulary. Optional extra landmark-level eval | ~100k clips, 21 Deaf signers, landmarks only (MediaPipe Holistic 0.9.0.1). Can't be degraded. [VERIFY competition data-use terms before using for training] |
| **Sem-Lex** | Optional held-out cross-dataset check | Consented. Only if time allows |
| **WLASL** | **Data not used.** WLASL-*trained* third-party weights only, as comparison baselines and as starting weights for fine-tuned comparison models (author exceptions, 2026-11-08) | Scraped without consent. Results are labeled WLASL-trained or WLASL-initialized, and those models are never served or used to initialize a served model |
| **Glasses test set** (ours) | **Test only, never training** | Fluent signers, written consent, recorded through the HSTN + our app. See §8.2 |

### 8.1 Vocabulary [DECIDED: Kaggle ∩ ASL Citizen]

1. Normalize gloss strings from both lists (case, punctuation, ASL Citizen variant suffixes like `X1`/`X2`).
2. Match automatically, then **manually review** ambiguous matches (same English word, different sign).
3. If the intersection is < 250, top up with the most frequent remaining ASL Citizen glosses. Record the final list in `backend/configs/vocab_250.json`, with a source column.

### 8.2 Glasses test set [ASSUMPTION: pending IRB answer]

Protocol and tooling: [`glasses-test-protocol.md`](glasses-test-protocol.md) (2026-11-14).

- **Target:** 3 fluent signers × 50 signs × 2 repetitions (one per lighting condition) ≈ 300 clips. **Minimum:** 2 signers × 30 signs × 2. The 50 signs are a seeded uniform random sample of the 250 (`backend/configs/glasses_signs.json`), not a stratified one, so no sign is chosen by how well the model does on it.
- Recorded with the wearer standing ~1–2 m from the signer, indoors, two lighting conditions.
- Store **landmarks + labels** for analysis: the app's Test-set recording toggle sets `store_landmarks`, the server saves raw landmarks and frame size when started with `ASL_LANDMARK_STORE`, and `python -m asl_ml.glasses record` attaches labels on the laptop without showing predictions. No video is recorded by this pipeline.
- **Gate:** no recording until Dr. Zhou confirms whether IRB review is required (ask by Nov 10). If IRB is required and can't be approved before ~Dec 1, the glasses set becomes **"the author signing, labeled as a non-fluent signer"** plus the simulated degradations. The report must state this limitation clearly.

### 8.3 Degradation pipeline (simulating the glasses domain)

Applied to ASL Citizen test videos, then landmarks re-extracted:

| Axis | Levels |
|---|---|
| Resolution | native → 720p → 480p → 360p |
| Compression | H.264 CRF 23 / 30 / 36 / 42 (ffmpeg) |
| Frame rate | 30 → 15 → 10 fps |
| Viewpoint | perspective warp to mimic an observer at eye height looking slightly down; random crop/offset (signer not centered) |
| Motion | synthetic head-motion jitter (small random affine per frame, smoothed) |

Report each axis on its own, plus a combined "glasses-like" preset calibrated against measured properties of real DAT stream frames (resolution and bitrate logged by the app).

## 9. Model plan

| Model | Role | Notes |
|---|---|---|
| **ST-GCN** (from `microsoft/ASL-citizen-code`, MIT) | Baseline, **retrained on the 250 subset** | Published full-vocab numbers (top-1 59.52%, top-5 82.68%; I3D 63.10% / 86.09%) **don't transfer** to the subset. Report our retrained number as the baseline |
| **Pose transformer** (small, ~2–6M params) | Stronger variant | Inspired by Kaggle ISLR winners and PoseFormer (arXiv 2502.20171, which reports Rec@1 0.751 vs I3D 0.631 on ASL Citizen [VERIFY peer-review status]). Input: hands + pose + lips subset |
| **+ augmentation** variants of the better model | O2 | Landmark-level: rotation, scale, shear, temporal resample, frame drop, hand dropout, Gaussian jitter. Video-level: train on randomly degraded clips from §8.3 |

- **Keypoints:** extract the full Holistic output once per clip and cache it. Models select subsets (the ST-GCN config uses the 27-keypoint OpenHands set; the transformer uses hands + pose + lips).
- **Compute:** local RTX 4060 (8 GB). Pose models train in minutes to hours. Landmark extraction over ~25k clips (250 signs × ~100) is the slow step. Run it in batch early, and again for each degradation level.
- **Re-baselining:** after the Week 2 baseline, revisit the O1 targets and record any change in §17.

## 10. Evaluation plan

### 10.1 Metrics
- Top-1, Top-5 accuracy on ASL Citizen **test signers** (11 unseen signers), with 95% bootstrap CIs.
- Same metrics per degradation level and on the glasses test set.
- **Selective prediction:** coverage vs. accuracy curve and the chosen τ (FR4).
- **Latency:** per-stage server timings + client end-to-end (N ≥ 50 live trials). Report median and p90.
- **Fairness (if feasible):** per-signer accuracy, and accuracy grouped by the demographic metadata released by Atwell et al. (2024), reported as exploratory only. Automated skin-tone estimation is known to be unreliable, so don't make strong claims.

### 10.2 Experiments

| ID | Train | Test | Answers |
|---|---|---|---|
| E1 | clean | clean | O1: baseline vs. transformer |
| E2 | clean | each degradation | O2: size and source of the domain gap |
| E3 | clean + aug | each degradation | O2: does augmentation recover accuracy? |
| E4 | best of E1/E3 | glasses test set | O2: real-world gap |
| E5 | best model | live demo | O3: latency |

### 10.3 Success criteria
Must-achieve is met when O1 is reported (target hit, or the shortfall honestly explained), E2 and E3 tables exist, and a live demo produces speech from a real glasses stream (or from the phone camera if the DAT bridge fails, documented as a deviation).

### 10.4 Cost [checked 2026-11-07]

| Item | Cost |
|---|---|
| Apple Developer Program (needed for EAS-signed builds on a physical iPhone without a Mac) | **$99 / yr** |
| EAS Build free tier (~15 iOS builds/mo, low-priority queue) | $0. Rebuild only when native dependencies change |
| Meta Wearables DAT (developer preview, developer mode) | $0 [VERIFY] |
| Datasets (ASL Citizen, Kaggle ISLR) | $0, research use |
| Compute (local RTX 4060), TTS (on-device), tunnel if needed (cloudflared) | $0 |
| Stretch: LLM sentence post-processing | ≈ $0–2 in API calls, or a local model |

**No-cost alternative to the $99:** borrow a Mac (e.g., a campus lab) and run `npx expo run:ios --device` with a free Apple ID (builds expire after 7 days).

## 11. Milestones (Nov 9 – Dec 11)

| Week | Dates | Backend / ML | Mobile | Gate / output |
|---|---|---|---|---|
| **W1** | Nov 9–15 | Download ASL Citizen. Build vocab list (§8.1). Batch landmark extraction. FastAPI stub serving the contract with fake predictions | Enroll in Apple Developer Program. Expo app + dev client via EAS. **Spike: DAT wrapper on iPhone + HSTN, confirm frames reach JS.** Mock source + Prism mock | **Ask Dr. Zhou re IRB (by Nov 10).** Contract v1 frozen. Go/no-go on wrapper vs. own native module |
| **W2** | Nov 16–22 | Retrain ST-GCN on the subset (E1 baseline). Pose transformer v1. Server loads a real model | Push-to-recognize flow, TTS, top-3 UI, latency telemetry. End-to-end against the real server | First end-to-end demo (phone camera at least). Re-baseline O1 targets |
| **W3** | Nov 23–29 (Thanksgiving, reduced) | Degradation pipeline. Batch re-extraction runs unattended. Augmentation training | Glasses source hardened. Low-confidence UX | E2 table |
| **W4** | Nov 30–Dec 6 | E3, E4 evaluation. Threshold τ. Fairness check if feasible | Latency trials (N ≥ 50). Record glasses test set (if approved) | E3/E4 tables, latency numbers, feedback session with Deaf/ASL-fluent contacts |
| **W5** | Dec 7–11 | Freeze code. Results scripts. Report | Demo video | **Final due Dec 11** |

**Minimum version (if things slip):** ST-GCN + one transformer on clean data, simulated degradation results (E2), live demo with the phone camera, latency measured.
**Stretch, in priority order:** on-device inference (FR13), automatic segmentation (FR12), LLM sentences (FR14), caption mode (FR16), fingerspelling (FR15). Realistically, at most one stretch fits before Dec 11.

## 12. Ethics and safety

This prototype is a research tool for **short, low-stakes exchanges**. It is **not a replacement for qualified human interpreters** and must not be used in medical, legal, emergency, or other high-stakes settings. Isolated recognition of ~250 signs captures only a small fraction of ASL, which is a full language with its own grammar, facial grammar, and non-manual markers that this system ignores. To limit harm from misrecognition, the system stays silent or says "I didn't understand" below a calibrated confidence threshold instead of guessing. Smart glasses record bystanders, so by default the app only captures during an explicit push-to-recognize window, shows a visible recording state, processes frames in memory on a local laptop (no cloud), and does not store raw video by default. The optional always-on listening mode (FR12) is off by default on every launch and turned on explicitly by the wearer. It shows a persistent listening indicator alongside the glasses' capture LED, times out automatically, and keeps landmarks only in a per-session memory buffer that is dropped when the mode is turned off. Because it captures bystanders continuously, it is raised with the instructor as part of the IRB question. Every test recording requires written informed consent from fluent signers, and whether IRB review is required will be confirmed with the instructor before any recording. We train and test on consented datasets (ASL Citizen, optionally Sem-Lex) and deliberately avoid scraped data (WLASL). Prior work found ASL Citizen models perform unevenly across signer groups, including by estimated skin tone (Atwell et al., 2024), so we report per-signer results and, where feasible, an exploratory fairness breakdown, and we state its limits. Feedback from Deaf and ASL-fluent people will be sought on the concept and the demo, and recorded in the final report.

Added 2026-12-05 after the second literature check:

- Deaf-led work criticizes hearing-centered "communication barrier" framing and wearable sign-to-speech devices: Desai et al., *Systemic Biases in Sign Language AI Research* (LREC sign-language workshop 2024), and Suchanek et al., *"I'm not a problem to be solved"* (ASSETS 2026, a signing-glove study that the Deaf researcher stopped). The final report cites both in its motivation and limitations, and does not present the tool as a bridge or a solution.
- Deaf community surveys show where automatic translation is wanted and what accuracy it needs (Tran et al., ASSETS 2023 poster). ML practitioners and Deaf signers rank priorities differently (Kamikubo et al., ASSETS 2025).
- Pose landmarks are not anonymous: Deaf experts and a classifier identified signers from skeletons (LREC sign-language workshop 2024; also EMNLP 2023 Findings). Stored landmarks (`store_landmarks: true`) are personal data, and the report must not call them anonymized.
- The per-group breakdown uses ASL Citizen's released demographics (`asl_ml.signer_groups`, `docs/results/signer_groups/`). The 11 test signers are all Deaf, and only groups with at least 3 signers are reported. Skin tone is not in the released file, so the Atwell et al. skin-tone result is not replicated.

## 13. Course and AI relevance

- **Supervised learning / classification** over spatio-temporal data: graph convolution (ST-GCN) vs. attention (transformer).
- **Distribution shift / domain adaptation:** measuring and mitigating train/test mismatch through data augmentation.
- **Perception pipelines:** pose estimation (MediaPipe) as structured feature extraction.
- **Uncertainty and selective prediction:** confidence thresholds, coverage–accuracy trade-off.
- **Responsible AI:** consent, privacy, fairness auditing, honest limitation reporting.
- **(Stretch) LLMs** as a post-processing language model over gloss sequences.

## 14. Risks and mitigations

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | Community DAT wrapper doesn't expose frames to JS, or fails on HSTN | Med–High | High | W1 spike. Fallback: own Expo native module (Swift), compiled by EAS. Last resort: phone-camera source (FR7) for the live demo, with the glasses domain covered by simulation + recorded clips |
| R2 | No Mac makes native iOS debugging slow, and the EAS free tier caps builds | Med | Med | Keep native code minimal. Use the dev client so JS changes need no rebuild. Batch native changes. Do as much as possible on the Android emulator |
| R3 | IRB required and not approvable before December | Med | Med | Ask by Nov 10. Fallback in §8.2. Simulated degradation still answers most of O2 |
| R4 | Timeline is only ~4.5 weeks, with Thanksgiving inside | High | High | Contract-first parallel worktrees. Minimum version defined (§11). At most one stretch goal |
| R5 | Landmark extraction on ~25k clips × several degradation levels is slow | Med | Med | Start W1. Cache full Holistic output. Run degradations on the test split only (and on the training subset only for video-level augmentation) |
| R6 | Campus Wi-Fi blocks phone↔laptop traffic | Med | Med | Phone hotspot, or a cloudflared tunnel. Server URL configurable in app settings |
| R7 | Bluetooth audio (TTS) conflicts with an active DAT camera session | Low–Med | Med | Test in the W1 spike. Fallback: phone speaker |
| R8 | MediaPipe legacy `solutions.holistic` unavailable for the chosen Python/MediaPipe version | Low–Med | Med | Pin Python 3.12 and a known-good mediapipe version in `uv.lock`. Alternative: the Tasks `HolisticLandmarker` |
| R9 | Gloss mismatch between Kaggle and ASL Citizen lists | Med | Low | Manual review step (§8.1) |
| R10 | Accuracy targets unrealistic | Med | Low | Re-baseline after W2. Report honestly |

## 15. AI disclosure statement (draft)

This PRD was drafted with the help of Claude (Anthropic) via Claude Code, working from a brief written by the author. Claude ran web searches to check the datasets, baselines, SDK details, and the novelty claim, proposed the architecture, timeline, and targets, and flagged unverified claims. All decisions were reviewed and approved by the author. AI coding assistants will also be used during implementation. All experiments, results, and conclusions will be checked by the author, and the final report will disclose AI use.

## 16. References

1. Desai, A., et al. *ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language Recognition.* NeurIPS 2023 Datasets & Benchmarks. https://arxiv.org/abs/2304.05934 · Project: https://www.microsoft.com/en-us/research/project/asl-citizen/ · License: https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/
2. Microsoft. *ASL Citizen baseline code (I3D, ST-GCN), MIT license, weights in releases.* https://github.com/microsoft/ASL-citizen-code
3. Google / Kaggle. *Google – Isolated Sign Language Recognition (asl-signs), 2023.* https://www.kaggle.com/competitions/asl-signs [VERIFY data terms]
4. *Representing Signs as Signs: One-Shot ISLR to Facilitate Functional Sign Language Technologies* (PoseFormer results on ASL Citizen). arXiv:2502.20171. [VERIFY venue]
5. Atwell, K., Bragg, D., Alikhani, M. *Studying and Mitigating Biases in Sign Language Understanding Models.* EMNLP 2024 (main). https://aclanthology.org/2024.emnlp-main.17/
6. *SignGlass: First-Person View Comprehensive and Generalizable ASL Translation Using Wearable Glass.* UIST 2025. https://doi.org/10.1145/3746059.3747782
7. *TransASL: A Smart Glass Based Comprehensive ASL Recognizer in Daily Life*, 2023. [VERIFY full citation]
8. Yan, S., Xiong, Y., Lin, D. *Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition.* AAAI 2018.
9. Selvaraj, P., et al. *OpenHands: Making Sign Language Recognition Accessible with Pose-based Pretrained Models across Languages.* ACL 2022.
10. Lugaresi, C., et al. *MediaPipe: A Framework for Building Perception Pipelines.* 2019. https://developers.google.com/mediapipe
11. Meta. *Wearables Device Access Toolkit documentation.* https://wearables.developer.meta.com/docs/develop/dat · FAQ: https://developers.meta.com/wearables/faq
12. *expo-meta-wearables-dat* (community Expo module, unaffiliated with Meta). npm: `@chrisgocode/expo-meta-wearables-dat`. Coverage: https://mixed-news.com/en/?p=35220
13. Expo. *EAS Build, iOS development builds for devices.* https://docs.expo.dev/tutorial/eas/ios-development-build-for-devices/
14. Kezar, L., et al. *The Sem-Lex Benchmark: Modeling ASL Signs and Their Phonemes.* ASSETS 2023. https://doi.org/10.1145/3597638.3608408
15. Boise State Registrar. *Fall 2026 Academic Calendar.* https://www.boisestate.edu/registrar/boise-state-academic-calendars/fall-2026-academic-calendar/
16. Desai, A., et al. *Systemic Biases in Sign Language AI Research: A Deaf-Led Call to Reevaluate Research Agendas.* LREC-COLING 2024 sign-language workshop. https://aclanthology.org/2024.signlang-1.6/
17. Suchanek, O. J., Schuegerl, V., Spiel, K. *"I'm not a problem to be solved": Trying (and Failing) to research a Signing Glove as a Deaf Person.* ASSETS 2026 (short paper). https://doi.org/10.1145/3797867.3832764
18. Tran, N., Ladner, R. E., Bragg, D. *U.S. Deaf Community Perspectives on Automatic Sign Language Translation.* ASSETS 2023 (poster). https://doi.org/10.1145/3597638.3614507
19. Kamikubo, R., et al. *Exploring Collaboration to Center the Deaf Community in Sign Language AI.* ASSETS 2025. https://doi.org/10.1145/3663547.3746390
20. *Person Identification from Pose Estimates in Sign Language.* LREC-COLING 2024 sign-language workshop. https://aclanthology.org/2024.signlang-1.2/
21. Shen et al. *Cross-View Isolated Sign Language Recognition via View Synthesis and Feature Disentanglement.* ICCV 2025.
22. *MM-WLAuslan: Multi-View Multi-Modal Word-Level Australian Sign Language Recognition Dataset.* NeurIPS 2024 Datasets & Benchmarks.
23. *What Does It Take to Build a Performant Selective Classifier?* NeurIPS 2025.

## 17. Open questions and decision log

**Open**

| # | Question | Owner | Needed by |
|---|---|---|---|
| Q1 | Proposal due date (the brief treats this as a proposal; the final is due Dec 11) | Author | ASAP |
| Q2 | Is IRB review needed for glasses test recordings? | Author → Dr. Zhou | Nov 10 |
| Q3 | Confirm O1/O2/O3 target numbers. **O1 confirmed and met** (see the decision log); O2/O3 pending E2/E3 and the latency trials | Author | After E2/E3 |
| Q4 | Glasses test-set size (§8.2) and which contacts can participate | Author | Nov 22 |
| Q5 | Confirm Kaggle ISLR data-use terms allow academic training use | Author | Before using Kaggle data for training |
| Q6 | Does the community DAT wrapper deliver raw frames to JS on iOS with HSTN? **Answered (glasses spike, 2026-11-14):** not natively (photo loop ~1 fps). A small `patch-package` patch exports stream frames at ~14 fps, and R7 passes. See the decision log | Author (hardware spike) | Done |
| Q7 | Which model is served for E4 and the demo? `transformer-hpl-vidaug-v1` beats `transformer-hpl-v1` on every condition, and the Kaggle-ISLR-1st architecture fine-tuned from its (consented, MIT) Kaggle weights beats both (`docs/results/retrain/summary.md`). It is currently labeled comparison-only, and serving it also depends on Q5. **Answered 2026-12-05 (author): serve `transformer-hpl-vidaug-v1` with τ 0.9530; see the decision log** | Author + ML teammate | Before E4 |
| Q8 | Does the IRB question (Q2) need to cover the ML teammate as study personnel if he records or handles glasses test data? | Author → Dr. Zhou | With Q2 |

**Decided (2026-11-07)**
- Glasses: Oakley Meta HSTN (00TM). DAT lists HSTN as supported.
- Mobile: React Native + Expo, iOS demo device (iPhone), EAS cloud builds, Android emulator for development.
- Inference: laptop server first, on-device as stretch.
- Vocabulary: Kaggle ISLR 250 ∩ ASL Citizen, topped up from ASL Citizen frequency.
- Final deadline: 2026-12-11.
- Server port 8001 (8000 is taken by Docker/WSL on the dev laptop). Contract v1.1.1: adds a `401 unauthorized` response and mock-friendly response examples.
- Data acquisition: `scripts/colab/glasssign_fetch_data.ipynb` pulls the ASL Citizen splits and only the vocabulary subset's videos (about 7.9k clips, using HTTP range requests rather than the full 45.9 GB zip) into the author's Google Drive. The Kaggle ISLR download is limited to the vocabulary files.
- Compute: an HPC with L40S GPUs is available for training and evaluation, in addition to the local RTX 4060.
- E1 (2026-11-07, `docs/results/e1/`): the pose transformer beats the retrained ST-GCN on the unseen test signers, with non-overlapping 95% CIs. **O1 is met, and its targets stand unchanged.** The transformer (`transformer-hpl-v1`) is the model carried into E2/E3, the glasses set, and the live demo. τ chosen on val does not hold its precision on the test signers; temperature scaling on val is the fix.
- Vocabulary (2026-11-07): `backend/configs/vocab_250.json`, built by `asl_ml.vocab`. It has 171 exact matches, 37 multi-variant signs (most frequent variant kept), 12 synonym matches reviewed by the author (`vocab_manual_matches.json`), and 30 frequency top-ups.
- Degradation `glasses_like` preset: calibrated from Meta's DAT stream specs plus one author-recorded HSTN clip at a normal signing distance (framing only; calibration-only, never test data). It assumes a 360 px short side and 15 fps until the glasses spike reports the real upload resolution and fps. `res720`/`res480` are skipped in E2 because ASL Citizen clips are already 640×480.
- Stretch goal: FR12, as a toggleable always-on listening mode with server-side segmentation (decided by the author 2026-11-07). Needs an additive contract change (v1.2.0, session endpoints). It is evaluated on sequences built by joining 2–4 ASL Citizen test clips from the same signer, scoring both segment boundaries and sign accuracy. Limits to state in the report: it assumes deliberate signing with pauses, does not handle coarticulation in fluent signing, and does not cover grammar or fingerspelling.
- External baselines (2026-11-08): evaluate pre-trained models locally on the same ASL Citizen test clips, restricted to the signs each model shares with our vocabulary. Kaggle ISLR 1st place (`model.tflite`, MIT; consented data), ASL Citizen's released I3D/ST-GCN (MIT; consented), and, as an author-approved exception, WLASL-trained OpenHands ST-GCN/SL-GCN and WLASL I3D (labeled as such). Comparison only: these never train, initialize, or tune a served model. Video models (I3D) are run on clean and `glasses_like` only.
- Retrained baselines (2026-11-08, author decision): to separate architecture from training data, each baseline architecture is also trained on the same ASL Citizen train split and video augmentation as `transformer-hpl-vidaug-v1`, both from scratch and fine-tuned from its published weights. Fine-tuning from WLASL-trained weights is an author-approved exception; those results are labeled WLASL-initialized and the models are never served.
- E2 (2026-11-08, `docs/results/e2/`): `glasses_like` costs ~22 points top-1 for both models, far more than any single factor. Temperature scaling did not close the τ gap, so τ is now picked on val for **95%** precision (about 93% on test signers).
- Glasses spike (2026-11-13/14, `mobile/docs/glasses-spike.md`), **answers Q6**: the photo loop gave ~1 fps, so the wrapper is patched (`patch-package`) to export stream frames to JS. That gives ~14 fps at `low`/15 fps; `medium` or 30 fps did not help (~6 and ~13 fps), consistent with a bandwidth-limited Bluetooth link. R7 passes: speech plays through the glasses. Sessions must wait for `started` before the camera is attached. A failed stream drops its session. Folded glasses are detected from the device's hinge state.
- Capture window (2026-11-14): Settings offers 2.5 s (FR2 default) or 5.5 s. Comparisons use one setting per batch, because the window length is not recorded per trial.
- **Frame shape (2026-11-14, `docs/results/aspect/`)**: MediaPipe x/y are per-axis fractions, so the glasses' portrait frames squash vertical geometry ~2.4× relative to ASL Citizen's 640×480 (99.6% of train clips). Re-distorting 4:3 test clips to 360×640 geometry costs −35.7 points top-1 (`transformer-hpl-v1`) and −30.7 (`vidaug`). `correct_aspect` (`ASL_ASPECT_REF=4:3`) rescales y from each frame's real size. It has no free parameter and leaves 4:3 input unchanged. **Decided:** it is on by default for serving, and glasses results are reported with and without it. The `glasses_like` preset and vidaug training kept landscape geometry, so E2/E3 understate the real gap. A portrait-geometry condition and aspect-correct training are on the ML backlog (`docs/ML_GUIDE.md`).
- **FR12 built (2026-11-14, `docs/results/fr12/`)**: contract 1.2.0 (session endpoints), a rule-based segmenter on hand presence and smoothed hand speed (durations in ms, so it works at any frame rate), with thresholds tuned on val signers only (`backend/configs/segmenter.yaml`), and an app "Always listening" toggle (off at launch, indicator, 2-minute auto-stop, queued speech). On joined ASL Citizen test sequences, segmentation raises the gloss error rate from 18.3% to 25.2% (`transformer-hpl-v1`) and from 15.7% to 22.9% (vidaug), compared with perfect boundaries. Segment F1 is 82.8% on val but 69.6% on test. ASL Citizen clips start and end with hands down, so the joins contain natural pauses, which makes them easier than conversation. A live stream view in the debug window shows the segmenter's state. Still to test on the glasses: continuous 2-minute streaming over Bluetooth.
- Team (2026-11-14): an ML teammate joined. Ownership is shared, and work goes through branches and pull requests (AGENTS.md). Other datasets and models are open to him, provided the license allows the use and the signers consented. Each new dataset is logged here before training on it.
- Landmarks: MediaPipe 0.10.21 with the legacy `solutions.holistic` API (Python 3.12). The server will reuse one warm Holistic instance instead of creating one per request, because per-request setup cost about 0.3 s against the O3 latency budget (planned for W3).
- **Full vocabulary (2026-11-15, author decision):** an additional model is trained on all 2,731 ASL Citizen glosses (`backend/configs/vocab_full.json`, built by `asl_ml.vocab --all`; each gloss variant is its own class, the dataset's own protocol). Landmarks for all ~83k clips come from `asl_ml.fetch_full`, which range-reads each clip from Microsoft's zip, extracts full Holistic landmarks into the same cache (now with `frame_size`), and deletes the video, so no videos are stored. Same dataset and license as before (ASL Citizen, non-commercial research). **The 250-sign model stays the headline for E1–E4**, so the Kaggle comparisons hold. The full-vocab model is reported alongside it, and whether to serve it is part of Q7. Auto-generated English names (e.g. `lickenvelope`) need review before they are spoken.
- **Fingerspelling dataset (2026-11-15, author decision, stretch; deferred the same day, nothing downloaded):** FSboard (Google/DPAN; arXiv 2407.15806; Kaggle `googleai/fsboard`). License CC BY 4.0. Consent basis: 147 paid Deaf signers who consented to their videos being published for a public dataset, with identifiable faces. Splits are signer- and phrase-disjoint (117/15/15 signers). Its terms ask that faces be blurred in any published example and that no one try to identify signers. The videos are portrait phone selfie video (about 1944×2592), so record frame shape as for any new dataset. Storage follows CC BY 4.0, but data still stays outside the repo (AGENTS.md).
- **Full-vocabulary results (2026-11-16, `docs/results/full_vocab/`)**: `transformer-hpl-full-v1` (v1 recipe, 2,731 signs) gets 63.8% top-1 on all test signers' clips, but answers on only 25% of them at 95% val precision. On the 250 signs' test clips, scoring only those 250 signs, it is +1.5 points over v1 (CI +0.3 to +2.8). With its own 2,731-way output it is −16.1 points (CI −17.8 to −14.5), because outside signs now compete. The 250-sign model stays the headline. Serving the full model is part of Q7.
- **Merged-variant vocabulary (2026-11-17, author request; `docs/results/full_vocab/`)**: an extra full-vocabulary model with ASL Citizen variants merged into one class per base gloss (SAIL1 + SAIL2 -> SAIL; 2,300 classes, `asl_ml.vocab --all --merge-variants`), since variants speak the same English word. Test top-1 66.3% (vs 63.8% for 2,731 classes) and 30% coverage at 95% val precision (vs 25%). The 2,731-class protocol stays the one reported against the ASL Citizen baselines; the 250-sign model stays the served headline. Full-vocabulary training now uses 2 DataLoader workers (~21x faster epochs, same results).
- **Portrait condition and aspect-aware training (2026-12-05, `docs/results/aspect_train/`)**: `glasses_like_portrait` (frames padded to 9:16 before the glasses-like warp) costs vidaug-v1 43 points top-1 without correction and 7 with `ASL_ASPECT_REF=4:3` (77.2%). Training on portrait clips (`vidaug-portrait-v1`) matches vidaug-v1 once corrected; adding random frame shape and 3D view augmentation (`vidaug-aspect-v1`) is 5.8 points worse corrected. **Keep the server-side correction; neither new model is a serving candidate.** A τ chosen on clean + glasses-like val sets (vidaug-v1, MSP, signer-robust rule: 0.9530) keeps ≥ 95% precision on clean, `glasses_like` and corrected portrait test conditions (coverage 61%, 44%, 51%); the clean-val τ does not (86% on `glasses_like`). No new dataset.
- **Served model (2026-12-05, author decision, answers Q7)**: `transformer-hpl-vidaug-v1` replaces `transformer-hpl-v1`. It is better on every test condition (`docs/results/e3/`, `docs/results/aspect_train/`) and is already a servable artifact. Its `confidence_threshold` is 0.9530: MSP, signer-robust rule, chosen on clean + `glasses_like` + corrected-portrait val, which keeps ≥ 95% test precision on all three conditions. The score is still MSP, so the contract is unchanged. Kaggle-ISLR-1st stays a comparison model (export and Q5 open). The previous config is kept beside the artifact as `config.before-shift-tau.json`.
- **Model choice on the phone (2026-12-06, author decision; `docs/results/onnx_export/`)**: the app's Settings offer three phone models for push and always-listening recognition: the served `transformer-hpl-vidaug-v1` (fp32 or int8), `transformer-hpl-v1` (webcam video only), and `kaggle-islr-1st-ft-vidaug-v1`. This lifts the 2026-11-08 comparison-only rule for that one Kaggle model, on the phone only: it starts from the Kaggle ISLR 1st weights (MIT; Google's consented ISLR data; no WLASL) and is fine-tuned on ASL Citizen with the degraded-video augmentation. The laptop server still serves only `transformer-hpl-vidaug-v1`, and the artifact keeps `comparison_only` so the server refuses it. Settings also let the user set the confidence threshold (0.5 to 0.95), or keep each model's own τ (0.953, 0.810, 0.407); each default τ was chosen on val for 95% precision, but only the served model's with the signer-robust rule on webcam, glasses-like and portrait video; the other two used webcam val only, so their precision on glasses video can be lower. All results tables still come from the served model.
