# PRD Brief: ASL-to-Speech on Meta Oakley Glasses

**Instruction to Claude Code:** Use this brief to write a Product Requirements Document (PRD) for a solo undergraduate AI course project (CS 457, Intro to AI, Boise State, Fall 2026). Treat everything under "Decisions made" as fixed. Treat anything under "Open questions" as something to ask me about or flag as an assumption. Verify every link, repo, and number under "Existing resources" before relying on it; they came from web searches and I have not checked them myself.

---

## 1. Project summary

Build a prototype that recognizes American Sign Language (ASL) signs from the camera of Meta Oakley smart glasses and speaks the result aloud, so a hearing person who doesn't know ASL can understand a signer. The research angle is the **domain gap**: most ASL recognition work uses clean, signer-facing webcam video. This project measures how accuracy changes on low-bitrate, Bluetooth-streamed glasses footage and tests whether augmentation narrows the gap.

## 2. Decisions made

- **Solo project** for now (a teammate exists but is not involved yet).
- **Hardware:** I own Meta Oakley glasses (confirm exact model: HSTN or Vanguard). No display, so any text output goes to the phone screen.
- **Main pipeline:** sign to speech. Hearing non-signer wears the glasses, the camera sees the signer, the phone runs recognition, and text-to-speech plays through the glasses (they act as Bluetooth audio).
- **Vocabulary:** general vocabulary, roughly 250 common signs, drawn from ASL Citizen.
- **Task:** isolated sign recognition (one sign at a time). Not continuous signing.
- **Data plan:** train and validate on public datasets first, then test on a small set of real recordings of consenting, fluent ASL signers made through the glasses. The real recordings are a **test set only**, not training data.
- **Caption mode is a stretch goal only:** speech-to-text (e.g., Whisper) for a Deaf wearer, using off-the-shelf tools.

## 3. Scope

| Tier | Deliverable |
|---|---|
| **Must achieve** | Isolated-sign recognizer on a ~250-sign ASL Citizen subset. Pipeline: MediaPipe Holistic landmarks, then a pose-based model (retrain the released ST-GCN baseline, plus one stronger variant such as a small transformer). Report top-1 and top-5 accuracy on unseen signers. Text-to-speech output. |
| **Core objective 2** | Domain-gap study. Degrade ASL Citizen video (720p, compression, first-person angle), re-extract landmarks, and measure the accuracy drop. Record a small glasses test set from consenting fluent signers and evaluate on it. Test whether augmentation recovers accuracy. |
| **Core objective 3** | Live demo: phone app receives the glasses camera stream via Meta's Wearables Device Access Toolkit, predicts, speaks the result. Report end-to-end latency. |
| **If time allows** | LLM post-processing to turn a sequence of signs into an English sentence. Fingerspelling. Caption mode (speech-to-text) for a Deaf wearer. |
| **Out of scope** | Full continuous ASL translation, facial grammar and non-manual markers, an avatar that signs back, lip reading, any claim of deployment-ready accuracy. |

## 4. Existing resources (verify before use)

**Datasets**
- ASL Citizen: about 83,399 videos, 2,731 signs, 52 signers, collected with consent and compensation (Desai et al., 2023). Raw video, so it can be degraded and re-processed.
- Google ISLR (Kaggle, 2023): 250 signs, landmark data only (MediaPipe Holistic). Cannot be re-rendered. Check competition data-use terms.
- WLASL: 21,083 clips, about 2,000 glosses, 119 signers. Scraped without consent, so avoid as primary data for ethical reasons.
- Sem-Lex: 84k+ consented isolated sign videos.

**Models and code**
- ASL Citizen baselines (I3D, ST-GCN) with released weights and code: github.com/microsoft/ASL-citizen-code. Reported on the full 2,731-sign vocabulary: I3D 63.10% top-1, ST-GCN about 59.5% top-1 on unseen signers. These numbers do **not** transfer to a 250-sign subset, so retrain baselines on the subset and compare against those.
- A 2025 preprint reports a PoseFormer that beats the I3D baseline on ASL Citizen (check the paper before citing).
- OpenHands (AI4Bharat): open-source pose-based sign recognition library with checkpoints for six sign languages, including American.
- Kaggle ISLR winning solutions: public, mostly TensorFlow transformers on landmark embeddings, already converted to TensorFlow Lite for phones.
- SignCLIP (EMNLP 2024): optional. Reviews note weak zero-shot generalization without fine-tuning.
- MediaPipe Holistic for landmark extraction. Runs on a phone.

**Hardware and SDK**
- Meta Wearables Device Access Toolkit (developer preview): phone apps can capture photos or video streams from the glasses. Max 720p at 30 FPS over Bluetooth, and quality drops automatically when bandwidth is limited. Kotlin SDK for Android, Swift package for iOS. Includes a mock device for testing without glasses. Check current docs for Oakley model support and for whether any display features apply.

**Metrics**
- Top-1 and top-5 accuracy on signers unseen in training.
- Accuracy on the glasses test set.
- Latency from sign to spoken word.

## 5. Proposed architecture

Glasses camera, Bluetooth, phone app (Android or iOS, to be decided), MediaPipe Holistic landmarks, sign classifier (on phone via TFLite or on a nearby laptop server), predicted gloss to text, text-to-speech, Bluetooth audio to glasses.

PRD should state the platform decision (Android vs iOS, on-device vs laptop server) and justify it based on my skills and time. Ask me which phone I use.

## 6. Ethics and safety requirements (must appear in PRD)

- Do not position the tool as a replacement for human interpreters.
- Plan to get feedback from Deaf or ASL-fluent people. I can reach out to contacts.
- Misrecognition risk in high-stakes settings (medical, legal, emergency): use confidence thresholds and a "didn't understand" fallback.
- Privacy: glasses record other people. Written consent for all test recordings. Store landmarks instead of raw video where possible.
- Check whether IRB review is needed for collecting recordings from people. I need to ask my instructor, Dr. Xinyi Zhou.
- Prefer consented datasets (ASL Citizen, Sem-Lex) over scraped ones.
- Be honest about known bias: one study of ASL Citizen models found accuracy differed by detected skin tone. Include a fairness check if feasible.

## 7. Hypothesized gap (verify with literature search)

I did not find a glasses-based or egocentric ASL recognizer in my searches, and most work uses signer-facing webcam data. Few papers appear to measure end-to-end latency. Do one targeted search for egocentric or wearable sign recognition before the PRD claims this gap.

## 8. Course context

CS 457 final project proposal rubric (50 points) requires: title, team members, significance, novelty and gap, goals and objectives (one-sentence goal plus 2-3 measurable objectives), methodology and feasibility (how and when, with minimum version, stretch, and scope), course and AI relevance, ethics paragraph, references, and an AI disclosure statement. The PRD should map cleanly onto these so I can reuse it for the proposal. The instructor wants "specific, realistic, and well-scoped" work with measurable outcomes.

## 9. Open questions to resolve in the PRD

1. Exact glasses model (Oakley Meta HSTN or Vanguard).
2. Phone platform (Android or iOS) and whether inference runs on the phone or a laptop.
3. Semester end date and proposal due date, to build a week-by-week timeline.
4. Whether the 250-sign list should follow Kaggle's list or be chosen from ASL Citizen's most frequent signs.
5. Target numbers: what top-1 accuracy and latency count as success for the must-achieve tier.
6. Number of signers and clips for the real-world test set, and whether IRB review applies.

## 10. Requested PRD sections

Problem and users, goals and non-goals, user stories (hearing non-signer, Deaf signer), functional requirements, non-functional requirements (latency, accuracy, privacy), system architecture, data plan, model plan, evaluation plan with success metrics, milestones with minimum and stretch versions, risks and mitigations, ethics section, references, and open questions.
