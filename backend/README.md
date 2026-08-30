# CASE//INTEL — backend

FastAPI service behind the investigation console: an uncertainty-aware case
store, a seven-stage matching pipeline, and the officer-decision endpoints.

**The service ranks and explains. It never asserts an identification.** There is
no code path by which software alone sets an identity on a case.

---

## Run it

```bash
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m app.seed --records 1500 --reset              # fictional corpus
uvicorn app.main:app --reload
```

Docs at http://localhost:8000/docs. **Start with `GET /api/health`** — it reports
which model backends are actually live, so you know before a demo whether you
are on real ArcFace weights and a Gemini key or on the local fallbacks.

Requires Python 3.11+. SQLite by default — zero setup.

### Using PostgreSQL instead

```bash
pip install "psycopg[binary]"
cp .env.example .env          # then set CASEINTEL_DATABASE_URL
python scripts/check_db.py    # confirms the connection before you start
python -m app.seed --records 1500 --reset
```

`.env` holds the password and is gitignored. Keep it that way: a credential
committed once stays readable in git history even after it is deleted, so the
only real remedy is rotating the password.

`scripts/check_db.py` reports what the app will connect to and, on failure,
names the likely cause — service stopped, wrong port, missing database, wrong
credentials or missing driver.

Or run the whole stack in containers:

```bash
docker compose up --build
docker compose exec api python -m app.seed --records 1500 --reset
```

### Optional model backends

```bash
pip install -r requirements-models.txt   # InsightFace ArcFace + sentence-transformers
pip install -r requirements-train.txt --index-url https://download.pytorch.org/whl/cpu
cp .env.example .env                     # add CASEINTEL_GEMINI_API_KEY
python scripts/check_gemini.py           # prove the key actually works
```

Nothing above is required. Every one has a local fallback and the API reports
which is in use.

`/api/health` reports `gemini_configured: true` as soon as a key is *present*.
That is not the same as a key that *works*: with an invalid key, health still
says configured while every call quietly degrades to the fallbacks. So health
also carries `backends.gemini.chat_verified` — true only once a real call has
succeeded on the model now selected — and the dashboard shows an unverified key
in amber rather than rounding it up to green.

`scripts/check_gemini.py` makes real calls and separates the cases —
no key / invalid key / retired model / out of quota / live — naming the specific
cause for each HTTP status. It never prints the key.

### Model names are a preference, not a requirement

Google retires model IDs faster than a hackathon project gets updated. During
development, on a freshly issued key:

* `text-embedding-004` was withdrawn — 404 on every embedding call;
* `gemini-2.5-flash` was still *listed* by ListModels and answered 404 anyway
  ("no longer available to new users"), so a catalogue lookup is not proof;
* the replacement embedding family rejects the `taskType` field its predecessor
  required — a 400 where the old model wanted the opposite.

A hard-coded model name survives none of these. `services/gemini.py` therefore
asks the key what it can reach, prefers the configured name, and substitutes the
nearest equivalent when it cannot — preferring a stable release over a preview
and the same tier over a newer version, because silently promoting `flash` to
`pro` multiplies the cost during a demo. A model that 404s on use is retired and
the next candidate tried, bounded at three attempts. Every substitution is
logged with the setting that would make it explicit:

```
CASEINTEL_GEMINI_MODEL=gemini-3.6-flash
CASEINTEL_GEMINI_EMBED_MODEL=gemini-embedding-001
CASEINTEL_GEMINI_PIN_MODELS=true     # fail instead of substituting
```

Pin them before a demo so the presentation cannot shift underneath you.

**Extraction asks for minimal reasoning effort.** Gemini 3.x flash models
default to `thinkingLevel: "high"`, which is right for open-ended work and wrong
here — pulling four fields out of one sentence is mechanical, and paying for
deliberation on it took a real key past the timeout on every call. The field
name changed between generations (`thinkingLevel` on 3.x, `thinkingBudget` on
2.5, and sending both is a 400), so the model's own version decides which is
sent; a model that rejects the field gets it dropped rather than retired.

A timeout falls through to one alternative model and no further — each attempt
costs the full timeout and a match run is waiting. A single timeout is treated
as a blip; only after three does a model get retired, so one slow afternoon
cannot permanently downgrade the better model.

**Vectors from two different embedding models are never compared.** The same
sentence lands in unrelated coordinate systems, so the cosine between them is
noise wearing the costume of a similarity score — and when the widths happen to
match, nothing in the numbers reveals it. Each stored vector carries the name of
the model that produced it; mismatched pairs are re-embedded or fall back to
lexical. After a model change, bring the corpus forward:

```bash
python scripts/reembed_marks.py --dry-run
python scripts/reembed_marks.py
```

---

## The pipeline

| # | Stage | What it does |
|---|-------|--------------|
| 01 | Data ingestion | Normalises the probe; resolves exact / range / unknown modes |
| 02 | Hard search | Indexed SQL: sex, blood type, time window, geographic box |
| 03 | Attribute filtering | Interval comparison with time-projected ages |
| 04 | Semantic comparison | Identification-mark descriptions via embeddings |
| 05 | Facial comparison | ArcFace embeddings, cosine similarity |
| 06 | Quality adjustment | Image quality caps facial evidence |
| 07 | Confidence ranking | Weighted fusion, shrunk by evidence coverage |

The run then reports the **shape of the result**, because the two outcomes mean
different things. A *concentrated* distribution — a leader standing clear of the
field — is a shortlist worth working. A *distributed* one means the records on
file genuinely do not separate these candidates, so the top position is not a
finding, and a targeted question is generated instead. An officer shown five
candidates within two points of each other should be told that, not left to read
a ranking as a conclusion.

Stage timings in the response are measured and funnel counts are the real
surviving set sizes. Nothing is scripted.

---

## Five decisions worth knowing about

### 1. Unknown is not zero

Every bounded attribute is stored as `(mode, lo, hi)`: exact collapses to
`lo == hi`, unknown is `NULL`. Comparing anything against unknown returns
`None`, not `0.0` — "no evidence" rather than "evidence against". Fusion drops
`None` sources from the weighted mean and reports the resulting **coverage**.

A sparse record scores lower because it carries less evidence, never because a
blank field was read as a mismatch. Every SQL predicate in the hard search is
written so `NULL` cannot exclude a row. This is the property the whole system
rests on, and `tests/test_uncertainty.py` pins it down.

To stop a thin record winning on one lucky attribute, the weighted mean is
shrunk toward neutral in proportion to missing coverage.

Scores are **signed**: `+1` is agreement, `0` is neutral, `-1` is evidence
against, and `None` is still "not recorded". Interval comparison has four cases:

| Relationship | Score |
|---|---|
| One interval contains the other | 0.80 → 1.00, rising as the widths converge |
| Partial overlap | Intersection over Union |
| Disjoint by less than the neutral gap | exactly 0 |
| Disjoint by more | negative, proportional to the excess, saturating at −1 |

The first row is the one that matters most and the easiest to get wrong. An
exact age of 25 against a candidate recorded as 23–27 is *consistent* — there is
no contradiction anywhere in the pair — but Intersection over Union rates it
0.25, penalising a record for the width of the interval the other party chose.
Under plain IoU, reporting precisely is punished by whoever was vaguer.

A near miss scores zero rather than a small positive: estimates are wrong by a
year all the time, and crediting that manufactures signal that is not there.

### 1a. Some fields may only ever help

A name that agrees is corroboration. A name that disagrees is far more likely to
be an alias, a transliteration, a married name or a typing error than a
different person — so it scores exactly the same as no name at all, and the
matcher has no path by which a name removes a candidate. `tests/test_method_spec.py`
measures that equality on a live pipeline run rather than asserting it.

This is why name is a `Bonus` and not a `SourceScore`: an unidentified record
rarely carries one, so an ordinary weighted source would be absent almost always
and would quietly deflate coverage for every candidate. A bonus closes a
fraction of the remaining headroom instead — it can strengthen a case that is
already supported and cannot build one on its own.

Build follows the same logic more weakly: it is one observer's adjective against
another's, years apart, so agreement is worth a little and disagreement is worth
nothing. Blood type is the opposite — it does not change, so a recorded
disagreement is real evidence against.

### 1b. Children are compared against who they would have become

An age recorded in 2019 is projected forward. So is height: a nine-year-old
reported at 132 cm is compared as roughly 156–181 cm seven years later, using
the revised IAP 2015 growth medians for Indian children (WHO standards below age
five). Compared literally, that child's record contradicts their own recovered
record by 33 cm — a saturated penalty on exactly the case the system exists to
solve.

Because individual children vary widely around a population median, the
projected interval is widened by a third of the gain applied and the attribute's
weight decays faster for minors. A long projection is present as evidence and
never decisive.

### 2. Face recognition runs entirely on this machine

No cloud API touches a face — not for detection, not for quality, not for
embedding, not for comparison. A photograph of a missing child is not something
to hand to a vendor, and an image endpoint that quietly uploads evidence is one
policy change away from being unusable. Gemini's role in this project is text
and semantics only.

`app/services/vision.py` is the whole face pipeline behind one client:

```python
client.check_quality(image)             # usable? why not?
client.get_embedding(image)             # 512-D, L2-normalised
client.cosine_similarity(a, b)          # identity similarity
client.compare_faces(image_a, image_b)  # similarity plus both qualities
```

    image -> SCRFD detection -> quality gates -> 5-point alignment (112x112)
          -> ArcFace embedding -> L2 normalisation -> cosine similarity

The backend is InsightFace `buffalo_l`: an SCRFD-10GF detector and `w600k_r50`,
a ResNet-50 trained on WebFace600K with the additive angular margin loss — the
same objective implemented in `core/arcface.py`. The pack downloads once into
`CASEINTEL_FACE_MODEL_ROOT`; after that the machine can be offline permanently.
`tests/test_vision.py` proves it by severing the socket layer and running the
whole pipeline through the hole.

`FaceProvider` is the seam: swapping ArcFace for another model means writing one
class with `detect` and `embed`. Nothing outside that module changes.

**Quality is reported separately from identity**, because they answer different
questions. `compare_faces` returns both:

```json
{"similarity": 0.86, "reference_quality": 0.92,
 "candidate_quality": 0.71, "usable": true}
```

Merging them is how a blurred non-match becomes a confident lead. The gates —
face present, exactly one face, frame size, box size, blur, exposure, pose — are
all settings, because a CCTV-fed index and a passport-photo index do not share a
sensible blur floor.

Embeddings are stored but never serialised: the API returns similarity scores,
never vectors.

### 2a. Facial evidence is weighted by how much it has earned

Two independent scalings apply before facial similarity reaches the ranking:

* **Image quality** — the *lower* of the two image qualities caps the score, and
  then shrinks the *weight* as well, so a poor photograph both scores lower and
  counts for less. A 0.97 cosine off a blurred 80×80 crop is not 0.97 of
  evidence. The weight floor (`CASEINTEL_FACE_QUALITY_FLOOR`) stops it reaching
  zero: weak evidence is not absent evidence, and zero would drop the source out
  of coverage rather than register as thin.
* **Backend reliability** — measured, not assumed. `scripts/calibrate_face.py`
  reports the equal error rate of whichever backend is loaded, and
  `services/face.CALIBRATION` turns that into a weight multiplier.

The bundled fallback descriptor measures **EER 0.47, ROC AUC 0.61** — barely
above chance, which is what an unsupervised descriptor should score. Its
reliability is therefore `0.08`: facial similarity contributes almost nothing
until real ArcFace weights are installed, and `/api/health` and every match
response say so. Dressing up a coin flip as biometric evidence is how an
investigative tool sends officers to the wrong address.

### 3. ArcFace: the loss and the inference are different things

`app/core/arcface.py` has both, deliberately separated:

* `ArcMarginProduct` / `ArcFaceLoss` — the **training** head. Normalises
  embedding and class weights onto a hypersphere, adds angular margin `m` to
  the ground-truth angle, scales by `s`, then softmax cross-entropy. Includes
  the monotonicity guard for `θ + m > π`. Verified against an independent NumPy
  reference in `tests/test_arcface.py` (agreement to 1e-4, margin penalises only
  the target class, `m=0` degenerates to plain scaled cosine).
* **Inference** never touches the loss: take the trained backbone's 512-D
  output, L2-normalise, compare by cosine.

### 4. The NLP layer is provider-agnostic

Nothing in `core/` imports Gemini. The matching engine talks to `NlpClient`
(`app/services/nlp.py`), which exposes exactly three operations:

```python
client.extract_features(text)        # free text -> validated ExtractedFeatures
client.generate_embedding(text)      # text      -> vector (or None)
client.semantic_similarity(a, b)     # two texts -> score in [0, 1]
```

Swapping Gemini for another provider means writing one class satisfying the
`LlmProvider` protocol and passing it to `NlpClient`. No other file changes.

**Model output is validated, not trusted.** Everything the model returns is
parsed through the Pydantic models in `services/nlp_schemas.py` before it can
reach the matcher. Unexpected enum values are normalised (`"SCARRING"` → `scar`,
`"LT"` → `left`); output that cannot be coerced is discarded and the
deterministic extractor supplies the result instead.

**Failure is a normal path, not an exception.** A missing key, timeout, quota
rejection, HTTP 500 or schema violation all resolve the same way: log it, mark
the result `degraded`, return deterministic output. No method raises into the
matching path — verified in `tests/test_nlp.py`, which drives every one of those
failures and asserts a usable result still comes back.

One passage routinely describes several marks, so extraction always returns a
list:

> *"a scar above his left eyebrow and a tattoo of a star on his right forearm.
> He was last seen wearing a blue shirt."*

yields two marks (scar/eyebrow/left, tattoo/forearm/right) plus the clothing,
with or without a key.

### 5. Gemini does language, not identity

Gemini handles structured extraction from free-text marks, text embeddings,
evidence narratives, and image quality / soft-attribute reads.

It does **not** do face identification. It exposes no face-embedding endpoint,
and identifying individuals from photographs is outside its acceptable-use
policy — such prompts get refused. Identity comparison is ArcFace's job. The
narrative endpoint is given scores the deterministic pipeline already computed
and is instructed to phrase them; it cannot change a ranking.

---

## API

| Method | Path | |
|---|---|---|
| `POST` | `/api/cases` | Create a case with uncertainty-aware attributes |
| `GET` | `/api/cases` | Search and filter |
| `GET` | `/api/cases/{id}` | Full record (`id` or case number) |
| `POST` | `/api/cases/{id}/marks` | Add an identification mark (embedded on write) |
| `POST` | `/api/cases/{id}/images` | Upload → quality assessment → face embedding |
| `POST` | `/api/marks/extract` | Free text → structured fields |
| `POST` | `/api/cases/{id}/match` | Run the pipeline |
| `POST` | `/api/matches/{run}/answer` | Fold an officer's answer into the ranking |
| `POST` | `/api/cases/{id}/verify` | Record verify / reject / request-evidence |
| `GET` | `/api/health` | Live backends and counts |
| `GET` | `/api/analytics/*` | Summary, by-state, confidence distribution, map |

Face embeddings are persisted but **never serialised** — the API returns
similarity scores, not biometric vectors.

---

## Tests

```bash
pip install -r requirements-train.txt   # pytest, and torch for the ArcFace tests
python -m pytest -q                     # 107 passed
```

Covering interval semantics and unknown-neutrality, fusion and coverage
shrinkage, quality capping, time projection and weight decay, the ArcFace loss
against its NumPy reference, semantic mark comparison including side conflicts,
adaptive question generation, and the full API flow.

Two bugs the suite caught during development, both left as regression tests:
noise defeating a Laplacian-variance blur metric (`test_noise_cannot_masquerade_as_sharpness`),
and evidence narratives quoting different intervals from the ones actually scored.

---

## Layout

```
app/
  config.py            settings; every model backend optional
  db/models.py         uncertainty-aware ORM
  schemas.py           API contracts
  core/
    uncertainty.py     Interval, exact/range/unknown, comparison
    temporal.py        age projection, attribute weight decay
    geo.py             distance scored against elapsed time
    semantic.py        mark comparison; Gemini → ST → lexical
    arcface.py         ArcFace loss (torch + numpy reference), cosine helpers
    quality.py         noise-robust blur, exposure, resolution, visibility
    fusion.py          weighted fusion, coverage shrinkage, quality cap
    hard_search.py     indexed SQL reduction with funnel counts
    names.py           asymmetric name agreement — may only ever raise a score
    adaptive.py        targeted questions, officer answer folding, distribution shape
    pipeline.py        the seven stages
  core/auth.py         scrypt hashing, HMAC-signed session tokens
  services/
    vision.py          the local face pipeline: detect, quality, embed, compare
    face.py            thin shim over VisionClient, kept for existing callers
    gemini.py          extraction, embeddings, narratives, image description
  synthetic.py         drawn portraits for seeding and tests
  seed.py              fictional corpus
scripts/
  check_db.py          diagnose the database connection
  check_gemini.py      prove the Gemini key is live, not merely present
  compare_faces.py     compare two images locally: quality, similarity, verdict
  create_officer.py    create, list, disable and reset officer accounts
  reembed_marks.py     bring stored vectors onto the current embedding model
  calibrate_face.py    measure EER / AUC, print the calibration entry
  generate-india-geo.mjs   (frontend map geometry — see ../README.md)
```

---

## Data

All seeded data is fictional. No real case, person, name or photograph is
represented. Seed portraits are drawn shapes, not generated likenesses — a
demonstration corpus should not contain invented faces attached to invented
case records.

---

## Officer accounts

```bash
python scripts/create_officer.py --badge KA-INSP-4471 --name "A. Raghunathan" \
    --rank "Insp." --station "Bengaluru City" --state Karnataka
python scripts/create_officer.py --list
```

If the officer table is empty at startup, one account is created and its badge
and one-time password are printed to the log, once. A fixed default password
baked into a shipped product is a back door; this is a bootstrap for an empty
database.

Sign-in returns a signed token; the interface shows the account it belongs to in
the top bar, and shows "Not signed in" when nobody is. Decisions — verifying a
candidate, answering an adaptive question — are attributed to the signed-in
account rather than to a name typed into a form, because a name a user can type
is not attribution.

```
CASEINTEL_AUTH_SECRET=...        # required outside development
CASEINTEL_AUTH_REQUIRED=true     # reject unauthenticated requests entirely
```

**What this is:** scrypt password hashing with per-user salts, constant-time
comparison, HMAC-signed tokens with an expiry, roles, and login auditing. Built
from the standard library — a JWT dependency would buy nothing here.

**What this is not:** there is no refresh-token rotation, no revocation list, no
device binding, no rate limiting on the login endpoint, and no multi-factor
step. A real police deployment needs all of those and an identity provider it
does not own. This stops the service being wide open; it is not a security
posture for live case data.

---

## Before any real deployment

Add per-jurisdiction authorisation (there is none — any signed-in officer sees
every case), rate-limit the login endpoint, encrypt embeddings at rest, put the
media directory behind object storage with signed URLs, and have the retention
and consent model reviewed against the DPDP Act.
