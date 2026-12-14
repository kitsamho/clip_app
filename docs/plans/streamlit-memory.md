# Streamlit memory use

## Goal

Reduce baseline and per-interaction memory use so the existing CLIP demo has more headroom on Streamlit Community Cloud.

## Non-goals

Keep the existing CLIP checkpoint, embedding files, and sidebar pages. Leave production deployment for a separate step.

## Constraints

The original checkout had no dependency lockfile. The user approved creating the lockfile and installing the dependencies in an isolated environment for the Python 3.12 trial.

## Acceptance criteria

- The Appendix loads without CLIP or embedding datasets. Other pages request only their own data and share one CLIP model.
- CLIP feature extraction disables gradient tracking.
- Text Clustering reuses a fixed caption projection and transforms new captions into it. The user's marker uses the appended row.
- Image classification retains a bounded RGB image and handles an empty scraped collection. Random selection stays within bounds.

## Approach

Select the Streamlit page before importing its implementation and loading its data. Cache a fixed UMAP fit for Text Clustering. Disable gradient tracking in the shared encoder helpers. Decode and resize the classification source before retaining it in session state.

## Files / areas affected

`clip_app.py`, CLIP feature helpers, Text Clustering page and pipeline, classification sample selection, and the README.

## Verification plan

Exercise sidebar dispatch, a pair of caption submissions against the same reference projection, and image classification sample handling. Review the diff and run a syntax check.

## Test plan

- Before — confirm eager loading, repeated UMAP fitting, and the inclusive random-index bug in the current code.
- Happy path — verify resource use by route, fit reuse, correct marker placement, and bounded image size.
- Sad path — verify empty scraped inputs skip inference and emit a visible warning.
- After — run these checks with lightweight doubles where dependencies are unavailable. Confirm end-to-end behavior with installed dependencies before relying on the patch in production.

## Monitoring plan

For a trial deploy, record process memory after reboot, after repeated caption and image interactions, and with two active sessions. Compare startup and steady-state peaks against the host's available memory and inspect Cloud logs for restarts.

## Risks / open questions

The first Text Clustering visit still fits UMAP. Live media availability and Community Cloud memory use require a trial. Community Cloud requires a supported Python version, and the pinned NumPy 1.22.0 supports Python 3.8–3.10. A fresh deploy needs a compatible set of dependency pins.

## Python 3.12 trial

- Goal and acceptance criteria — resolve compatible dependencies for Python 3.12, launch Streamlit in isolation, and exercise real CLIP inference, both bundled datasets, and the caption projection. Prepare an isolated Cloud trial if deployment access permits.
- Constraints and non-goals — the user approved dependency work in an isolated environment. Respect the managed package age gate, use CPU PyTorch for the trial, and avoid changing the existing deployment.
- Approach and files — use `pyproject.toml` and `uv.lock` for Python 3.12 with an explicit Linux CPU PyTorch source. Read the feature tensors from the Transformers 5 output, use the verified safetensors model revision, and fall back to Rock Archive images when Unsplash declines the request. Skip unavailable search thumbnails.
- Verification and test plan — check resolution for macOS and Linux, run the existing smoke check, run a real local Streamlit session, exercise missing media and repeat caption queries, and compare process memory across page visits.
- Monitoring and risks — keep trial logs and report peak memory with its platform. Community Cloud resource usage requires a cloud trial, and publication requires GitHub and Streamlit access.

## Status

The local Python 3.12 trial passed. The lock synced on Apple Silicon and a Linux dry run selected CPU PyTorch. Streamlit AppTest exercised every page, real CLIP and UMAP, the Rock Archive fallback, and a failed search thumbnail. A separate live-media run rendered the Rock Archive and BBC classification charts and the semantic-search grid. One local test process peaked at 1,322 MiB after repeated captions. Cloud deployment and concurrent Cloud memory use are pending.
