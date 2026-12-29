# SpiralTorch Release Operations

This runbook keeps the PyPI path explicit and auditable. The safe default is a
GitHub Actions dry-run: it validates the signed release wheels and PyPI state
without uploading.

## GPU Replay Publication Gate

On 2026-10-25, the maintainer accepted the
[bounded candidate qualification policy](byte-release-qualification.md).
It supersedes the 2026-10-20 requirement that historical root-cause resolution
must precede every version bump, tag or publication. The historical failures in
[issue #2289](https://github.com/RyoSpiralArchitect/SpiralTorch/issues/2289) remain
unresolved; subsequent passes are not a repair finding.
The issue's intentional closure records the bounded investigation closeout,
not an identified cause or release approval. Its 2026-10-26 maintainer
clarification supersedes the older keep-open wording only.

Publication remains blocked until the fixed final candidate meets that policy,
all platform-wheel gates below, and the explicit artifact publication checks.
Version/tag preparation is not publication approval. Green source CI, an older
wheel or an instrumented replay alone cannot qualify a new wheel. The
[manual hosted replay diagnosis](byte-study-replay.md) remains historical
evidence, not an invitation to extend the investigation indefinitely.

## Release Cadence

Prefer a small release after a coherent, reviewed user-visible milestone rather
than waiting for the whole research roadmap. This is a maintainer checkpoint,
not a timed job or permission to publish an unfinished branch.

1. Close the prerequisite PR stack in parent-first order. Record the exact
   reviewed source SHA and its passing checks; do not tag a working tree or an
   unrelated CI-green revision.
2. Inspect the current PyPI version, existing tags, and GitHub Release state.
   Choose the next unused version. Never reuse a version that was tagged or
   partially published, and never move an existing release tag.
3. Prepare a narrow release PR: synchronize `bindings/st-py/Cargo.toml`,
   `bindings/st-py/pyproject.toml`, and the `spiraltorch-py` entry in `Cargo.lock`.
   Move reviewed items from `bindings/st-py/CHANGELOG.md`'s Unreleased section
   into that version, with API changes, source-only limitations, and validation
   scope. Update this runbook's version examples and the package README version
   together. A version bump is preparation, not evidence of publication.
4. Review and merge that release PR after its checks pass. Verify the merged
   source and tag that exact commit as `v<package-version>`. The official wheel
   workflow installs and tests all three platform wheels and retains the signed
   payload, without automatically attaching or publishing a GitHub Release.
5. Qualify those exact retained wheels under the bounded candidate policy.
   After evidence review, finalize that same signed payload using
   `recover_github_release.yml` and its original tag-push run ID, without a
   rebuild. Run readiness with `--no-clipboard`, then the publish dry-run. Select an
   actual publish method explicitly only after the release assets and package
   metadata agree. Never read a clipboard token merely to inspect readiness.
6. Verify the published wheel hashes and simple-index visibility. Record
   success only after verification; for an uncertain upload, inspect first
   rather than rebuilding, retagging, or re-uploading.

Keep release history in the package changelog, operational commands here, and
API examples in the topic guides. The root README is an entry point, not a
second release runbook. Update `docs/repository-stats.md` independently; its
generated size counts are not a release or performance gate.

## Release Wheel Workflows

- Manual wheel artifact build: `.github/workflows/wheels.yml`
- Official release build + retained signed payload: `.github/workflows/release_wheels.yml`
- Finalize unchanged retained assets: `.github/workflows/recover_github_release.yml`
- Publish existing signed GitHub Release wheels: `.github/workflows/publish_pypi_from_release.yml`
- Release readiness summary: `scripts/release_status.py`
- Safe PyPI token secret setup: `scripts/configure_pypi_token_secret.py`
- Safe publish workflow runner: `scripts/run_pypi_publish_from_release.py`
- Safe manual PyPI publish helper: `scripts/publish_pypi_wheels.py`
- Published-wheel digest verifier: `scripts/security/verify_pypi_release.py`

All wheel jobs share the Rust 1.99.1 / maturin 1.15.0 pins and build-byte
receipts in `tools/wheel_build_provenance.py`. Unqualified original wheels are
retained before smoke execution, under a namespace excluded from publication.
The separate successful-wheel and signed-payload gates remain mandatory.
See [engineering evidence retention](byte-release-qualification.md#preserve-engineering-failures)
for the role distinctions, installation checks and limits. Changing a build
pin is not a historical numerical repair or permission to rerun a failed gate.

Tag builds and ordinary manual builds stop after artifact retention; they do not
publish a GitHub Release or PyPI package. The existing retained-payload finalizer
is the normal route after qualification. Both PyPI paths use the same
manifest-backed wheel validator before any token or trusted-publisher upload.
They run the preflight without a PyPI environment or identity token. Only
the selected upload job enters the environment; only the trusted uploader
can request a PyPI identity token. The upload job fetches the published
wheels again and checks their names and bytes against the preflight digest.
Both routes share an upload lock per tag and recheck version absence.
The legacy direct build/publication path now requires explicit
`finalize_release=true`, a matching `release_tag`, and `publish_pypi=true` for a
PyPI upload. It still waits for verified GitHub Release publication. Do not use
that rebuilding path for an admitted byte-release candidate. A build-only
preflight can still omit the tag. Official release builds
also execute all HF
and Z-Space console entrypoints on Linux, macOS, and Windows after installing
each wheel, so a platform-specific missing runtime payload blocks publication.
They also execute the installed wheel through the Rust-owned runtime protocol
catalog plus generation-evidence, token-periodicity, repetition-plan, and
blinded semantic-review lifecycles before a successful wheel artifact is uploaded. The
stochastic Schrodinger forward/replay/VJP lifecycle is covered by the same
installed-wheel smoke, including complex-state forward and joint VJP replay.
Legacy/versioned DLPack transfers, capsule single-use, explicit copies, and
copy-on-write mutation are also exercised using the installed native wheel.
Protected autograd snapshots, a complete 600-step nonlinear learning fixture,
atomic SGD failure/ownership checks, a 300-step multiclass logits-loss fixture,
and a 400-step affine LayerNorm learning fixture run
on every installed release wheel before successful-wheel upload. This is a mechanics gate,
not a claim about LLM fine-tuning quality.
`tools/smoke_learning_stack.py` additionally exercises the installed native
Sequential forward capture, a 24-update shared-Topos learning loop and exact
weight-only prediction handoff, WaveGate/Elliptic/fractional-history VJPs against
finite differences, and owned typed-buffer transport. It round-trips the
resident Linear/GELU/LayerNorm/Topos plan and eight byte-decoder geometry
routes, including heterogeneous heads and checkpoint schemas v1-v5. It also
checks all eight native byte-corpus study exports, exact-byte request identity,
and CPU-only segment admission/rejection. It does not dispatch a GPU; passing
this portable release smoke is not evidence of real-GPU execution. The same
smoke runs for manual wheel artifacts and PR CI. Its isolated regression also
blocks Torch, NumPy, Transformers, and pytest to check the dependency-light
native route, rather than skipping missing features.
The shared smoke now forbids foreign ML imports before importing SpiralTorch
and checks the installed package's clipped byte-decoder methods and shipped
stub signatures without creating a GPU. CPU-only artifacts still validate the
shipped stubs but do not claim GPU method availability or execution. Standalone
native geometry AdamW learning/resume also runs in both wheel workflows and
their Linux CPython 3.8 gates, not only in source or official-release tests.
On Linux, PR CI and both wheel-build workflows also install the same wheel
under CPython 3.8 and execute the learning-stack smoke before completion or
artifact upload. This does not rebuild Rust or test optional HF dependencies.
Other platform wheels still use their configured Python 3.12 smoke; the Linux
minimum-version gate is not an all-platform/all-version compatibility claim.
The separate source regression simulates the pre-3.10 dataclass signature to
catch unsupported `slots` arguments; simulation alone is not runtime evidence.
Catalog v4 records every normal-admission profile plus
Rust-owned byte/node/depth limits
for serialized Python/WASM surfaces; typed Rust admission has no serialized
budget. Browser object helpers are trusted-local convenience transports and are
not release evidence for hostile-input safety.
Official tag builds require the pushed tag to equal `v<package-version>`
exactly. Manual builds with a non-empty `release_tag` also require
`checkout_ref` to name that same immutable tag, keeping wheel bytes,
compliance manifests, signatures, and publication helpers on one source ref.
Leave both inputs empty for a build-only branch preflight.

### License Metadata Preflight

PR CI and both wheel workflows validate tracked Cargo/Python license metadata
before building wheels:

```bash
python scripts/security/generate_repo_manifest.py --check-only
```

This read-only source check permits local modifications, hashes only license
text and explicitly pinned historical Cargo manifests, and writes no release
manifest. It is not an attestation. Full release manifest generation still
requires a clean tracked tree and hashes its files before signing.

Active crates declare their own license. Three historical reproduction
manifests omitted that metadata; their original bytes and benchmark hashes
must not change. `scripts/security/frozen_benchmark_licenses.json` explicitly
declares the existing project AGPL license for those exact SHA-256 identities
under the root `NOTICE`. The release manifest records this declaration source,
and the catalog itself is tracked and hashed. This is not a directory exemption:
new omissions, changed bytes, conflicting licenses, or publishable crates fail.

The official `v0.4.28` run
([37812035284](https://github.com/RyoSpiralArchitect/SpiralTorch/actions/runs/37812035284))
built all three wheels but failed this license validation in the attach job,
before creating a signed payload. It did not publish to PyPI. Leave that tag
unchanged and use a new version after fixing the source; retained-payload
recovery cannot repair a run that never produced that payload.

### Immutable GitHub Releases

Do not publish an empty release before the official wheel job finishes.
The build only retains its signed payload by default. After qualification and
evidence review, prepare an unpublished draft. The explicit retained-payload
finalizer attaches all signed assets to that draft, verifies their names,
sizes and SHA-256 digests, and only then publishes. An existing draft may be
resumed only when its assets match exactly; published releases are never
overwritten. Tag/source identity is checked again before publication.

Use `gh release create "$TAG" --verify-tag --draft --target "$SOURCE_SHA"`
with explicit title/notes arguments. Never drop `--draft` before assets exist.
Published immutable releases cannot accept new assets. Leave a failed release
and its tag intact, record the failure in its notes, and use a new package
version. In particular, 0.4.26 has no release wheels and was not uploaded to
PyPI; 0.4.27 delivers the same LayerNorm implementation with this sequencing fix.
If an upload or publish response is uncertain, inspect the existing release
before retrying; a notification or failed watcher is not evidence of non-delivery.

### Approved Recovery Inputs

Do not rerun a build/signing job: a fresh signature or manifest timestamp
changes the approved bytes. To finalize an unpublished draft, use the original
`signed-release-payload-<tag>` artifact from the **successful first tag-push run**.
Stop for investigation on a failed or repeated run, missing artifact or draft,
unexpected asset, or published release. The recovery workflow will not create
a replacement draft.

After qualification and review, record these inputs independently:

- `MAIN_SHA`: reviewed recovery workflow commit on main. `SOURCE_SHA`: the
  original release commit. `SOURCE_RUN_ID`: the original tag-push run ID.
- `DRAFT_ID`: the numeric ID of the approved non-prerelease draft with title
  `SpiralTorch <tag>` and target commit set to `SOURCE_SHA`. `NOTES_SHA256`:
  SHA-256 of its exact UTF-8 body, including any final newline.
- `ARCHIVE_SHA256`: SHA-256 of the **original ZIP**, checked against GitHub's
  artifact metadata. `PAYLOAD_SHA256`: SHA-256 of the complete approved asset
  list, including signatures. Sort unique ASCII basenames in byte order and
  concatenate one line per file: lowercase hex SHA-256, two spaces, basename,
  LF. Use 64 lowercase hex characters, without a prefix, for all digests.

Recovery requires a unique source tag push and a single main dispatch titled
`Recover <tag>` in the available Actions history. Incomplete results (including
more than 1,000 matching workflow dispatches) stop the job. Retain the original
run records independently: the API cannot prove the absence of deleted runs
or identify tags in older dispatches without a per-tag title. Check these
records before dispatch and reserve a single operator until publication.
History, source refs, and the original unexpired artifact ID and digest
are rechecked after uploads; this is not an atomic
lock against a competing write between the final check and publication.
The ZIP must expand to at most 256 MiB. Before any upload the workflow verifies
all ten Sigstore bundles against the tag push, not a manual dispatch, in addition
to checking the three wheels' GitHub attestations.

Before the one permitted dispatch, rehearse the read-only checks below from
the reviewed main checkout. Use Python 3.12, Node and an authenticated
`gh` with read access. Set `ARCHIVE` to the retained original ZIP, `REPO` to
the owner/repository, and the digest and source variables from **independent**
approval records. Use a fresh directory, retain the first failure, and do not
submit a recovery if any check fails. No draft or write token is needed here.

```bash
set -euo pipefail
scratch="$(mktemp -d)"
dist="$scratch/retained"
python3.12 -I -m venv "$scratch/check"
check="$scratch/check/bin/python"
"$check" -I -m pip install --retries 0 "sigstore==4.1.*" "requests>=2.32,<3"
"$check" -I -S -B scripts/unpack_release_payload.py "$ARCHIVE" "$dist" "$ARCHIVE_SHA256"
node -e '
  const r = require("./scripts/finalize_github_release.cjs");
  const files = r.collectPayload(process.argv[1]);
  r.assertApprovedLayout(files, process.argv[2]);
  if (r.payloadDigest(files) !== process.argv[3]) throw Error("not approved");
' "$dist" "$TAG" "$PAYLOAD_SHA256"
"$check" -I -B scripts/unpack_release_payload.py verify-signatures "$dist" "$REPO" "$TAG"
find "$dist" -type f -name '*.whl' -print0 > "$scratch/wheels"
count=0
while IFS= read -r -d '' wheel; do
  gh attestation verify "$wheel" --repo "$REPO" --deny-self-hosted-runners \
    --source-digest "$SOURCE_SHA" --signer-digest "$SOURCE_SHA" \
    --source-ref "refs/tags/$TAG" \
    --cert-identity "https://github.com/$REPO/.github/workflows/release_wheels.yml@refs/tags/$TAG"
  count=$((count+1))
done < "$scratch/wheels"
test "$count" = 3
```

This cannot guarantee runner availability or the state of the draft at publish
time. Only after a clean preflight and independent qualification of the same bytes:

```bash
gh workflow run recover_github_release.yml --ref main \
  -f release_tag="$TAG" -f source_run_id="$SOURCE_RUN_ID" \
  -f expected_main_sha="$MAIN_SHA" -f expected_source_sha="$SOURCE_SHA" \
  -f expected_draft_id="$DRAFT_ID" -f expected_notes_sha256="$NOTES_SHA256" \
  -f expected_archive_sha256="$ARCHIVE_SHA256" -f expected_payload_sha256="$PAYLOAD_SHA256"
```

This route downloads the original artifact by ID, checks the ZIP before
extraction, verifies exact-tag provenance of all three wheels, and checks
the payload and draft before uploading. It does not build, regenerate manifests,
sign, or upload to PyPI. An expired/missing artifact or an already-published
release requires inspection, not a silent rebuild or overwrite. This route is
for the current layout of ten signed files and ten bundles; it cannot repair
the published empty 0.4.26 release or missing artifacts from older layouts.

Recovery tooling is pinned to the dispatched workflow commit. A separate
checkout resolves the original release tag; all artifact identity and wheel
provenance checks remain pinned to that original source, never to the newer
tooling revision. This allows fixing the recovery mechanism without moving
the release tag or rebuilding its payload. Draft lookup uses authenticated
release enumeration because the tag lookup endpoint omits unpublished drafts;
final publication rechecks the known release ID.

## Common Variables

```bash
VERSION=0.4.35
TAG="v${VERSION}"
```

## Readiness Snapshot

### 0.4.35 Source Candidate

The source version alone is not a tag, a signed wheel set or an admitted
final candidate. Record the reviewed commits and their original CI and
security/license results. Recheck version availability before tagging.
A local architecture-only
wheel and CPU checks do not replace the three installed-wheel gates or
[bounded qualification](byte-release-qualification.md). Do not republish the
[existing 0.4.33 release](https://pypi.org/project/spiraltorch/0.4.33/).

### 0.4.34 (not published)

The [first build](https://github.com/RyoSpiralArchitect/SpiralTorch/actions/runs/52461881913)
for `c9b760b99f468b82bdd264c7249f9e674ff6f1b8` failed the Linux CPython 3.8
test for tiny checkpoint reads. The test called `tracemalloc.reset_peak()`
before either reader ran. The macOS and Windows jobs passed, but the
signing and publishing jobs did not run. No final candidate was admitted.
Keep the tag unchanged. Do not retry, publish or transfer these artifacts
into the next decision. Repeat the full checks for the new version.

### 0.4.33 Preparation (historical)

For 0.4.33, release prerequisites #2291, #2295, #2296 and #2300 were integrated
in main at `3bab598999eff8b6c67855684ab4f4b3f29eb8a1`.
The first [integration CI](https://github.com/RyoSpiralArchitect/SpiralTorch/actions/runs/40723544222)
passed all ten jobs. #2300 adds build provenance and unqualified-wheel retention;
that engineering success does not qualify final release wheels or recover
historically missing binaries.

The [original release-PR CI](https://github.com/RyoSpiralArchitect/SpiralTorch/actions/runs/40252323265)
at `a09ea19b04acb2092483956375b58898a192276e` remains a failed first attempt.
The refreshed release source requires its own independent review and source
CI/security/license gates; old reviews and later main passes do not replace
those checks. This version change is preparation, not proof of a final wheel,
a GPU qualification result or PyPI publication.

Build and retain the actual Linux/macOS/Windows wheels from the reviewed tag,
then follow the [bounded qualification policy](byte-release-qualification.md)
before finalizing or uploading those same bytes. Keep #2289's historical cause
unresolved; later passes and the TLS refresh do not identify or repair it.

### Native Language Source Integration

On 2026-10-19, PRs #2284 through #2287 were merged parent-first. The resulting
main commit `a4e376b548d1fd8b9fc4ec7c61b90b318ceb0fed` has tree
`df5999a65f20e6955f5be884f10de44381b46ddf`, exactly matching the candidate
qualified by [PR #2287 CI](https://github.com/RyoSpiralArchitect/SpiralTorch/actions/runs/39168206446).
This integrates the native language source; it is not a new published wheel.
The [main push CI](https://github.com/RyoSpiralArchitect/SpiralTorch/actions/runs/39187056630)
also passed, including its real-GPU lane.

The [build-only preflight](https://github.com/RyoSpiralArchitect/SpiralTorch/actions/runs/39187880502)
for qualification head `7ad0c100e9b5beddb224182b728e648d376ac8b8` built and
installed/tested Linux, macOS universal2 and Windows wheels, including actual
CPython 3.8 on Linux. Release attachment and PyPI publication were disabled.
These development artifacts do not qualify later source changes. Separately,
that head's [GPU CI failed](https://github.com/RyoSpiralArchitect/SpiralTorch/actions/runs/39187825231/job/117853890234)
the exact prepared-study SGD comparison. That first failure is retained; a
portable wheel check passing cannot override a numerical failure.

For the next release, qualify the actual three platform wheels under the
[current candidate policy](byte-release-qualification.md). The separately
recorded [GPU resume discrepancy](../python/byte-study-runs.md#exact-resume-qualification)
remains unresolved; later exact passes do not establish its cause or a repair. Do not
publish development wheels labeled 0.4.32, reuse its tag, weaken the comparison,
or describe this integration as general HF/PEFT or full-model fine-tuning.

### Verified 0.4.32 Publication

On 2026-10-18, `v0.4.32` was published from merge commit
`48482a5b1d139d04b9146c132131dd1d558d0cd2`. The immutable
[official wheel run](https://github.com/RyoSpiralArchitect/SpiralTorch/actions/runs/39122773040)
built, installed/tested and attached all three signed platform wheels. The
[publish dry-run](https://github.com/RyoSpiralArchitect/SpiralTorch/actions/runs/39123861810)
passed before the explicit token-based
[publish and index/install verification](https://github.com/RyoSpiralArchitect/SpiralTorch/actions/runs/39123982908).

The version JSON, latest-version JSON and Simple index were checked against
the Release's `wheels.sha256`; all three digests matched. One local cached
readiness response still reported 0.4.31 after CI verification; cache-revalidated
requests confirmed 0.4.32. No second upload was attempted. The public package
is [spiraltorch 0.4.32](https://pypi.org/project/spiraltorch/0.4.32/).

This release contains the fixed affine/Wave native geometry milestone. Later
source-only GPT-2/elliptic/Topos/fractional extensions and native geometry AdamW
are **not** part of these immutable wheel bytes.

### Before the Next Upload

Run this before any publish attempt. It does not print secret values; the
explicit flag also avoids reading the clipboard.

```bash
python scripts/release_status.py \
  --version "$VERSION" \
  --release-tag "$TAG" \
  --expected-wheels 3 \
  --no-clipboard
```

Expected pre-publish shape for `0.4.35`, after the official wheel build, bounded
final-wheel qualification and verified GitHub Release. This is an example, not
an observation that those gates have already passed. The credential reminder
below applies when authentication still needs configuration. Never re-upload
the already-published 0.4.33 wheels as a new candidate.

```text
local_versions ... consistent=yes
github_release ... ready=yes wheels=3/3 wheels_sha256=yes
pypi ... published=no version_present=no
next_action: ... OR configure PyPI Trusted Publishing
```

These are inventory indicators only: `ready=yes` does not verify signatures
or file bytes. `published=yes` means that the project index lists exactly the
expected number of non-yanked wheels with valid digests, not that those
digests match GitHub. The signed payload and both index checks matter.
Do not treat `published=no` alone as proof that the version is unused. It can
also mean fewer than three wheels are visible. If the version already exists
or the index result is unclear, stop and inspect the original publication;
never fill a partial version by skipping existing files. The next step for a
new version is the dry-run, not a token or trusted upload.

## GitHub Actions Dry-Run

The workflow default is `publish_method=dry-run`,
and the PyPI upload and post-upload smoke steps are skipped in that mode.
A successful dry-run is not evidence that the version is unused: an exact
match to the already published wheels can also pass without uploading.
For a new release, require an absent version in a consistent PyPI project
listing **and** a direct HTTP 404 from its version-specific JSON endpoint.
Stop on disagreement, an ambiguous response, or `existing_verified=true`.
Set `REVIEWED_MAIN_SHA` to the full 40-character commit you have reviewed.
Place byte-identical copies of the three original, independently signature-verified
and qualified wheels directly in a fresh directory, not in platform subdirectories.
Set `VERIFIED_WHEELS` to that directory. Do **not** derive the pin from a new
GitHub download or the public checksums alone. The upload workflow compares
bytes against your pin; it cannot establish that you checked their signatures.
From the reviewed repository root, compute the digest of the name/hash set once:

```bash
REVIEWED_WHEEL_SET="$(python -I -S -B - "${VERIFIED_WHEELS:?set the verified wheel directory}" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, str(Path("scripts").resolve()))
from publish_pypi_wheels import discover_wheels, wheel_digests, wheel_set_sha256
print(wheel_set_sha256(wheel_digests(discover_wheels(Path(sys.argv[1])))))
PY
)"
```

Record both pins. Use the same values for the dry-run and publication; do
not substitute a fresh lookup if main or the release assets change while
approval is pending.

```bash
python scripts/run_pypi_publish_from_release.py \
  --version "$VERSION" \
  --expected-main-sha "${REVIEWED_MAIN_SHA:?set the reviewed commit}" \
  --expected-wheel-set "${REVIEWED_WHEEL_SET:?set the verified wheel set}" \
  --publish-method dry-run \
  --watch
```

Confirm the reviewed commit is still the tip of main before dispatch.
The runner preflights local, GitHub Release and PyPI state, then passes
the current main SHA to the workflow. It checks the workflow, tag, method,
commit and first attempt on the run ID returned by that dispatch, not
the latest run. With `--watch` it repeats those checks at completion.
Without it, the receipt confirms submission only. A missing or mismatched
receipt is an ambiguous dispatch, not permission to retry. Record the run ID
and verify terminal success on that ID before proceeding. Use `--print-only`
to inspect the command without dispatching it. Use `--repo OWNER/REPO` to
select the repository explicitly, including for environment secret checks.

## Token Secret Setup

Prefer the `pypi` environment secret so the credential scope matches the
workflow environment. The helper does not echo the token and passes it to
`gh secret set` through stdin, not through shell history.

```bash
python scripts/configure_pypi_token_secret.py --token-source prompt
```

The helper defaults to the `pypi` environment; omitting `--environment` does
not make the secret repository-wide. If the workflow fails with
`publish_method=token requires a PYPI_API_TOKEN`, the selected GitHub
environment cannot see that secret yet.

If the active shell/agent cannot accept an interactive hidden prompt, use a
stdin handoff instead. This keeps the token out of stdout, shell history, and
process arguments while still feeding `gh secret set` through stdin.

```bash
(
  old_stty=$(stty -g)
  trap 'stty "$old_stty"; unset PYPI_TOKEN' EXIT
  printf 'PyPI token for spiraltorch (hidden): '
  stty -echo
  IFS= read -r PYPI_TOKEN
  stty "$old_stty"
  printf '\n'
  printf '%s' "$PYPI_TOKEN" | python scripts/configure_pypi_token_secret.py --token-source stdin
)
```

For non-interactive local automation, use `--token-source env --token-env
PYPI_API_TOKEN` or pipe another secret manager into `--token-source stdin`.
Use `--dry-run` to validate token shape and secret target without storing it.

## Publish Signed Release Wheels

The preferred PyPI path reuses the already-signed GitHub Release wheels.
Use it only after the reviewed source and security/license checks pass, all
three retained wheels and both three-round Metal gates verify, the GitHub
Release matches the signed payload, the dry-run succeeds, and the version
is still unused. Never retry a failed upload from this section.

```bash
python scripts/run_pypi_publish_from_release.py \
  --version "$VERSION" \
  --expected-main-sha "${REVIEWED_MAIN_SHA:?set the reviewed commit}" \
  --expected-wheel-set "${REVIEWED_WHEEL_SET:?set the verified wheel set}" \
  --publish-method token \
  --no-skip-existing \
  --watch
```

The runner refuses `--publish-method token` until the `pypi` environment can see
`PYPI_API_TOKEN`, so a missing secret fails before dispatching an upload run.

Use `--publish-method trusted` only after PyPI Trusted Publishing is configured
for the matching workflow and environment.

## Verify Without Republishing

An upload can finish before pip's index reflects the version. Release JSON and
the [Simple API](https://packaging.python.org/en/latest/specifications/simple-repository-api/)
are checked independently: every expected wheel name and SHA-256 must match.
The readiness verifier uses a monotonic retry budget, caps socket timeouts by
the remaining budget, and retries only temporary availability failures.
Malformed responses, unexpected files, mismatched hashes, yanked release wheels,
authentication failures and TLS certificate failures remain terminal.

The normal publish workflow calls a separate read-only verification job after
upload. To recover from a post-upload check failure, verify the existing release
without giving the job a PyPI token or upload authority:

```bash
gh workflow run verify_pypi_release.yml \
  --ref main \
  -f release_tag="$TAG" \
  -f expected_wheels=3 \
  -f require_latest=true
```

Omit `require_latest=true` when intentionally checking a historical release.
The job waits for the index, writes a version/hash-pinned requirements file,
installs from PyPI with `--require-hashes` in an isolated target, and verifies
the imported native package's path and version. A new index entry cannot
substitute a wheel outside the approved release hashes.
It neither rebuilds nor replaces release assets. A failed import remains a
failure; it is not treated as publication lag.

The availability/hash check can also run locally, without installing anything:

```bash
python scripts/security/verify_pypi_release.py \
  --version "$VERSION" \
  --release-tag "$TAG" \
  --expected-wheels 3 \
  --require-latest \
  --require-simple-index \
  --timeout 240
```

Do not rerun the upload merely because an index-readiness or import check failed.
Keep the failed run as evidence and use the verification-only workflow above.

## Local Dry-Run Or Emergency Manual Upload

Select this alternative **before** any upload, not after a failed workflow.
The local uploader checks a private copy against the original digests after
the prompt and uses those same pins for the PyPI JSON comparison and a
hash-required, wheel-only test install from the public index. The Actions
verifier also checks availability and hashes of the expected wheels in the
Simple API; neither check establishes the absence of unrelated index entries.
The local uploader does not share the GitHub Actions lock. Never start multiple uploaders.
Apply the same qualification, signature, dry-run and review requirements.
Download the release payload into a fresh empty directory and require exactly
three distinct top-level wheels matching the signed manifest. Stop if any
command fails; never reuse an old directory.

```bash
DIST="$(mktemp -d "${TMPDIR:-/tmp}/spiraltorch-${VERSION}.XXXXXXXX")"
gh release download "$TAG" \
  --dir "$DIST" \
  --pattern 'spiraltorch-*.whl' \
  --pattern 'wheels.sha256'
```

Validate wheels, release checksums, unused version, and token shape without
uploading. Use `--token-source none` to skip credential readiness.
With a prompt, require `upload_ready=True`; an invalid token shape can still
give a zero exit status in dry-run mode. This checks format, not permission.

```bash
python scripts/publish_pypi_wheels.py \
  --dist "$DIST" \
  --expected-version "$VERSION" \
  --github-release-tag "$TAG" \
  --expected-wheel-set "${REVIEWED_WHEEL_SET:?set the verified wheel set}" \
  --token-source prompt \
  --require-unused \
  --dry-run
```

Real local upload reads a `pypi-...` token from a hidden prompt, uploads with
twine, verifies PyPI wheel digests, then installs/import-smokes the release.

```bash
python scripts/publish_pypi_wheels.py \
  --dist "$DIST" \
  --expected-version "$VERSION" \
  --github-release-tag "$TAG" \
  --expected-wheel-set "${REVIEWED_WHEEL_SET:?set the verified wheel set}" \
  --token-source prompt
```

Stop on an interrupted upload, a partial version, or an unreadable index.
Keep the first response and compare the public filenames and SHA-256 digests
with the signed manifest. Do not retry individual files or switch upload paths.
For a complete existing release use [Verify Without Republishing](#verify-without-republishing),
not an upload command. A failed upload needs independent review before any recovery.

## Retained-Payload Finalization

Finalize or recover only the original signed payload after qualification and
evidence review. This does not rebuild, resign or overwrite published assets.
Use the [approved recovery inputs](#approved-recovery-inputs) and the single
command there. `SOURCE_RUN_ID` must identify the original successful tag-push
build; it is not a new run or an invitation to repeat a failed candidate.

Missing or expired retained bytes require an explicit new-candidate decision,
not the legacy combined build/publication option. A rebuild is not recovery
and cannot inherit the original wheel's qualification. The existing
publish-from-release dry-run and token/trusted methods above reuse the finalized
wheel bytes without invoking a compiler.

Re-run integrity verification for the recovered release:

```bash
gh workflow run verify-release.yml --ref main -f release_tag="$TAG"
```

Confirm published PyPI wheels are byte-identical to the GitHub Release wheel
manifest. Add `--require-latest` when publishing the current release. The
verifier polls both the version-specific wheel set and PyPI's latest-version
index for up to `--timeout` seconds, covering the short propagation window
where uploaded wheels are visible before the project index advances.

```bash
python scripts/security/verify_pypi_release.py \
  --version "$VERSION" \
  --release-tag "$TAG" \
  --expected-wheels 3 \
  --require-latest \
  --require-simple-index
```

## Trusted Publishing

Trusted publishing is intentionally explicit. For PyPI OIDC, configure the PyPI
publisher for project `spiraltorch` with:

- Owner: `RyoSpiralArchitect`
- Repository: `SpiralTorch`
- Environment: `pypi`
- Workflow file: `publish_pypi_from_release.yml` or `release_wheels.yml`

For the release-wheel reuse workflow, the expected OIDC shape is:

```text
sub=repo:RyoSpiralArchitect/SpiralTorch:environment:pypi
repository=RyoSpiralArchitect/SpiralTorch
workflow_ref=RyoSpiralArchitect/SpiralTorch/.github/workflows/publish_pypi_from_release.yml@refs/heads/main
environment=pypi
```

Choose trusted publishing only if the PyPI-side publisher is already configured.
If the trusted path fails with `invalid-publisher`, stop: the publisher may be
missing or one of those fields may differ. Preserve the original run and
index state. Do not switch to a token or local upload after a failure.
Any recovery needs independent review and fresh authorization.
