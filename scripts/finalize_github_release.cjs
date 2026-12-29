"use strict";

const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");

function assertDraft(release, tag) {
  if (release.tag_name !== tag || release.draft !== true || release.immutable === true) {
    throw new Error("Refusing to mutate a published or mismatched release; use a new version.");
  }
}

async function getRelease(github, repo, tag) {
  try {
    return (await github.rest.repos.getReleaseByTag({ ...repo, tag })).data;
  } catch (error) {
    if (error.status !== 404) throw error;
  }
  // The tag endpoint exposes published releases, not drafts. Enumerate with
  // authenticated access before treating a 404 as an absent release.
  const matches = (await github.paginate(github.rest.repos.listReleases, {
    ...repo, per_page: 100,
  })).filter((release) => release.tag_name === tag);
  if (matches.length > 1) throw new Error("Ambiguous release identity for tag.");
  return matches[0] || null;
}

async function preflight({ github, repo, tag }) {
  const release = await getRelease(github, repo, tag);
  if (release) assertDraft(release, tag);
  return release;
}

function recoveryApproval(env) {
  const approval = {
    main: env.EXPECTED_MAIN_SHA, source: env.EXPECTED_SOURCE_SHA,
    draft: env.EXPECTED_DRAFT_ID, archive: env.EXPECTED_ARCHIVE_SHA256,
    notes: env.EXPECTED_NOTES_SHA256, payload: env.EXPECTED_PAYLOAD_SHA256,
    run: env.SOURCE_RUN_ID, dispatch: env.GITHUB_RUN_ID, tag: env.RELEASE_TAG,
  };
  const valid = (value, pattern) => typeof value === "string" && pattern.test(value);
  if (env.GITHUB_EVENT_NAME !== "workflow_dispatch" || env.GITHUB_REF !== "refs/heads/main" ||
      env.GITHUB_RUN_ATTEMPT !== "1" || env.GITHUB_SHA !== approval.main ||
      ![approval.source, approval.main].every(v => valid(v, /^[0-9a-f]{40}$/)) ||
      ![approval.archive, approval.notes, approval.payload].every(v => valid(v, /^[0-9a-f]{64}$/)) ||
      ![approval.draft, approval.run, approval.dispatch].every(
        v => valid(v, /^[1-9][0-9]*$/) && Number.isSafeInteger(Number(v))) ||
      !valid(approval.tag, /^v[0-9]+\.[0-9]+\.[0-9]+$/)) {
    throw new Error("Recovery requires the first dispatch on the approved main and exact source, draft and digests.");
  }
  return Object.freeze(approval);
}

function assertApprovedDraft(release, approval) {
  if (!release || release.id !== Number(approval.draft) || release.prerelease !== false ||
      release.target_commitish !== approval.source || release.name !== "SpiralTorch " + approval.tag ||
      typeof release.body !== "string" ||
      crypto.createHash("sha256").update(release.body).digest("hex") !== approval.notes) {
    throw new Error("Missing or changed approved draft.");
  }
  assertDraft(release, approval.tag);
}

async function checkRecoverySource({ github, repo, tag, sourceSha, approval }) {
  if (tag !== approval.tag || sourceSha !== approval.source) {
    throw new Error("Recovery source is not the approved tag and commit.");
  }
  for (const [ref, expected] of [["refs/heads/main", approval.main], ["refs/tags/" + tag, sourceSha]]) {
    const { data } = await github.rest.repos.getCommit({ ...repo, ref });
    if (data.sha !== expected) throw new Error("Recovery ref changed: " + ref);
  }
}

async function assertUniqueRuns(github, repo, approval) {
  const { data: pushes } = await github.rest.actions.listWorkflowRuns({
    ...repo, workflow_id: "release_wheels.yml", event: "push", branch: approval.tag, per_page: 100,
  });
  const [build] = pushes.workflow_runs;
  if (pushes.total_count !== 1 || pushes.workflow_runs.length !== 1 ||
      build.id !== Number(approval.run) || build.run_attempt !== 1 ||
      build.head_branch !== approval.tag || build.head_sha !== approval.source ||
      build.event !== "push" || build.status !== "completed" || build.conclusion !== "success") {
    throw new Error("Expected a unique approved tag push.");
  }

  // The filtered endpoint is capped at 1,000 runs. Never rely on a partial history.
  const history = new Map();
  let total;
  for (let page = 1; page <= 10; page++) {
    const { data } = await github.rest.actions.listWorkflowRuns({
      ...repo, workflow_id: "recover_github_release.yml", event: "workflow_dispatch",
      branch: "main", per_page: 100, page,
    });
    total ??= data.total_count;
    if (!Number.isSafeInteger(total) || total < 1 || total > 1000 || total !== data.total_count ||
        data.workflow_runs.length !== Math.min(100, total - history.size)) {
      throw new Error("Changed or incomplete recovery history.");
    }
    for (const run of data.workflow_runs) {
      if (!Number.isSafeInteger(run.id) || history.has(run.id) ||
          typeof run.display_title !== "string" || !run.display_title.trim()) {
        throw new Error("Invalid or incomplete recovery history.");
      }
      history.set(run.id, run);
    }
    if (history.size === total) break;
  }
  const selected = [...history.values()].filter(r => r.display_title === "Recover " + approval.tag);
  if (history.size !== total || selected.length !== 1 || selected[0].id !== Number(approval.dispatch) ||
      selected[0].run_attempt !== 1 || selected[0].event !== "workflow_dispatch" ||
      selected[0].head_branch !== "main" || selected[0].head_sha !== approval.main) {
    throw new Error("Expected a unique approved recovery dispatch.");
  }
}

async function recoveryArtifact({ github, repo, tag, sourceSha, runId, approval }) {
  if (!/^[1-9][0-9]*$/.test(String(runId)) || !Number.isSafeInteger(Number(runId))) {
    throw new Error("Invalid source run id.");
  }
  const { data: run } = await github.rest.actions.getWorkflowRun({
    ...repo, run_id: Number(runId),
  });
  if (run.path !== ".github/workflows/release_wheels.yml" || run.event !== "push" ||
      run.head_branch !== tag || run.head_sha !== sourceSha || run.status !== "completed") {
    throw new Error("Recovery requires a completed official tag-push build at the exact source.");
  }
  if (approval) {
    await checkRecoverySource({ github, repo, tag, sourceSha, approval });
    assertApprovedDraft(await preflight({ github, repo, tag }), approval);
    if (run.id !== Number(approval.run) || runId !== approval.run ||
        run.run_attempt !== 1 || run.conclusion !== "success") {
      throw new Error("Expected the approved successful first build.");
    }
    await assertUniqueRuns(github, repo, approval);
  }
  const artifacts = await github.paginate(github.rest.actions.listWorkflowRunArtifacts, {
    ...repo, run_id: Number(runId), per_page: 100,
  });
  const matches = artifacts.filter((item) => item.name === "signed-release-payload-" + tag);
  if (matches.length !== 1 || matches[0].expired ||
      !/^sha256:[a-f0-9]{64}$/.test(matches[0].digest || "")) {
    throw new Error("Expected one retained, unexpired signed payload with a SHA-256 digest.");
  }
  if (approval && (matches[0].digest !== "sha256:" + approval.archive ||
      matches[0].expired !== false || !Number.isSafeInteger(matches[0].id) || matches[0].id < 1)) {
    throw new Error("Retained archive differs from the approval.");
  }
  return matches[0];
}

function collectPayload(dist, expectedWheels = 3) {
  const files = new Map();
  function visit(directory) {
    for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
      const filename = path.join(directory, entry.name);
      if (entry.isDirectory()) {
        visit(filename);
      } else {
        if (!entry.isFile() || files.has(entry.name)) {
          throw new Error("Payload contains a symlink, special file, or duplicate basename.");
        }
        const bytes = fs.readFileSync(filename);
        files.set(entry.name, {
          filename,
          size: bytes.length,
          digest: "sha256:" + crypto.createHash("sha256").update(bytes).digest("hex"),
        });
      }
    }
  }
  visit(dist);
  const manifest = files.get("wheels.sha256");
  if (!manifest) throw new Error("Missing wheels.sha256.");
  const wheels = new Map([...files].filter(([name]) => name.endsWith(".whl")));
  const seen = new Set();
  for (const line of fs.readFileSync(manifest.filename, "utf8").trim().split(/\r?\n/)) {
    const match = /^([a-f0-9]{64})  (\S+\.whl)$/.exec(line);
    if (!match || seen.has(match[2]) || wheels.get(match[2])?.digest !== "sha256:" + match[1]) {
      throw new Error("Wheel checksum manifest does not match the payload.");
    }
    seen.add(match[2]);
  }
  if (seen.size !== expectedWheels || wheels.size !== expectedWheels) {
    throw new Error("Unexpected release wheel count.");
  }
  for (const name of files.keys()) {
    if (!name.endsWith(".sigstore.json") && !files.has(name + ".sigstore.json")) {
      throw new Error("Missing Sigstore bundle for " + name);
    }
  }
  return files;
}

function assertAssets(assets, files, complete) {
  const seen = new Set();
  for (const asset of assets) {
    const expected = files.get(asset.name);
    if (!expected || seen.has(asset.name) || asset.state !== "uploaded" ||
        asset.size !== expected.size || asset.digest !== expected.digest) {
      throw new Error("Remote asset mismatch; refusing to replace or publish: " + asset.name);
    }
    seen.add(asset.name);
  }
  if (complete && seen.size !== files.size) throw new Error("Release assets are incomplete.");
  return seen;
}

function payloadDigest(files) {
  const hash = crypto.createHash("sha256");
  for (const name of [...files.keys()].sort()) {
    if (!/^[A-Za-z0-9_][A-Za-z0-9_.+-]*$/.test(name)) throw new Error("Invalid asset name.");
    hash.update(files.get(name).digest.slice(7) + "  " + name + "\n");
  }
  return hash.digest("hex");
}

function assertApprovedLayout(files, tag) {
  const expected = [
    "wheels.sha256", "wheels.sha512", "spiraltorch-repo-license-manifest.json",
    "spiraltorch-compliance-seal.json", "spiraltorch-" + tag + "-manifest.json",
    "spiraltorch-" + tag + "-license-report.json", "spiraltorch-" + tag + "-sbom.cdx.json",
    ...[...files.keys()].filter(name => name.endsWith(".whl")),
  ];
  if (expected.length !== 10 || files.size !== 20 ||
      expected.some(name => !files.has(name) || !files.has(name + ".sigstore.json"))) {
    throw new Error("Recovery requires all ten signed assets and ten matching bundles.");
  }
}

async function finalize({ github, repo, tag, sourceSha, dist, approval, artifactId }) {
  // Validate locally before making any remote mutation.
  const files = collectPayload(dist);
  if (approval) assertApprovedLayout(files, tag);
  if (approval && payloadDigest(files) !== approval.payload) {
    throw new Error("Retained payload does not match the reviewed assets.");
  }
  const checkSource = async () => {
    if (approval) {
      // Re-read the run, archive, draft, history and refs after the upload too.
      const current = await recoveryArtifact({
        github, repo, tag, sourceSha, runId: approval.run, approval,
      });
      if (String(current.id) !== artifactId) throw new Error("Retained archive ID changed.");
      return;
    }
    const { data } = await github.rest.repos.getCommit({ ...repo, ref: "refs/tags/" + tag });
    if (data.sha !== sourceSha) throw new Error("Release tag changed or does not match the build.");
  };
  await checkSource();
  let release = await preflight({ github, repo, tag });
  if (approval) assertApprovedDraft(release, approval);
  if (!release) {
    release = (await github.rest.repos.createRelease({
      ...repo, tag_name: tag, target_commitish: sourceSha, draft: true,
      name: "SpiralTorch " + tag,
      body: "Signed release wheels built from " + sourceSha + ".",
    })).data;
  }
  assertDraft(release, tag);
  const listAssets = () => github.paginate(github.rest.repos.listReleaseAssets, {
    ...repo, release_id: release.id, per_page: 100,
  });
  const existing = assertAssets(await listAssets(), files, false);
  for (const [name, file] of files) {
    if (existing.has(name)) continue;
    const data = fs.readFileSync(file.filename);
    if ("sha256:" + crypto.createHash("sha256").update(data).digest("hex") !== file.digest) {
      throw new Error("Asset changed before upload: " + name);
    }
    await github.rest.repos.uploadReleaseAsset({
      ...repo, release_id: release.id, name,
      headers: { "content-type": "application/octet-stream" },
      data,
    });
  }
  assertAssets(await listAssets(), files, true);
  const { data: latest } = await github.rest.repos.getRelease({
    ...repo, release_id: release.id,
  });
  if (!latest || latest.id !== release.id) throw new Error("Release identity changed.");
  assertDraft(latest, tag);
  if (approval) assertApprovedDraft(latest, approval);
  await checkSource();
  // Publish last, without changing target_commitish or retrying an ambiguous write.
  return (await github.rest.repos.updateRelease({
    ...repo, release_id: release.id, draft: false,
  })).data;
}

module.exports = {
  assertDraft, assertAssets, collectPayload, preflight, recoveryArtifact, finalize,
  assertApprovedLayout, recoveryApproval, payloadDigest,
};
