"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const crypto = require("node:crypto");
const {
  preflight, collectPayload, recoveryArtifact, finalize, recoveryApproval, payloadDigest,
} = require("../scripts/finalize_github_release.cjs");

function fixture(t) {
  const dist = fs.mkdtempSync(path.join(os.tmpdir(), "release-contract-"));
  t.after(() => fs.rmSync(dist, { recursive: true, force: true }));
  const lines = [];
  for (const name of ["linux.whl", "mac.whl", "win.whl"]) {
    fs.writeFileSync(path.join(dist, name), name);
    fs.writeFileSync(path.join(dist, name + ".sigstore.json"), "{}");
    lines.push(crypto.createHash("sha256").update(name).digest("hex") + "  " + name);
  }
  fs.writeFileSync(path.join(dist, "wheels.sha256"), lines.join("\n") + "\n");
  fs.writeFileSync(path.join(dist, "wheels.sha256.sigstore.json"), "{}");
  return dist;
}

function client() {
  const state = { release: null, assets: [], events: [], sha: "commit" };
  const repos = {
    getReleaseByTag: async () => {
      if (state.readError) throw state.readError;
      if (!state.release || state.release.draft) {
        throw Object.assign(new Error("tag endpoint does not expose drafts"), { status: 404 });
      }
      return { data: state.release };
    },
    listReleases: () => {},
    getRelease: async (args) => {
      assert.equal(args.release_id, state.release.id);
      return { data: state.release };
    },
    getCommit: async (args) => {
      assert.equal(args.ref, "refs/tags/v1");
      return { data: { sha: state.sha } };
    },
    createRelease: async (args) => {
      state.events.push(["create", args]);
      state.release = { ...args, id: 1, immutable: false };
      return { data: state.release };
    },
    listReleaseAssets: () => {},
    uploadReleaseAsset: async (args) => {
      state.events.push(["upload", args.name]);
      if (state.uploadError) throw new Error("uncertain upload");
      state.assets.push({
        name: args.name, size: args.data.length, state: "uploaded",
        digest: "sha256:" + crypto.createHash("sha256").update(args.data).digest("hex"),
      });
      if (state.moveTag) state.sha = "other";
      if (state.corruptAsset) state.assets.at(-1).digest = "sha256:bad";
      return { data: state.assets.at(-1) };
    },
    updateRelease: async (args) => {
      state.events.push(["publish", args]);
      if (state.publishError) throw new Error("uncertain publish");
      state.release = { ...state.release, ...args };
      return { data: state.release };
    },
  };
  const github = { rest: { repos }, paginate: async (method) => (
    method === repos.listReleases ? (state.release ? [state.release] : []) : state.assets
  ) };
  return { state, github, repo: { owner: "test", repo: "repo" }, tag: "v1", sourceSha: "commit" };
}

test("new release stays draft until every asset matches", async (t) => {
  const c = client();
  const result = await finalize({ ...c, dist: fixture(t) });
  assert.equal(result.draft, false);
  assert.equal(c.state.events[0][0], "create");
  assert.equal(c.state.events[0][1].draft, true);
  assert.equal(c.state.events.filter(([op]) => op === "upload").length, 8);
  assert.deepEqual(c.state.events.at(-1), [
    "publish", { ...c.repo, release_id: 1, draft: false },
  ]);
});

test("published or immutable releases are rejected without writes", async () => {
  for (const release of [
    { draft: false, immutable: true },
    { draft: false, immutable: false },
    { draft: true, immutable: true },
  ]) {
    const c = client();
    c.state.release = { tag_name: c.tag, ...release };
    await assert.rejects(preflight(c), /Refusing/);
    assert.deepEqual(c.state.events, []);
  }
});

test("authenticated pagination discovers a draft hidden by the tag endpoint", async () => {
  const c = client();
  c.state.release = { id: 9, tag_name: c.tag, draft: true };
  assert.equal((await preflight(c)).id, 9);
  assert.deepEqual(c.state.events, []);
});

test("ambiguous draft lookup is rejected instead of creating another release", async () => {
  const c = client();
  c.state.release = { id: 9, tag_name: c.tag, draft: true };
  c.github.paginate = async () => [c.state.release, { ...c.state.release, id: 10 }];
  await assert.rejects(preflight(c), /Ambiguous/);
  assert.deepEqual(c.state.events, []);
});

test("non-404 lookup errors are not interpreted as missing", async () => {
  const c = client();
  c.state.readError = Object.assign(new Error("denied"), { status: 403 });
  await assert.rejects(preflight(c), /denied/);
  assert.deepEqual(c.state.events, []);
});

test("an exact partial draft resumes without overwriting matching assets", async (t) => {
  const c = client();
  const dist = fixture(t);
  const files = collectPayload(dist);
  const [name, file] = [...files][0];
  c.state.release = { id: 2, tag_name: c.tag, draft: true, immutable: false };
  c.state.assets = [{ name, size: file.size, digest: file.digest, state: "uploaded" }];
  await finalize({ ...c, dist });
  assert.equal(c.state.events.filter(([op]) => op === "upload").length, files.size - 1);
  assert.equal(c.state.events.some(([op]) => op === "create"), false);
  assert.equal(c.state.events.some(([op, arg]) => op === "upload" && arg === name), false);
});

for (const change of ["digest", "size", "name", "state", "duplicate"]) {
  test("conflicting draft asset blocks writes: " + change, async (t) => {
    const c = client();
    const dist = fixture(t);
    const [name, file] = [...collectPayload(dist)][0];
    const asset = { name, size: file.size, digest: file.digest, state: "uploaded" };
    if (change !== "duplicate") asset[change] = "wrong";
    c.state.release = { id: 2, tag_name: c.tag, draft: true };
    c.state.assets = change === "duplicate" ? [asset, asset] : [asset];
    await assert.rejects(finalize({ ...c, dist }), /Remote asset mismatch/);
    assert.deepEqual(c.state.events, []);
  });
}

for (const fault of ["uploadError", "corruptAsset", "moveTag"]) {
  test("staging fault never publishes: " + fault, async (t) => {
    const c = client();
    c.state[fault] = true;
    await assert.rejects(finalize({ ...c, dist: fixture(t) }));
    assert.equal(c.state.events.some(([op]) => op === "publish"), false);
    if (fault === "uploadError") {
      assert.equal(c.state.events.filter(([op]) => op === "upload").length, 1);
    }
  });
}

test("uncertain publication is not retried", async (t) => {
  const c = client();
  c.state.publishError = true;
  await assert.rejects(finalize({ ...c, dist: fixture(t) }), /uncertain publish/);
  assert.equal(c.state.events.filter(([op]) => op === "publish").length, 1);
});

test("explicit recovery uses retained bytes without reuploading or resigning", async (t) => {
  const c = client();
  const dist = fixture(t);
  c.state.publishError = true;
  await assert.rejects(finalize({ ...c, dist }), /uncertain publish/);
  const uploads = c.state.events.filter(([op]) => op === "upload").length;
  c.state.publishError = false;
  await finalize({ ...c, dist });
  assert.equal(c.state.events.filter(([op]) => op === "upload").length, uploads);
  assert.equal(c.state.release.draft, false);
});

function recoveryClient() {
  const run = {
    path: ".github/workflows/release_wheels.yml", event: "push",
    head_branch: "v1", head_sha: "commit", status: "completed", conclusion: "failure",
  };
  const artifact = {
    id: 7, name: "signed-release-payload-v1", expired: false,
    digest: "sha256:" + "a".repeat(64),
  };
  return {
    run, artifact, repo: { owner: "test", repo: "repo" },
    tag: "v1", sourceSha: "commit", runId: "123",
    github: {
      rest: { actions: {
        getWorkflowRun: async () => ({ data: run }), listWorkflowRunArtifacts: () => {},
      } },
      paginate: async () => [artifact],
    },
  };
}

test("recovery selects a retained artifact from a failed exact-tag build", async () => {
  const c = recoveryClient();
  assert.equal((await recoveryArtifact(c)).id, 7);
});

function approvedClient(t) {
  const c = client();
  const source = recoveryClient();
  const dist = fixture(t);
  for (const name of [
    "wheels.sha512", "spiraltorch-repo-license-manifest.json", "spiraltorch-compliance-seal.json",
    "spiraltorch-v1.2.3-manifest.json", "spiraltorch-v1.2.3-license-report.json",
    "spiraltorch-v1.2.3-sbom.cdx.json",
  ]) {
    fs.writeFileSync(path.join(dist, name), "fixture");
    fs.writeFileSync(path.join(dist, name + ".sigstore.json"), "{}");
  }
  const body = "Approved release\n";
  const env = {
    GITHUB_EVENT_NAME: "workflow_dispatch", GITHUB_REF: "refs/heads/main", GITHUB_RUN_ATTEMPT: "1",
    GITHUB_SHA: "c".repeat(40), GITHUB_RUN_ID: "456",
    EXPECTED_MAIN_SHA: "c".repeat(40), EXPECTED_SOURCE_SHA: "b".repeat(40),
    EXPECTED_ARCHIVE_SHA256: "a".repeat(64), EXPECTED_DRAFT_ID: "9", SOURCE_RUN_ID: "123",
    EXPECTED_PAYLOAD_SHA256: payloadDigest(collectPayload(dist)), RELEASE_TAG: "v1.2.3",
    EXPECTED_NOTES_SHA256: crypto.createHash("sha256").update(body).digest("hex"),
  };
  const approval = recoveryApproval(env);
  Object.assign(source.run, {
    id: 123, run_attempt: 1, head_branch: approval.tag, head_sha: approval.source, conclusion: "success",
  });
  source.artifact.name = "signed-release-payload-" + approval.tag;
  const state = c.state;
  state.main = approval.main;
  state.sha = approval.source;
  state.release = {
    id: 9, tag_name: approval.tag, name: "SpiralTorch " + approval.tag, body,
    draft: true, target_commitish: approval.source, prerelease: false,
  };
  const gh = c.github;
  gh.rest.actions = source.github.rest.actions;
  const builds = [source.run];
  const recoveries = [{
    id: 456, run_attempt: 1, display_title: "Recover " + approval.tag, head_sha: approval.main,
    head_branch: "main", event: "workflow_dispatch",
  }];
  gh.rest.actions.listWorkflowRuns = async ({ workflow_id, event, branch, per_page, page = 1 }) => {
    const build = workflow_id === "release_wheels.yml";
    assert(build || workflow_id === "recover_github_release.yml");
    assert.equal(event, build ? "push" : "workflow_dispatch");
    assert.equal(branch, build ? approval.tag : "main");
    assert.equal(per_page, 100);
    const runs = build ? builds : recoveries;
    return { data: { total_count: runs.length, workflow_runs: runs.slice((page - 1) * per_page, page * per_page) } };
  };
  gh.rest.repos.getCommit = async ({ ref }) => {
    assert(["refs/heads/main", "refs/tags/" + approval.tag].includes(ref));
    return { data: { sha: ref === "refs/heads/main" ? state.main : state.sha } };
  };
  const page = gh.paginate;
  gh.paginate = async (fn, args) => fn === gh.rest.actions.listWorkflowRunArtifacts
    ? [source.artifact] : page(fn, args);
  return {
    ...c, approval, dist, env, builds, recoveries, run: source.run, artifact: source.artifact,
    artifactId: String(source.artifact.id),
    tag: approval.tag, sourceSha: approval.source, runId: approval.run,
  };
}

test("recovery binds the first dispatch to the reviewed tooling and explicit pins", (t) => {
  const { env } = approvedClient(t);
  for (const key of Object.keys(env)) {
    assert.throws(() => recoveryApproval({ ...env, [key]: undefined }), /approved/);
  }
  for (const bad of [
    { GITHUB_RUN_ATTEMPT: "2" }, { GITHUB_SHA: "e".repeat(40) }, { GITHUB_REF: "refs/heads/other" },
    { RELEASE_TAG: "refs/heads/main" }, { EXPECTED_ARCHIVE_SHA256: "A".repeat(64) },
    { EXPECTED_DRAFT_ID: "9007199254740992" },
  ]) assert.throws(() => recoveryApproval({ ...env, ...bad }), /approved/);
});

test("approved recovery cannot substitute another run, archive, tag, tooling or draft", async (t) => {
  for (const mutate of [
    c => { c.run.id++; }, c => { c.run.run_attempt++; }, c => { c.run.conclusion = "failure"; },
    c => { c.artifact.digest = "sha256:" + "d".repeat(64); }, c => { c.state.main = c.sourceSha; },
    c => { c.state.sha = c.state.main; }, c => { c.state.release.id++; },
    c => { c.state.release.body += "changed"; }, c => { c.state.release = null; },
  ]) {
    const c = approvedClient(t);
    mutate(c);
    await assert.rejects(recoveryArtifact(c), /approved|approval|ref changed/);
    assert.deepEqual(c.state.events, []);
  }
});

test("first attempt is not evidence that the source run was unique", async (t) => {
  for (const mutate of [
    c => c.builds.unshift({ ...c.run, id: 122, conclusion: "failure" }),
    c => c.builds.pop(),
    c => { c.builds[0] = { ...c.run, id: 124 }; },
    c => { c.builds[0] = { ...c.run, run_attempt: 2 }; },
  ]) {
    const c = approvedClient(t);
    mutate(c);
    await assert.rejects(recoveryArtifact(c), /unique/);
    assert.deepEqual(c.state.events, []);
  }
});

test("duplicate dispatches and incomplete recovery history stop publication", async (t) => {
  for (const mutate of [
    c => c.recoveries.push({ ...c.recoveries[0], id: 455 }),
    c => { c.recoveries[0].id++; },
    c => { c.recoveries[0].run_attempt++; },
    c => c.recoveries.push({ id: 455, display_title: " " }),
    c => c.recoveries.push(...Array(1000).fill({ display_title: "Recover v0.0.1" })),
  ]) {
    const c = approvedClient(t);
    mutate(c);
    await assert.rejects(recoveryArtifact(c), /unique|incomplete/);
    assert.deepEqual(c.state.events, []);
  }
});

test("recovery history checks older pages too", async (t) => {
  const c = approvedClient(t);
  for (let id = 1; id <= 101; id++) c.recoveries.push({ id, display_title: "Recover v0.0." + id });
  assert.equal((await recoveryArtifact(c)).id, 7);
  c.recoveries.at(-1).display_title = "Recover " + c.approval.tag;
  await assert.rejects(recoveryArtifact(c), /unique/);
  assert.deepEqual(c.state.events, []);
});

test("approved recovery publishes only the original draft with exactly the reviewed bytes", async (t) => {
  const c = approvedClient(t);
  c.recoveries.push({ id: 451, display_title: "Recover v0.0.1" });
  assert.equal((await recoveryArtifact(c)).id, 7);
  const result = await finalize(c);
  assert.equal(result.id, 9);
  assert.deepEqual(c.state.events.map(([event]) => event), [...Array(20).fill("upload"), "publish"]);
});

test("even a matching digest cannot approve an incomplete release inventory", async (t) => {
  const c = approvedClient(t);
  const sbom = path.join(c.dist, "spiraltorch-v1.2.3-sbom.cdx.json");
  fs.unlinkSync(sbom);
  fs.unlinkSync(sbom + ".sigstore.json");
  c.approval = recoveryApproval({
    ...c.env, EXPECTED_PAYLOAD_SHA256: payloadDigest(collectPayload(c.dist)),
  });
  await assert.rejects(finalize(c), /all ten/);
  assert.deepEqual(c.state.events, []);
});

test("recovery rejects changes during or after archive selection", async (t) => {
  for (const mutate of [
    c => { c.state.release = null; }, c => { c.state.release.id++; },
    c => fs.appendFileSync(path.join(c.dist, "linux.whl.sigstore.json"), " "),
  ]) {
    const c = approvedClient(t);
    await recoveryArtifact(c);
    mutate(c);
    await assert.rejects(finalize(c), /draft|reviewed assets/);
    assert.deepEqual(c.state.events, []);
  }
  for (const changed of ["notes", "main", "tag"]) {
    const c = approvedClient(t);
    const upload = c.github.rest.repos.uploadReleaseAsset;
    c.github.rest.repos.uploadReleaseAsset = async args => {
      if (changed === "notes") c.state.release.body = "other";
      else if (changed === "main") c.state.main = c.state.sha;
      else c.state.sha = c.state.main;
      return upload(args);
    };
    await assert.rejects(finalize(c), /draft|ref changed/);
    assert(!c.state.events.some(([event]) => event === "publish"));
    assert.equal(c.state.release.draft, true);
  }
});

test("a new run during uploads leaves the matched assets in draft", async (t) => {
  for (const runs of ["builds", "recoveries"]) {
    const c = approvedClient(t);
    await recoveryArtifact(c);
    const upload = c.github.rest.repos.uploadReleaseAsset;
    c.github.rest.repos.uploadReleaseAsset = async (args) => {
      const result = await upload(args);
      if (c.state.events.length === 20) c[runs].push({ ...c[runs][0], id: 789 });
      return result;
    };
    await assert.rejects(finalize(c), /unique/);
    assert.deepEqual(c.state.events.map(([event]) => event), Array(20).fill("upload"));
    assert.equal(c.state.release.draft, true);
  }
});

test("the approved archive must survive uploads with the same ID and digest", async (t) => {
  for (const change of [
    asset => { asset.expired = true; },
    asset => { asset.id++; },
    asset => { asset.digest = "sha256:" + "f".repeat(64); },
    asset => { asset.name = "withdrawn"; },
  ]) {
    const c = approvedClient(t);
    await recoveryArtifact(c);
    const upload = c.github.rest.repos.uploadReleaseAsset;
    c.github.rest.repos.uploadReleaseAsset = async (args) => {
      const result = await upload(args);
      if (c.state.events.length === 20) change(c.artifact);
      return result;
    };
    await assert.rejects(finalize(c), /artifact|archive|signed payload/i);
    assert.deepEqual(c.state.events.map(([event]) => event), Array(20).fill("upload"));
    assert.equal(c.state.release.draft, true);
  }
});

test("finalization selects the unchanged artifact from a successful staged tag build", async () => {
  const c = recoveryClient();
  c.run.conclusion = "success";
  assert.equal(await recoveryArtifact(c), c.artifact);
});

for (const field of ["path", "event", "head_branch", "head_sha", "status"]) {
  test("recovery rejects mismatched build identity: " + field, async () => {
    const c = recoveryClient();
    c.run[field] = "wrong";
    await assert.rejects(recoveryArtifact(c), /exact source/);
  });
}

for (const field of ["name", "expired", "digest"]) {
  test("recovery rejects invalid retained artifact: " + field, async () => {
    const c = recoveryClient();
    c.artifact[field] = field === "expired" ? true : "wrong";
    await assert.rejects(recoveryArtifact(c), /retained/);
  });
}

test("recovery rejects missing/duplicate artifacts and malformed run ids", async () => {
  const c = recoveryClient();
  for (const artifacts of [[], [c.artifact, c.artifact]]) {
    c.github.paginate = async () => artifacts;
    await assert.rejects(recoveryArtifact(c), /retained/);
  }
  for (const runId of ["0", "-1", "../other", "9007199254740992"]) {
    await assert.rejects(recoveryArtifact({ ...c, runId }), /run id/);
  }
});

test("wrong tag source prevents draft creation", async (t) => {
  const c = client();
  c.state.sha = "other";
  await assert.rejects(finalize({ ...c, dist: fixture(t) }), /Release tag/);
  assert.deepEqual(c.state.events, []);
});

for (const fault of ["checksum", "bundle", "duplicate", "symlink", "extra-wheel"]) {
  test("invalid local payload prevents all remote writes: " + fault, async (t) => {
    const c = client();
    const dist = fixture(t);
    if (fault === "checksum") fs.appendFileSync(path.join(dist, "linux.whl"), "changed");
    if (fault === "bundle") fs.unlinkSync(path.join(dist, "linux.whl.sigstore.json"));
    if (fault === "duplicate") {
      fs.mkdirSync(path.join(dist, "nested"));
      fs.writeFileSync(path.join(dist, "nested/linux.whl"), "linux.whl");
    }
    if (fault === "symlink") fs.symlinkSync("linux.whl", path.join(dist, "alias"));
    if (fault === "extra-wheel") fs.writeFileSync(path.join(dist, "extra.whl"), "extra");
    await assert.rejects(finalize({ ...c, dist }));
    assert.deepEqual(c.state.events, []);
  });
}
