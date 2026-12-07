// Matched free generation; Rust owns scope, release, history, and sampling.
export class BoundRoleGenerationComparison {
  #roles = new Map();

  constructor(artifact, observedDecisions) {
    // These four controls compare primary scopes, never a companion intervention.
    const primary = artifact.withoutCompanionLink?.() ?? artifact;
    try {
      this.#roles.set('learned_only', primary.withContentContrast());
      this.#roles.set('dense', primary.withContentOutputScope('vocabulary'));
      this.#roles.set('observed', primary.withContentOutputScope('observed_tokens'));
      this.#roles.set('scheduled', primary.withObservedContentPrefix(observedDecisions));
    } catch (e) {
      this.free();
      throw e;
    } finally {
      if (primary !== artifact) primary.free();
    }
  }

  get artifactIds() {
    return Object.fromEntries([...this.#roles].map(([arm, role]) => [arm, role.artifactId]));
  }

  // Keep configJson verbatim: a Rust u64 seed need not be a safe JS integer.
  // A finished arm contributes null while its peers continue on their own IDs.
  steps(readout, promptIds, configJson) {
    return this.#stream(readout, promptIds, configJson, false);
  }

  // Opt in to full vocabulary rows; the usual comparison transfers none.
  stepsWithLogits(readout, promptIds, configJson) {
    return this.#stream(readout, promptIds, configJson, true);
  }

  *#stream(readout, promptIds, configJson, capture) {
    if (!this.#roles.size) throw Error('bound role comparison has been freed');
    if (!(promptIds instanceof Uint32Array) || promptIds.length !== readout.tokenCount) {
      throw Error('prompt must contain the prepared readout history');
    }
    if (typeof configJson !== 'string') throw TypeError('expected native generation config JSON');
    // The caller may supply a view into growable WASM memory.
    const prompt = new Uint32Array(promptIds);
    const cursors = new Map();
    try {
      for (const [arm, role] of this.#roles) {
        cursors.set(arm, role.generator(readout, prompt, configJson));
      }
      for (;;) {
        const row = {};
        let active = false;
        for (const [arm, cursor] of cursors) {
          if (cursor.finished) {
            row[arm] = null;
          } else if (capture) {
            const [json, logits] = cursor.stepWithLogits();
            row[arm] = {report: JSON.parse(json), logits};
            active = true;
          } else {
            row[arm] = JSON.parse(cursor.stepJson());
            active = true;
          }
        }
        if (!active) return;
        yield row;
      }
    } finally {
      for (const cursor of cursors.values()) cursor.free();
    }
  }

  free() {
    for (const role of this.#roles.values()) role.free();
    this.#roles.clear();
  }
}
