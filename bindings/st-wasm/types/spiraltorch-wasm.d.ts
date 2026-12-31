/**
 * TypeScript declarations for the `spiraltorch-wasm` package.
 *
 * The bindings expose the raw WebAssembly surface implemented in `bindings/st-wasm` so
 * JavaScript and TypeScript callers receive editor completions and compile-time safety.
 *
 * These definitions mirror the wasm-bindgen exports and intentionally keep the naming
 * scheme used by the generated JavaScript glue (snake_case for low-level routines and
 * camelCase when explicitly configured with `js_name`).
 */
declare module "spiraltorch-wasm" {
    export type PairedGapKind = "binary" | "rank" | "weakest_lane" | "anchored_rank";
    export type CausalLmRoleSite = "history" | "residual" | "normalized";
    export type CausalLmReadoutAccumulator = "f32" | "f64" | "f32_wide_backward";
    export type CausalLmForwardReadoutStorage = "auto" | "original_packed" | "prefer_cached_transpose";
    /** Exhaustive switches and records must now include "raw_maximin". */
    export type PairedRoleDirection = "common" | "weakest" | "raw_maximin";
    export type PairedRoleRoutePolicy = "bank_wide" | "pair_local";
    export interface PairedRoleStep {
        schema: "spiraltorch.paired_role_step.v1";
        site: CausalLmRoleSite;
        direction: PairedRoleDirection;
        tokens: [number, number];
        max_distance: number;
        status: "accepted" | "no_direction" | "rounded_to_origin" | "would_regress" | "no_measured_gain";
        before_logits: [[number, number], [number, number]];
        trial_logits: [[number, number], [number, number]] | null;
        margin_gains: [number, number] | null;
        trial_distance: number;
        next_role: number[];
    }
    export interface PairedRoleBankCheck extends Pick<PairedRoleStep, "tokens" | "before_logits" | "trial_logits" | "margin_gains"> {
        pair_index: number;
    }
    interface PairedRoleBankTrial extends Pick<PairedRoleStep, "site" | "max_distance" | "trial_distance" | "next_role"> {
        gain: number;
        checks: PairedRoleBankCheck[];
    }
    export interface PairedRoleBankStep extends PairedRoleBankTrial {
        schema: "spiraltorch.paired_role_bank_step.v1";
        direction: PairedRoleDirection;
        pair_count: number;
        primary_index: number;
        primary_status: PairedRoleStep["status"];
        status: "accepted" | "primary_refused" | "bank_would_regress";
    }
    export interface PairedRoleCommonStep extends PairedRoleBankTrial {
        schema: "spiraltorch.paired_role_common_step.v1";
        status: "accepted" | "no_active_gradient" | "hull_near_origin" | "direction_unresolved" | "rounded_to_origin" | "would_regress" | "no_measured_gain";
        active_lanes: number;
        search_steps: number;
        min_direction_cosine: number | null;
    }
    /** Contents of pairedRoleCueGradientJson after parsing, not a second scorer. */
    export interface PairedRoleCueGradient {
        shared_gradient: number[];
        role_gradient: number[];
        score: {
            schema: "spiraltorch.paired_token_gap.v1";
            objective: {kind: Exclude<PairedGapKind, "anchored_rank">} |
                {kind: "anchored_rank"; reference_center: number; stiffness: number};
            tokens: [number, number];
            logits: [[number, number], [number, number]];
            gaps: [number, number];
            row_derivatives: [number, number];
            half_difference: number;
            center: number;
            center_drift: number | null;
            center_penalty: number;
            binary_loss: number;
            rank_loss: number;
            loss: number;
            weakest_lane?: {signed_margin: number; active: [boolean, boolean]};
        };
    }
    /** Full-vocabulary target rank, best rival, raw margin and NLL; no model execution. */
    export function scoreTokenLogitsJsonF32(logits: Float32Array, target_id: number): string;
    /** Native greedy ID, using the configured Z-Space policy when present. No GPU required. */
    export function greedyTokenIdF32(logits: Float32Array, history: Uint32Array, configJson: string): number;
    /** Full Rust TokenDecision, including exact final filtered probability and entropy. */
    export function greedyTokenDecisionJsonF32(logits: Float32Array, history: Uint32Array, configJson: string): string;
    export function sampleTokenIdF32(logits: Float32Array, history: Uint32Array, uniform: number, configJson: string): number;
    export function sampleTokenDecisionJsonF32(logits: Float32Array, history: Uint32Array, uniform: number, configJson: string): string;
    /** Requires nn. Compile aligned source spans into unshifted causal labels (no tokenizer or GPU). */
    export function alignCausalTargetsJson(input: string): string;
    /** Requires nn. Bind independently encoded prompt, content and training IDs; optional source offsets. */
    export function prepareCausalCompletionJson(input: string): string;
    /** Requires nn. One immutable KV branch with a frozen query router. */
    export class ProjectedQueryContext {
        private constructor();
        readonly tokenCount: number;
        readonly cacheValues: number;
        readonly lastWeights: Float32Array;
        nextLogits(): Float32Array;
        withMetricSuffix(ids: Uint32Array, coordinates: Float32Array, projection: Float32Array): ProjectedQueryContext;
        withScoreSuffix(ids: Uint32Array, components: Float32Array, projection: Float32Array): ProjectedQueryContext;
        free(): void;
    }
    export class CausalLmRouterLoss {
        private constructor();
        readonly loss: number;
        readonly targetTokens: number;
        /** Consumes this handle and transfers the gradient buffers. */
        intoGradients(): ProjectedQueryGradients;
        free(): void;
    }
    export class QueryGeometryAdamW {
        private constructor();
        router(): QueryGeometryRouter;
        readonly steps: Uint32Array;
        readonly revision: number;
        readonly config: Float32Array;
        step(loss: QueryGeometryLoss, gateRate: number, qkvRate: number, gateDecay: number, qkvDecay: number): QueryGeometryAdamW;
        checkpoint(): QueryGeometryCheckpoint;
        free(): void;
    }
    export class QueryGeometryCheckpoint {
        private constructor();
        readonly payload: Uint8Array;
        readonly id: string;
        free(): void;
    }
    /** Requires nn. Token and absolute position features use frozen embeddings. */
    export class MetricEncoder {
        private constructor();
        product(right: MetricEncoder): MetricProduct;
        withProductMetric(metric: 'poincare' | 'fisher_rao' | 'complex_projective'): MetricEncoder;
        rotatedProjectivePlane(a: number, b: number, angle: number): MetricEncoder;
        readonly productMetric: 'poincare' | 'fisher_rao' | 'complex_projective';
        withChartSource(source: 'combined' | 'token' | 'position'): MetricEncoder;
        withMaskedChartTokens(ids: Uint32Array): MetricEncoder;
        readonly maskedChartTokens: Uint32Array;
        readonly chartSource: 'combined' | 'token' | 'position';
        withQueryPolicy(router: QueryGeometryRouter): MetricEncoder;
        withoutQueryPolicy(): MetricEncoder;
        readonly policyParameters: Float32Array | undefined;
        readonly policyDecay: number | undefined;
        readonly policyUsesEnergy: boolean | undefined;
        forward(ids: Uint32Array, batch: number, steps: number, lastOnly: boolean): QueryGeometryRead;
        readonly parameters: Float32Array;
        readonly rawGain: Float32Array;
        readonly curvature: number;
        readonly radius: number;
        readonly layer: number;
        readonly dimension: number;
        coordinates(ids: Uint32Array, batch: number, steps: number): Float32Array;
        logits(ids: Uint32Array, batch: number, steps: number, lastOnly: boolean): Float32Array;
        lossGradients(windows: Uint32Array, batch: number, windowLength: number, labels?: Int32Array | null): MetricEncoderLoss;
        prefill(prompt: Uint32Array, maxCacheValues: number): MetricEncoderContext;
        free(): void;
    }
    /** Two selectable distance channels. The left encoder owns the decoder and policy. */
    export class MetricProduct {
        private constructor();
        forward(ids: Uint32Array, batch: number, steps: number, lastOnly: boolean): QueryGeometryRead;
        lossGradients(windows: Uint32Array, batch: number, windowLength: number, labels?: Int32Array | null): [MetricEncoderLoss, MetricEncoderLoss];
        selectMetricGradients(windows: Uint32Array, batch: number, windowLength: number, factor: number, labels?: Int32Array | null): [MetricEncoderLoss, MetricEncoderLoss, ProductMetricChoice];
        fitMetricPolicy(windows: Uint32Array, batch: number, windowLength: number, factor: number, steps: number, interceptRate: number, slopeRate: number, labels?: Int32Array | null): ProductMetricFit;
        raceMetricPolicy(windows: Uint32Array, batch: number, windowLength: number, factor: number, steps: number, interceptRate: number, slopeRate: number, labels?: Int32Array | null): ProductMetricRace;
        budgetMetricPolicy(windows: Uint32Array, batch: number, windowLength: number, factor: number, budget: number, interceptRate: number, slopeRate: number, labels?: Int32Array | null): ProductMetricBudget;
        trackMetricPolicy(factor: number, switchCost: number): ProductMetricTracker;
        policyBank(factor: number, suffixLen: number, separateGates: boolean): ProductMetricBank;
        probeProjectivePlane(windows: Uint32Array, batch: number, windowLength: number, factor: number, a: number, b: number, radius: number, labels?: Int32Array | null): ProjectivePlaneProbe;
        adaptiveProjectiveGradients(windows: Uint32Array, batch: number, windowLength: number, factor: number, a: number, b: number, radius: number, labels?: Int32Array | null): [MetricEncoderLoss, MetricEncoderLoss, ProjectivePlaneProbe | null];
        selectProjectiveGradients(windows: Uint32Array, batch: number, windowLength: number, factor: number, radius: number, maxPlanes: number, labels?: Int32Array | null): [MetricEncoderLoss, MetricEncoderLoss, ProjectivePlaneChoice];
        searchProjectiveTangent(windows: Uint32Array, batch: number, windowLength: number, factor: number, radius: number, labels?: Int32Array | null): [MetricEncoderLoss, MetricEncoderLoss, ProjectiveTangentStep];
        prefill(prompt: Uint32Array, maxCacheValues: number): MetricProductContext;
        free(): void;
    }
    /** The chart getter returns a separately owned handle. */
    export class ProductMetricAlignment {
        private constructor();
        readonly chart: MetricEncoder;
        readonly applied: boolean;
        readonly protectedRank: number;
        readonly pairedTokens: number;
        readonly beforeSquared: number;
        readonly proposalSquared: number;
        readonly anchorDrift: number;
        free(): void;
    }
    /** Each encoder getter returns a separately owned handle. */
    export class ProductMetricRecall {
        private constructor();
        readonly left: MetricEncoder;
        readonly right: MetricEncoder;
        readonly source: string;
        readonly nearestSquared: number | undefined;
        readonly rivalSquared: number | undefined;
        free(): void;
    }
    /** The bank getter returns an independently owned handle. */
    export class ProductMetricRefinement {
        private constructor();
        readonly initialLoss: number;
        readonly finalLoss: number;
        readonly appliedSteps: number;
        readonly committedMargin: number | undefined;
        readonly bank: ProductMetricBank;
        readonly metric: string;
        readonly before: number;
        readonly proposal: number;
        readonly gradientNorm: number;
        readonly protectedRank: number;
        readonly anchorDrift: number;
        readonly trials: number;
        readonly radiiTried: number;
        readonly appliedMarginScope: "mean" | "per_prompt" | undefined;
        readonly appliedRadius: number;
        readonly rankRejections: number;
        readonly retainedMargin: number | undefined;
        readonly referenceRank: number | undefined;
        readonly visibleFraction: number | undefined;
        readonly unseenNorm: number | undefined;
        readonly visibilityRejections: number;
        readonly marginGradientNorm: number | undefined;
        readonly marginCosine: number | undefined;
        readonly marginConflicts: number | undefined;
        readonly applied: boolean;
        free(): void;
    }
    export class RankedChartSession {
        private constructor();
        readonly bank: ProductMetricBank;
        readonly last: ProductMetricRefinement | undefined;
        readonly appliedSteps: number;
        readonly remainingSteps: number;
        readonly committedMargin: number;
        advance(windows: Uint32Array, batch: number, windowLength: number): RankedChartSession;
        free(): void;
    }
    /** Free both recalled encoders separately from each bank. */
    export class ProductMetricBank {
        private constructor();
        checkpoint(): QueryGeometryCheckpoint;
        restoreCheckpoint(payload: Uint8Array, expectedId: string): ProductMetricBank;
        readonly factor: number;
        readonly suffixLen: number;
        readonly separateGates: boolean;
        readonly refinements: number;
        readonly contexts: number;
        readonly steps: number;
        readonly forwardPasses: number;
        readonly metrics: string[];
        readonly losses: Float32Array;
        readonly selected: number;
        recall(prompt: Uint32Array): [MetricEncoder, MetricEncoder];
        rankedChartSession(prompts: Uint32Array, promptBatch: number, promptLength: number, radius: number, retain: number, anchors?: Uint32Array | null, anchorBatch?: number, anchorLength?: number, maxUnseenNorm?: number, marginSteering?: number, marginScope?: "mean" | "per_prompt" | "paired"): RankedChartSession;
        prefill(prompt: Uint32Array, maxCacheValues: number): MetricProductContext;
        refineChart(windows: Uint32Array, batch: number, windowLength: number, radius: number): ProductMetricRefinement;
        refineChartProtected(windows: Uint32Array, batch: number, windowLength: number, anchors: Uint32Array, anchorBatch: number, anchorLength: number, radius: number): ProductMetricRefinement;
        refineChartRanked(windows: Uint32Array, batch: number, windowLength: number, prompts: Uint32Array, promptBatch: number, promptLength: number, radius: number, retain: number, anchors?: Uint32Array | null, anchorBatch?: number, anchorLength?: number, maxUnseenNorm?: number, marginSteering?: number, marginScope?: "mean" | "per_prompt" | "paired", maxSteps?: number): ProductMetricRefinement;
        alignChart(chart: MetricEncoder, aliases: Uint32Array, anchors: Uint32Array, ridge: number): ProductMetricAlignment;
        alignViews(chart: MetricEncoder, first: Uint32Array, second: Uint32Array, ridge: number): ProductMetricAlignment;
        recallNearby(prompt: Uint32Array, chart: MetricEncoder, maxSquared: number, minGap: number): ProductMetricRecall;
        step(windows: Uint32Array, batch: number, windowLength: number, interceptRate: number, slopeRate: number): ProductMetricBank;
        free(): void;
    }
    /** A step creates a new tracker. Free all handles separately. */
    export class ProductMetricTracker {
        private constructor();
        readonly left: MetricEncoder;
        readonly right: MetricEncoder;
        readonly factor: number;
        readonly switchCost: number;
        readonly metrics: string[];
        readonly losses: Float32Array;
        readonly credit: Float64Array;
        readonly selected: number;
        readonly steps: number;
        readonly switches: number;
        readonly forwardPasses: number;
        readonly targetTokens: number;
        step(windows: Uint32Array, batch: number, windowLength: number, interceptRate: number, slopeRate: number, labels?: Int32Array | null): ProductMetricTracker;
        free(): void;
    }
    /** Free the search and each returned encoder independently of the budget. */
    export class ProductMetricBudget {
        private constructor();
        readonly search: ProductMetricRace;
        readonly left: MetricEncoder;
        readonly right: MetricEncoder;
        readonly horizons: Uint32Array;
        readonly continuation: Float32Array;
        readonly reusedEndpoint: boolean;
        readonly forwardPasses: number;
        readonly backwardPasses: number;
        free(): void;
    }
    /** Per-candidate updates and concatenated losses. Free each encoder separately. */
    export class ProductMetricRace {
        private constructor();
        readonly left: MetricEncoder;
        readonly right: MetricEncoder;
        readonly metrics: string[];
        readonly updates: Uint32Array;
        readonly trace: Float32Array;
        readonly selected: number;
        readonly targetTokens: number;
        readonly forwardPasses: number;
        readonly backwardPasses: number;
        free(): void;
    }
    /** Free both encoder handles independently of the fit. */
    export class ProductMetricFit {
        private constructor();
        readonly left: MetricEncoder;
        readonly right: MetricEncoder;
        readonly metrics: string[];
        readonly trace: Float32Array;
        readonly losses: Float32Array;
        readonly selected: number;
        readonly steps: number;
        readonly targetTokens: number;
        readonly forwardPasses: number;
        readonly backwardPasses: number;
        free(): void;
    }
    export class ProductMetricChoice {
        private constructor();
        /** Free the returned handle independently. */
        readonly encoder: MetricEncoder;
        readonly metrics: string[];
        readonly losses: Float32Array;
        readonly selected: number;
        readonly targetTokens: number;
        readonly forwardPasses: number;
        free(): void;
    }
    export class ProjectiveTangentStep {
        private constructor();
        /** Free the returned handle independently. */
        readonly encoder: MetricEncoder;
        readonly targetTokens: number;
        readonly gradientNorm: number;
        readonly forwardPasses: number;
        readonly backwardPasses: number;
        readonly lengths: Float64Array;
        readonly losses: Float32Array;
        readonly selected: number;
        free(): void;
    }
    export class ProjectivePlaneChoice {
        private constructor();
        readonly axes: Uint32Array;
        readonly candidates: number;
        readonly initialGradient: number;
        /** Free the returned handle independently when present. */
        readonly probe: ProjectivePlaneProbe | undefined;
        free(): void;
    }
    export class ProjectivePlaneProbe {
        private constructor();
        /** Free the returned handle independently. */
        readonly encoder: MetricEncoder;
        readonly losses: Float32Array;
        readonly targetTokens: number;
        readonly angularCurvature: number;
        readonly angle: number;
        free(): void;
    }
    export class MetricProductContext {
        private constructor();
        readonly lastWeights: Float32Array;
        readonly tokenCount: number;
        readonly cacheValues: number;
        nextLogits(): Float32Array;
        withSuffix(ids: Uint32Array): MetricProductContext;
        free(): void;
    }
    export class MetricEncoderLoss {
        private constructor();
        projectivePlaneGradient(a: number, b: number): number;
        projectiveTangentGradients(): Float32Array;
        sgdProjectiveTangent(rate: number, maxNorm: number): MetricEncoder;
        sgdProjectivePlane(a: number, b: number, rate: number): MetricEncoder;
        readonly policyGradients: Float32Array | undefined;
        sgdPolicy(interceptRate: number, slopeRate: number): MetricEncoder;
        sgdJoint(parameterRate: number, gainRate: number, curvatureRate: number, policyRate: number): MetricEncoder;
        readonly loss: number;
        readonly targetTokens: number;
        readonly gradients: Float32Array;
        readonly rawGainGradients: Float32Array;
        readonly curvatureGradient: number;
        sgd(parameterRate: number, gainRate: number, curvatureRate: number): MetricEncoder;
        free(): void;
    }
    export class MetricEncoderContext {
        private constructor();
        readonly lastWeights: Float32Array;
        readonly tokenCount: number;
        readonly cacheValues: number;
        nextLogits(): Float32Array;
        withSuffix(ids: Uint32Array): MetricEncoderContext;
        free(): void;
    }
    /** Requires nn. Intercept first: [heads,1+headDim] for queryGeometry, [heads,2] for queryEnergy. */
    export class QueryGeometryRouter {
        private constructor();
        readonly rawGain: number;
        withRawGain(rawGain: number): QueryGeometryRouter;
        readonly selfBias: number;
        withSelfBias(bias: number): QueryGeometryRouter;
        blend(second: QueryGeometryRouter, third: QueryGeometryRouter, parameters: Float32Array): QueryGeometryBlend;
        adamw(beta1: number, beta2: number, epsilon: number): QueryGeometryAdamW;
        checkpoint(): QueryGeometryCheckpoint;
        readonly qkvWeights: Float32Array;
        qkvLossGradients(windows: Uint32Array, batch: number, windowLength: number, labels?: Int32Array | null): QueryGeometryLoss;
        /** Final targets of each adjacent pair are mutual rivals. pairMix in [0,1]. */
        pairedLossGradients(windows: Uint32Array, batch: number, windowLength: number, pairMix: number): QueryGeometryLoss;
        readonly usesInnovationEnergy: boolean;
        readonly usesSourceEnergy: boolean;
        withSignedSourceEnergy(): QueryGeometryRouter;
        readonly scoreBasis: string;
        withScoreBasis(basis: string): QueryGeometryRouter;
        readonly sourceAxis: number | undefined;
        withSignedSourceAxis(axis: number): QueryGeometryRouter;
        prefixEnergy(ids: Uint32Array, batch: number, steps: number): Float32Array;
        prefixFeatures(ids: Uint32Array, batch: number, steps: number): Float32Array;
        prefixPivot(ids: Uint32Array, batch: number, steps: number): Float64Array;
        pivotLogits(pivot: Float64Array): Float64Array;
        static energyBatchOrder(energies: Float32Array, batchSize: number): Uint32Array;
        static energyStrata(energies: Float32Array, batchSize: number): Uint32Array;
        readonly parameters: Float32Array;
        forward(ids: Uint32Array, batch: number, steps: number, lastOnly: boolean): QueryGeometryRead;
        lossGradients(windows: Uint32Array, batch: number, windowLength: number, labels?: Int32Array | null): QueryGeometryLoss;
        prefill(prompt: Uint32Array, maxCacheValues: number): QueryGeometryContext;
        free(): void;
    }
    export class QueryBindingCalibration {
        private constructor();
        readonly gain: number;
        readonly informativeRows: number;
        readonly weights: Float32Array;
        free(): void;
    }
    export type QueryCueStatus = "eligible" | "no_projection" | "sparse_both" | "sparse_positive" | "sparse_negative" | "flat" | "inverted";
    export interface QueryCueSupport {
        pooled: QueryCueStatus;
        lags: { lag: number; positives: number; negatives: number; status: QueryCueStatus }[];
    }
    export class QueryBindingReadout {
        private constructor();
        readonly itemMassGain: number;
        readonly itemMassMix: number;
        calibrateAdaptiveItemMass(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number): QueryBindingReadout;
        readonly usesCueMatch: boolean;
        readonly usesCueExcess: boolean;
        cueLiftWeights(ids: Uint32Array, batch: number, steps: number, cue: number): Float32Array;
        forwardWithCue(ids: Uint32Array, batch: number, steps: number, cue: number): [Float32Array, Float32Array, Float32Array, Uint32Array];
        calibrateExcessItemMass(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number): QueryBindingReadout;
        readonly hasCueCalibration: boolean;
        readonly calibratedCueLags: Uint32Array;
        readonly cueSwap: Uint32Array;
        withCueSwap(start: number, span: number): QueryBindingReadout;
        readonly cueSites: Uint32Array;
        withCueSwapSite(start: number, span: number, offset: number): QueryBindingReadout;
        readonly cueRouteWeight: number | undefined;
        readonly cueRouteFields: Uint32Array;
        readonly recordContrastGain: number;
        readonly recordMassMix: number;
        readonly recordAliasRule: 'mentioned' | 'pair_first' | undefined;
        readonly recordAliasGain: number;
        readonly recordBoundaryRule: 'uniform' | 'radial' | 'reverse' | 'signed_linear' | 'signed_mobius' | 'signed_geometric_mobius' | undefined;
        readonly recordBoundaryGain: number;
        readonly recordBoundaryReject: number | undefined;
        readonly recordBoundaryPivot: number | undefined;
        readonly recordDirectionGain: number;
        readonly usesFusedRecordDirection: boolean;
        readonly recordDirectionPairs: Uint32Array;
        readonly recordDirectionTriples: Uint32Array;
        readonly recordQueryFieldAnchors: Uint32Array;
        readonly recordQueryFieldContrasts: Uint32Array;
        readonly recordQueryFieldRule: 'ambient' | 'parallel' | undefined;
        readonly recordQueryFieldMaxTurn: number | undefined;
        readonly recordQueryFallbackGain: number | undefined;
        withRecordQueryFallback(field: QueryBindingReadout): QueryBindingReadout;
        calibrateRecordQueryField(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number, anchors: Uint32Array, contrasts: Uint32Array, max_turn: number, rule: 'ambient' | 'parallel'): QueryBindingReadout;
        resolveRecordDirections(sources: Uint32Array, contrasts: Uint32Array): Uint32Array;
        resolveRecordDirectionsWithDrift(sources: Uint32Array, contrasts: Uint32Array, max_turn: number): Uint32Array;
        resolveRecordDirectionsWithRule(sources: Uint32Array, contrasts: Uint32Array, rule: 'strong_tangent' | 'cosine' | 'paired_cosine' | 'chord_cosine' | 'tangent_cosine' | 'tangent_agreement'): Uint32Array;
        calibrateRecordDirection(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number, pairs: Uint32Array): QueryBindingReadout;
        calibrateFusedRecordDirection(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number, pairs: Uint32Array): QueryBindingReadout;
        calibrateGuardedRecordDirection(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number, sources: Uint32Array, contrasts: Uint32Array, max_turn: number): QueryBindingReadout;
        calibrateNearbyRecordDirection(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number, sources: Uint32Array, contrasts: Uint32Array, max_turn: number): QueryBindingReadout;
        calibrateTransportedRecordDirection(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number, sources: Uint32Array, contrasts: Uint32Array, max_turn: number): QueryBindingReadout;
        calibrateConsensusRecordDirection(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number, triples: Uint32Array): QueryBindingReadout;
        calibrateRecordBoundary(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number, reject: number, rule: 'uniform' | 'radial' | 'reverse' | 'signed_linear' | 'signed_mobius' | 'signed_geometric_mobius'): QueryBindingReadout;
        calibrateRecordAliases(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number, rule: 'mentioned' | 'pair_first'): QueryBindingReadout;
        readBatchSize(rows: number, steps: number, cue: number): number;
        readonly cueResponse: 'mobius' | 'clipped_linear' | undefined;
        readonly cueResponseMix: number;
        calibrateCueResponse(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number, kind: 'mobius' | 'clipped_linear'): QueryBindingReadout;
        calibrateRecordMass(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number): QueryBindingReadout;
        readonly recordItemOffset: number | undefined;
        calibrateRecordContrast(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number, itemOffset: number): QueryBindingReadout;
        calibrateCueRoute(ids: Uint32Array, batch: number, steps: number, labels: Uint32Array, cue: number): QueryBindingReadout;
        calibrateCueRouteFields(ids: Uint32Array, batch: number, steps: number, labels: Uint32Array, cue: number, fields: Uint32Array): QueryBindingReadout;
        cueMatchLags(ids: Uint32Array, batch: number, steps: number, cue: number): Uint32Array;
        calibrateLaggedCueMatch(ids: Uint32Array, batch: number, steps: number, labels: Uint32Array, cue: number): QueryBindingReadout;
        calibrateLaggedCueContrast(ids: Uint32Array, batch: number, steps: number, cue: number): QueryBindingReadout;
        calibrateSharedCueMatch(ids: Uint32Array, batch: number, steps: number, labels: Uint32Array, cue: number): QueryBindingReadout;
        calibrateSharedCueContrast(ids: Uint32Array, batch: number, steps: number, cue: number): QueryBindingReadout;
        cueContrastSupport(ids: Uint32Array, batch: number, steps: number, cue: number): QueryCueSupport;
        cueMatchSupport(ids: Uint32Array, batch: number, steps: number, labels: Uint32Array, cue: number): QueryCueSupport;
        mineCueNegatives(ids: Uint32Array, batch: number, steps: number, cue: number): Uint32Array;
        calibrateCueContrast(ids: Uint32Array, batch: number, steps: number, cue: number): QueryBindingReadout;
        calibrateCueMatch(ids: Uint32Array, batch: number, steps: number, labels: Uint32Array, cue: number): QueryBindingReadout;
        cueMatchScores(ids: Uint32Array, batch: number, steps: number, cue: number): Float32Array;
        calibrateGuardedItemMass(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number, matchCue: boolean): QueryBindingReadout;
        calibrateItemMass(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, cue: number): QueryBindingReadout;
        readonly pairs: Uint32Array;
        readonly parameters: Float32Array;
        readonly offsets: Float32Array;
        checkpoint(): QueryGeometryCheckpoint;
        forward(ids: Uint32Array, batch: number, steps: number, cue: number): QueryGeometryRead;
        cached(context: QueryGeometryBlendContext, cue: number): QueryGeometryRead;
        free(): void;
    }
    export class QueryBindingTransport {
        private constructor();
        readonly rank: number;
        readonly pairs: Uint32Array;
        alignments(batch: number, slot_ids: Uint32Array, features: Float32Array): Float64Array;
        orientFeatures(batch: number, slot_ids: Uint32Array, features: Float32Array, threshold: number): Float32Array;
        free(): void;
    }
    export class QueryFrameAlignment {
        private constructor();
        readonly ranks: Uint32Array;
        readonly maxRelativeErrors: Float64Array;
        readonly frame: Float32Array | undefined;
        transportPairBinding(weights: Float32Array): Float32Array;
        free(): void;
    }
    export class QueryPairRows {
        private constructor();
        /** Empty except for forwardPairBinding. */
        readonly bindingFeatures: Float32Array;
        /** Empty for forwardPairRows. */
        readonly contrasts: Float32Array;
        readonly logits: Float32Array;
        readonly signals: Float32Array;
        free(): void;
    }
    export class QueryGeometryRead {
        private constructor();
        readonly logits: Float32Array;
        readonly weights: Float32Array;
        free(): void;
    }
    export class QueryGeometryLoss {
        private constructor();
        readonly rawGainGradient: number;
        readonly selfBiasGradient: number;
        stepWithGainAndSelfAtDistance(distance: number): QueryGeometryRouter;
        stepWithGainAtDistance(distance: number): QueryGeometryRouter;
        stepSplitGainAtDistance(distance: number, gainShare: number): QueryGeometryRouter;
        readonly qkvGradients: Float32Array | undefined;
        sgdJoint(gateRate: number, qkvRate: number): QueryGeometryRouter;
        merge(other: QueryGeometryLoss): QueryGeometryLoss;
        readonly loss: number;
        readonly targetTokens: number;
        readonly gradients: Float32Array;
        sgd(rate: number): QueryGeometryRouter;
        readonly featureCenters: Float32Array;
        readonly featureVariances: Float64Array;
        stepAtDistance(distance: number): QueryGeometryRouter;
        stepCenteredAtDistance(distance: number): QueryGeometryRouter;
        stepPivotAtDistance(distance: number, pivot: Float64Array, mobility: number): QueryGeometryRouter;
        stepVarianceAtDistance(distance: number, damping: number, referenceVariance?: number | null): QueryGeometryRouter;
        sgdCentered(rate: number): QueryGeometryRouter;
        sgdIntercepts(rate: number): QueryGeometryRouter;
        free(): void;
    }
    export class QueryGeometryBlend {
        private constructor();
        withoutQueryBias(): QueryGeometryBlend;
        withKeyTilt(): QueryGeometryBlend;
        withQueryAxis(axis: number): QueryGeometryBlend;
        readonly queryAxis: number | undefined;
        readonly queryDirections: Float32Array | undefined;
        withQueryDirections(directions: Float32Array): QueryGeometryBlend;
        withQueryFrame(frame: Float32Array): QueryGeometryBlend;
        fitPairAlignment(batch: number, pairs: Uint32Array, source: Float32Array, target: Float32Array): QueryFrameAlignment;
        transportPairBinding(weights: Float32Array, frame: Float32Array): Float32Array;
        withValueAlignment(mode: 'signed' | 'magnitude' | 'additive' | 'amplitude' | 'competition' | 'square' | 'radial_odd' | 'radial_even'): QueryGeometryBlend;
        withAmplitudeInteraction(magnitudeOnly: boolean): QueryGeometryBlend;
        withoutAmplitudeInteraction(): QueryGeometryBlend;
        withAmplitudeProxy(offset: number, slope: number): QueryGeometryBlend;
        withoutValueAlignment(): QueryGeometryBlend;
        fitQueryDirections(windows: Uint32Array, batch: number, windowLength: number, pairMix: number): QueryGeometryBlend;
        withKeyResidual(slopes: Float32Array, magnitudeOnly: boolean): QueryGeometryBlend;
        withoutKeyResidual(): QueryGeometryBlend;
        withQuadraticResidual(slopes: Float32Array, radiusSquared: boolean): QueryGeometryBlend;
        withoutQuadraticResidual(): QueryGeometryBlend;
        readonly featureKind: string;
        readonly usesKeyTilt: boolean;
        readonly parameters: Float32Array;
        checkpoint(): QueryGeometryCheckpoint;
        forward(ids: Uint32Array, batch: number, steps: number, lastOnly: boolean): QueryGeometryRead;
        forwardTop1(ids: Uint32Array, batch: number, steps: number, lastOnly: boolean): QueryGeometryRead;
        forwardKeyMargin(ids: Uint32Array, batch: number, steps: number, lastOnly: boolean, retain: number): QueryGeometryRead;
        lossGradients(windows: Uint32Array, batch: number, windowLength: number, labels?: Int32Array | null): QueryGeometryBlendLoss;
        pairedLossGradients(windows: Uint32Array, batch: number, windowLength: number, pairMix: number): QueryGeometryBlendLoss;
        discoverMassPairs(windows: Uint32Array, batch: number, windowLength: number, minContexts: number): Uint32Array;
        discoverControlledMassPairs(windows: Uint32Array, batch: number, windowLength: number, minContexts: number): Uint32Array;
        pairMassLogits(reference: Float32Array, candidate: Float32Array, pairs: Uint32Array): Float32Array;
        composePairMassLogits(batch: number, reference: Float32Array, first: Float32Array, firstPairs: Uint32Array, second: Float32Array, secondPairs: Uint32Array): Float32Array;
        fitSoftSwitchGate(batch: number, baseline: Float32Array, candidate: Float32Array, targets: Uint32Array, alternatives: Uint32Array, probabilities: Float64Array): Float64Array;
        switchGateLogits(batch: number, baseline: Float32Array, candidate: Float32Array, threshold: number): Float32Array;
        fitMatchedBindingPrior(batch: number, reference: Float32Array, logits: Float32Array, targets: Uint32Array, pairs: Uint32Array): Float32Array;
        bindingPriorLogits(batch: number, logits: Float32Array, pairs: Uint32Array, offsets: Float32Array): Float32Array;
        pairScaleLogits(batch: number, logits: Float32Array, pairs: Uint32Array, between: number, within: number): Float32Array;
        fitPairScales(batch: number, logits: Float32Array, teacherLogits: Float32Array, pairs: Uint32Array, tied: boolean): Float64Array;
        forwardPairRows(ids: Uint32Array, batch: number, steps: number): QueryPairRows;
        forwardPairEvidence(ids: Uint32Array, batch: number, steps: number, pairs: Uint32Array): QueryPairRows;
        bindingAttentionParameterCount(): number;
        fitBindingAttention(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, pairs: Uint32Array, cue: number): Float32Array;
        fitMatchedBindingAttention(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, pairs: Uint32Array, cue: number): Float32Array;
        calibrateMatchedBindingAttention(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, pairs: Uint32Array, cue: number, parameters: Float32Array): Float32Array;
        calibrateBindingReadout(ids: Uint32Array, batch: number, steps: number, targets: Uint32Array, pairs: Uint32Array, cue: number, parameters: Float32Array): QueryBindingReadout;
        restoreBindingReadout(payload: Uint8Array, expected_id: string): QueryBindingReadout;
        forwardBindingAttention(ids: Uint32Array, batch: number, steps: number, pairs: Uint32Array, cue: number, parameters: Float32Array): QueryGeometryRead;
        forwardPairBinding(ids: Uint32Array, batch: number, steps: number, pairs: Uint32Array, positions: Uint32Array): QueryPairRows;
        fitPairBinding(batch: number, logits: Float32Array, targets: Uint32Array, pairs: Uint32Array, features: Float32Array): Float32Array;
        calibratePairBinding(batch: number, logits: Float32Array, targets: Uint32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array): QueryBindingCalibration;
        bindingPairLogits(batch: number, logits: Float32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array): Float32Array;
        bindingPairCommitments(batch: number, logits: Float32Array, pairs: Uint32Array, features: Float32Array): Float64Array;
        fitPairBindingProfile(batch: number, logits: Float32Array, targets: Uint32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array): Float64Array;
        profiledBindingLogits(batch: number, logits: Float32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, gains: Float64Array): Float32Array;
        guardedBindingLogits(batch: number, logits: Float32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, gains: Float64Array, referenceGain: number): Float32Array;
        bindingPairConcordances(batch: number, logits: Float32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array): Float64Array;
        supportedBindingMixWeights(batch: number, route: Float64Array, pooled: Float64Array, conditional: Float64Array, coordinates: Float64Array, anchors: Float64Array): Float64Array;
        fitBindingInputTransport(batch: number, pairs: Uint32Array, slot_ids: Uint32Array, features: Float32Array): QueryBindingTransport;
        bindingInputAlignments(batch: number, pairs: Uint32Array, slot_ids: Uint32Array, features: Float32Array): Float64Array;
        bindingItemSpreads(batch: number, pairs: Uint32Array, features: Float32Array): Float64Array;
        bindingSourceAffinities(batch: number, logits: Float32Array, pairs: Uint32Array): Float64Array;
        fitPairBindingMix(batch: number, logits: Float32Array, targets: Uint32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, first: Float64Array, second: Float64Array, firstCoordinates?: Float64Array, secondCoordinates?: Float64Array): number;
        mixedBindingLogits(batch: number, logits: Float32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, first: Float64Array, second: Float64Array, secondWeight: number, firstCoordinates?: Float64Array, secondCoordinates?: Float64Array): Float32Array;
        fitPairBindingRouter(batch: number, logits: Float32Array, targets: Uint32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, first: Float64Array, second: Float64Array, route: Float64Array, firstCoordinates?: Float64Array, secondCoordinates?: Float64Array): Float64Array;
        fitSoftPairBindingRouter(batch: number, logits: Float32Array, targets: Uint32Array, alternatives: Uint32Array, probabilities: Float64Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, first: Float64Array, second: Float64Array, route: Float64Array, firstCoordinates?: Float64Array, secondCoordinates?: Float64Array): Float64Array;
        fitSoftPairBindingRetention(batch: number, logits: Float32Array, targets: Uint32Array, alternatives: Uint32Array, probabilities: Float64Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, first: Float64Array, second: Float64Array, route: Float64Array, pooled: Float64Array, conditional: Float64Array, levels: Float64Array, firstCoordinates?: Float64Array, secondCoordinates?: Float64Array): Float64Array;
        fitSoftPairBindingSignedPath(batch: number, logits: Float32Array, targets: Uint32Array, alternatives: Uint32Array, probabilities: Float64Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, first: Float64Array, second: Float64Array, start: Float64Array, end: Float64Array, positions: Float64Array, span: Float64Array, firstCoordinates?: Float64Array, secondCoordinates?: Float64Array): Float64Array;
        signedBindingPathMixWeights(batch: number, start: Float64Array, end: Float64Array, positions: Float64Array, span: Float64Array, fractions: Float64Array): Float64Array;
        bindingFocusCoordinates(batch: number, positions: Float64Array, span: Float64Array, slope: number): Float64Array;
        fitSoftPairBindingRadialPath(batch: number, logits: Float32Array, targets: Uint32Array, alternatives: Uint32Array, probabilities: Float64Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, first: Float64Array, second: Float64Array, start: Float64Array, end: Float64Array, positions: Float64Array, span: Float64Array, firstCoordinates?: Float64Array, secondCoordinates?: Float64Array): Float64Array;
        radialBindingPathMixWeights(batch: number, start: Float64Array, end: Float64Array, positions: Float64Array, span: Float64Array, fractions: Float64Array): Float64Array;
        fitSoftPairBindingLift(batch: number, logits: Float32Array, targets: Uint32Array, alternatives: Uint32Array, probabilities: Float64Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, first: Float64Array, second: Float64Array, route: Float64Array, exposure: Float64Array, firstCoordinates?: Float64Array, secondCoordinates?: Float64Array): Float64Array;
        fitSoftPairBindingPath(batch: number, logits: Float32Array, targets: Uint32Array, alternatives: Uint32Array, probabilities: Float64Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, first: Float64Array, second: Float64Array, start: Float64Array, end: Float64Array, firstCoordinates?: Float64Array, secondCoordinates?: Float64Array): Float64Array;
        bindingPathMixWeights(batch: number, start: Float64Array, end: Float64Array, fraction: number): Float64Array;
        fitSoftPairBindingWidth(batch: number, logits: Float32Array, targets: Uint32Array, alternatives: Uint32Array, probabilities: Float64Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, first: Float64Array, second: Float64Array, route: Float64Array, pooled: Float64Array, conditional: Float64Array, coordinates: Float64Array, knots: Float64Array, retention: Float64Array, firstCoordinates?: Float64Array, secondCoordinates?: Float64Array): Float64Array;
        retainedBindingMixWeights(batch: number, route: Float64Array, pooled: Float64Array, conditional: Float64Array, levels: Float64Array, retention: Float64Array): Float64Array;
        anchoredBindingMixWeights(batch: number, route: Float64Array, pooled: Float64Array, conditional: Float64Array, coordinates: Float64Array, knots: Float64Array, retention: Float64Array, centerWidth?: number): Float64Array;
        liftedBindingMixLogits(batch: number, logits: Float32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, first: Float64Array, second: Float64Array, route: Float64Array, exposure: Float64Array, fraction: number, firstCoordinates?: Float64Array, secondCoordinates?: Float64Array): Float32Array;
        routedBindingMixLogits(batch: number, logits: Float32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, first: Float64Array, second: Float64Array, route: Float64Array, endpoints: Float64Array, firstCoordinates?: Float64Array, secondCoordinates?: Float64Array): Float32Array;
        bindingSourceAffinityLogits(batch: number, logits: Float32Array, pairs: Uint32Array, affinities: Float64Array): Float32Array;
        bindingCurveFactors(batch: number, logits: Float32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, referenceGain: number, coordinates?: Float64Array): Float64Array;
        static selectBindingCurveGroups(rows: number, factors: Float64Array, knownRows: number, groupRows: number, budget: number): Uint32Array;
        fitPairBindingConcordance(batch: number, logits: Float32Array, targets: Uint32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array): Float64Array;
        concordantBindingLogits(batch: number, logits: Float32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, gains: Float64Array, referenceGain?: number): Float32Array;
        fitPairBindingOpposition(batch: number, logits: Float32Array, targets: Uint32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, referenceGain?: number): Float64Array;
        oppositionBindingLogits(batch: number, logits: Float32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, gains: Float64Array): Float32Array;
        fitPairBindingCurve(batch: number, logits: Float32Array, targets: Uint32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, referenceGain?: number, coordinates?: Float64Array): Float64Array;
        curvedBindingLogits(batch: number, logits: Float32Array, pairs: Uint32Array, features: Float32Array, weights: Float32Array, gains: Float64Array, coordinates?: Float64Array): Float32Array;
        fitPairResidual(batch: number, logits: Float32Array, teacher: Float32Array, pairs: Uint32Array, signals: Float32Array, contrasts: Float32Array): number;
        fitPairTempering(batch: number, logits: Float32Array, targets: Uint32Array, pairs: Uint32Array, contrasts: Float32Array): number;
        temperedPairLogits(batch: number, logits: Float32Array, pairs: Uint32Array, contrasts: Float32Array, strength: number): Float32Array;
        fitPairCoupling(batch: number, logits: Float32Array, targets: Uint32Array, pairs: Uint32Array, signals: Float32Array, anchors: Float32Array, contrasts: Float32Array, interaction: boolean): Float64Array;
        coupledPairLogits(batch: number, logits: Float32Array, pairs: Uint32Array, signals: Float32Array, anchors: Float32Array, contrasts: Float32Array, weights: Float64Array, interaction: boolean): Float32Array;
        pairResidualLogits(batch: number, logits: Float32Array, pairs: Uint32Array, signals: Float32Array, contrasts: Float32Array, gain: number): Float32Array;
        fitRoutedPairScales(batch: number, logits: Float32Array, teacherLogits: Float32Array, pairs: Uint32Array, signals: Float32Array): Float64Array;
        routedPairLogits(batch: number, logits: Float32Array, pairs: Uint32Array, signals: Float32Array, scales: Float64Array): Float32Array;
        prefillPair(prompt: Uint32Array, maxCacheValues: number): QueryGeometryBlendContext;
        pairScaleGradients(batch: number, logits: Float32Array, teacherLogits: Float32Array, pairs: Uint32Array, between: number, within: number): Float64Array;
        distillLossGradients(prompts: Uint32Array, batch: number, steps: number, teacherLogits: Float32Array): QueryGeometryBlendLoss;
        pairedMassLossGradients(windows: Uint32Array, batch: number, windowLength: number, pairMix: number, reference: Float32Array, pairs: Uint32Array): QueryGeometryBlendLoss;
        expertContrastGradients(windows: Uint32Array, batch: number, windowLength: number, pairMix: number, contrastMix: number): QueryGeometryBlendLoss;
        expertLogRiskGradients(windows: Uint32Array, batch: number, windowLength: number, pairMix: number, contrastMix: number, offset: number): QueryGeometryBlendLoss;
        calibratePairs(windows: Uint32Array, batch: number, windowLength: number, pairMix: number): QueryGeometryCalibration;
        prefill(prompt: Uint32Array, maxCacheValues: number): QueryGeometryBlendContext;
        prefillTop1(prompt: Uint32Array, maxCacheValues: number): QueryGeometryBlendContext;
        prefillKeyMargin(prompt: Uint32Array, maxCacheValues: number, retain: number): QueryGeometryBlendContext;
        free(): void;
    }
    export class QueryGeometryCalibration {
        private constructor();
        readonly features: Float32Array;
        readonly risks: Float64Array;
        readonly choices: Uint32Array;
        readonly bestExpert: number;
        blockStability(pairsPerBlock: number): QueryGeometryStability;
        selector(swapped: boolean): QueryGeometryBlend;
        free(): void;
    }
    export class QueryGeometryStability {
        private constructor();
        readonly blocks: number;
        readonly agreements: Uint32Array;
        readonly choices: Uint32Array;
        selector(swapped: boolean): QueryGeometryBlend;
        free(): void;
    }
    export class QueryGeometryBlendLoss {
        private constructor();
        readonly loss: number;
        readonly targetTokens: number;
        readonly gradients: Float32Array;
        readonly featureMeanSquares: Float64Array;
        readonly featureGram: Float64Array;
        readonly expertPairRisks: Float64Array | undefined;
        stepRmsAtDistance(distance: number, damping: number): QueryGeometryBlend;
        stepGramAtDistance(distance: number, damping: number): QueryGeometryBlend;
        stepSlopeRmsAtDistance(distance: number, damping: number): QueryGeometryBlend;
        stepKeyResidualAtDistance(distance: number): QueryGeometryBlend;
        stepQuadraticResidualAtDistance(distance: number): QueryGeometryBlend;
        stepAmplitudeInteractionAtDistance(distance: number): QueryGeometryBlend;
        stepAtDistance(distance: number, interceptsOnly: boolean): QueryGeometryBlend;
        free(): void;
    }
    export class QueryGeometryBlendContext {
        private constructor();
        pairValueContrasts(pairs: Uint32Array): Float32Array;
        bindingAttention(pairs: Uint32Array, cue: number, parameters: Float32Array): QueryGeometryRead;
        pairBindingFeatures(pairs: Uint32Array, positions: Uint32Array): Float32Array;
        readonly pairSignal: number | undefined;
        readonly tokenCount: number;
        readonly cacheValues: number;
        readonly lastWeights: Float32Array;
        nextLogits(): Float32Array;
        withSuffix(ids: Uint32Array): QueryGeometryBlendContext;
        free(): void;
    }
    export class QueryGeometryContext {
        private constructor();
        readonly tokenCount: number;
        readonly cacheValues: number;
        readonly lastWeights: Float32Array;
        nextLogits(): Float32Array;
        withSuffix(ids: Uint32Array): QueryGeometryContext;
        free(): void;
    }
    /** Requires nn. Immutable subset measurements for one pair and prompt. */
    export class CausalLmWaveAtlas {
        private constructor();
        reportJson(): string;
        frameJson(timestamp: number): string;
        free(): void;
    }
    /** Requires nn. Gradient of the selected-token mean before either optimizer acts. */
    export class CausalLmWaveGradient {
        private constructor();
        contrastJson(): string;
        readonly objectiveLoss: number;
        readonly targetTokens: number;
        readonly atlasVolume: number;
        readonly geometryGradient: Float32Array;
        /** Exclusive query ends and flat [spans, heads, 3] credit. Empty for other calls. */
        readonly rowEnds: Uint32Array;
        readonly spanGeometryGradients: Float32Array;
        readonly qkvGradient: Float32Array;
        readonly qkvShape: Uint32Array;
        free(): void;
    }
    /** Inference-only branch with snapshot-bound KV history and wave coordinates. */
    export class NativeCausalLmWaveContext {
        private constructor();
        readonly servingId: string;
        readonly geometrySteps: number;
        readonly qkvSteps: number;
        readonly tokenIds: Uint32Array;
        readonly cacheValues: number;
        readonly maxCacheValues: number;
        nextLogits(): Float32Array;
        withSuffix(ids: Uint32Array): NativeCausalLmWaveContext;
        probeSuffixAtlas(ids: Uint32Array, target: number, alternative: number): CausalLmWaveAtlas;
        append(tokenId: number): void;
        free(): void;
    }
    /** Requires nn. One wave-aware model snapshot with two independent optimizer clocks. */
    export class NativeCausalLmWaveAttention {
        private constructor();
        readonly coefficients: Float32Array;
        readonly servingId: string;
        prefill(prompt: Uint32Array, maxCacheValues: number): NativeCausalLmWaveContext;
        readonly geometrySteps: number;
        readonly qkvSteps: number;
        configJson(): string;
        probeAtlas(ids: Uint32Array, target: number, alternative: number): CausalLmWaveAtlas;
        indexedGradients(ids: Uint32Array, target: number, alternative: number): CausalLmWaveGradient;
        indexedRowGradients(ids: Uint32Array, target: number, alternative: number,
            rowStart: number, rowEnd: number): CausalLmWaveGradient;
        indexedPartitionGradients(ids: Uint32Array, target: number, alternative: number,
            rowEnds: Uint32Array): CausalLmWaveGradient;
        stepGuardedIndexedJson(...args: [ids: Uint32Array, target: number, alternative: number,
            controlIds: Uint32Array, controlTarget: number, controlAlternative: number,
            heads: Uint32Array, geometryRate: number, minGain: number, maxMarginDrop: number,
            maxFisherRao: number,
            ...bounds: [rowStart?: undefined, rowEnd?: undefined] | [rowStart: number, rowEnd: number]]): string;
        stepIndexedJson(ids: Uint32Array, target: number, alternative: number, geometryRate: number, qkvRate: number, weightDecay: number): string;
        logits(ids: Uint32Array, batch: number, steps: number, lastOnly: boolean): Float32Array;
        gradients(ids: Uint32Array, batch: number, steps: number, labels: Int32Array | null, smoothing: number): CausalLmWaveGradient;
        stepWindowsJson(ids: Uint32Array, batch: number, steps: number, labels: Int32Array | null, smoothing: number, geometryRate: number, qkvRate: number, weightDecay: number): string;
        checkpoint(): QueryGeometryCheckpoint;
        free(): void;
    }
    /** Requires nn. One immutable native GPT-2-format decoder in WASM host memory. */
    export class NativeCausalLm {
        boundRoleContinuationBudgetJson(path: string, prefixTokens: number, suffixTokens: number, decisions: number, position: number, bindingJson: string): string;
        private constructor();
        static fromGpt2(config: string, weights: Uint8Array): NativeCausalLm;
        waveAttention(layer: number, configJson: string, coefficients?: Float32Array | null): NativeCausalLmWaveAttention;
        waveAttentionFromQkv(payload: Uint8Array, expectedId: string, configJson: string, coefficients?: Float32Array | null): NativeCausalLmWaveAttention;
        restoreWaveAttention(payload: Uint8Array, expectedId: string): NativeCausalLmWaveAttention;
        /** Requires wasm-gpt2-blob-import. Reads a GPT-2 Blob in slices; an untied config requires lm_head.weight. */
        static fromGpt2Blob(config: string, weights: Blob): Promise<NativeCausalLm>;
        /** Requires wasm-gpt2-blob-import. Observe or cancel the same staged loader. */
        static startGpt2Blob(config: string, weights: Blob): CausalLmGpt2BlobImport;
        readonly baseModelIdentity: string;
        /** Build-level policy for the host attention reference and VJP. */
        readonly hostAttentionExp: "platform_f32_f64.v1" | "portable_libm_exp_f64.v1";
        /** Build-level policy for scalar tanh in host GELU and its derivative. */
        readonly hostGeluTanh: "platform_tanh_f32.v1" | "portable_libm_tanh_f32.v1";
        readonly readoutAccumulator: CausalLmReadoutAccumulator;
        readonly forwardReadoutStorage: CausalLmForwardReadoutStorage;
        /** Size of one interleaved vocabulary weight payload; not the model's total memory. */
        readonly readoutPanelBytes: number;
        /** Zero until this view has an explicit inference panel. */
        readonly preparedReadoutPanelBytes: number;
        /** Build capability, not a promise that this call used a prepared panel. */
        readonly readoutPanelLaneKernel: "portable_rust" | "wasm_simd128_x2";
        /** Return a new inference view; the caller owns it. Throws if the payload exceeds the cap. */
        withPreparedReadoutPanels(maxPanelBytes: number): NativeCausalLm;
        withReadoutAccumulator(policy: CausalLmReadoutAccumulator): NativeCausalLm;
        withForwardReadoutStorage(storage: CausalLmForwardReadoutStorage): NativeCausalLm;
        withLora(layer: number, rank: number, alpha: number): NativeCausalLm;
        /** Promote the current LoRA to fixed base state without merging or rounding its weights. */
        freezeLora(): NativeCausalLm;
        readonly frozenLoraArtifactId: string | undefined;
        frozenLoraJson(): string;
        withSingleGeometryAt(path: string): NativeCausalLm;
        withDampedPrefixTransport(path: string, optionsJson?: string | null): NativeCausalLm;
        withKeyedDampedPrefixTransport(path: string, optionsJson?: string | null): NativeCausalLm;
        dampedPrefixTransportRetention(path: string): number;
        readonly loraArtifactId: string | undefined;
        withLoraJson(payload: string, expectedId: string): NativeCausalLm;
        loraJson(): string;
        withGeometry(artifact: GeometryAdapterArtifact): NativeCausalLm;
        geometryArtifact(): GeometryAdapterArtifact | undefined;
        nextLogits(promptJson: string): Float32Array;
        prefill(promptIds: Uint32Array, maxCacheValues: number): NativeCausalLmContext;
        restoreQueryGeometry(payload: Uint8Array, expectedId: string): QueryGeometryRouter;
        restoreQueryBlend(payload: Uint8Array, expectedId: string): QueryGeometryBlend;
        restoreQueryAdamW(payload: Uint8Array, expectedId: string): QueryGeometryAdamW;
        queryGeometry(layer: number, parameters: Float32Array, curvature: number, radius: number, rawGain: number, decay: number): QueryGeometryRouter;
        queryEnergy(layer: number, parameters: Float32Array, curvature: number, radius: number, rawGain: number, decay: number): QueryGeometryRouter;
        metricEncoder(layer: number, dimension: number, parameters: Float32Array, rawGain: Float32Array, curvature: number, radius: number): MetricEncoder;
        routerPrefill(layer: number, router: ProjectedQueryMixture, prompt: Uint32Array, maxCacheValues: number): ProjectedQueryContext;
        routerLogits(layer: number, router: ProjectedQueryMixture, ids: Uint32Array, lastOnly: boolean): Float32Array;
        routerLossGradients(layer: number, router: ProjectedQueryMixture, windows: Uint32Array, labels?: Int32Array | null): CausalLmRouterLoss;
        prepareKeyedReadout(path: string, prompt: Uint32Array, maxCacheValues: number): NativeCausalLmKeyedReadout;
        prepareTokenRoutedReadout(path: string, prompt: Uint32Array, maxCacheValues: number, position: number, positiveId: number, negativeId: number): NativeCausalLmKeyedReadout;
        prepareBoundRolePrefix(path: string, prompt: Uint32Array, maxCacheValues: number, bindingJson: string): NativeCausalLmBoundRolePrefix;
        prepareBoundRoleReadout(path: string, prompt: Uint32Array, maxCacheValues: number, routeJson: string, bindingJson: string): NativeCausalLmBoundRoleReadout;
        fitTokenCueAxisJson(path: string, flat: Uint32Array, lengths: Uint32Array, targets: Uint32Array, position: number, gain: number, maxCacheValues: number): string;
        /** Preflight only: chunk schedule, rectangular attention pairs and geometry prefix work. */
        planChunkedPrefillJson(promptTokens: number, maxCacheValues: number, maxChunkSteps?: number): string;
        /** Prefill a known prompt in bounded chunks with one terminal vocabulary projection. */
        prefillChunked(promptIds: Uint32Array, maxCacheValues: number, maxChunkSteps?: number): NativeCausalLmContext;
        /** Opt in to skipping unused final-block outputs; preserves complete K/V. */
        prefillChunkedLastOutput(promptIds: Uint32Array, maxCacheValues: number, maxChunkSteps?: number): NativeCausalLmContext;
        /** Geometry-only full-vocabulary VJP. Objective JSON kind: set, menu (gold_index, mix), or subset (accepted_indices). */
        geometryLineGradients(prompt: Uint32Array, content: Uint32Array, lengths: Uint32Array, stopId: number, objective: string, maxTileValues?: number): CausalLmLineGradients;
        geometryTokenMenuGradients(prompt: Uint32Array, choices: Uint32Array, goldIndex: number, mix: number): CausalLmLineGradients;
        /** One last-position readout; choices are sorted unique vocabulary IDs. No geometry required. */
        scoreTokenMenuJson(prompt: Uint32Array, choices: Uint32Array, goldIndex: number): string;
        geometryUnitPairAlignmentJson(left: CausalLmLineGradients, right: CausalLmLineGradients): string;
        stepGeometryUnitPair(left: CausalLmLineGradients, right: CausalLmLineGradients, memberL2: number): CausalLmUnitPairStep;
        lineAdaptationGradients(prompt: Uint32Array, content: Uint32Array, lengths: Uint32Array, stopId: number, objective: string, mode: "lora" | "geometry" | "joint", maxTileValues?: number): CausalLmLineGradients;
        stepLineGradientAtDistance(gradients: CausalLmLineGradients, targetL2: number): CausalLmLineRayStep;
        stepLineAdaptationSgd(gradients: CausalLmLineGradients, learningRate: number): NativeCausalLm;
        stepLineGeometrySgd(gradients: CausalLmLineGradients, learningRate: number): NativeCausalLm;
        declaredSetNllJson(batch: CausalLmDeclaredBatch): string;
        stepDeclaredSetGeometryAtDistance(batch: CausalLmDeclaredBatch, distance: number): CausalLmDeclaredStep;
        free(): void;
    }
    /** Retains immutable prefixes for up to 64 pairs without consuming the input handles. */
    export class NativeCausalLmPairedRoleBank {
        constructor();
        static withRoutePolicy(policy: PairedRoleRoutePolicy): NativeCausalLmPairedRoleBank;
        readonly routePolicy: PairedRoleRoutePolicy;
        readonly pairCount: number;
        add(first: NativeCausalLmKeyedReadout, second: NativeCausalLmKeyedReadout, firstId: number, secondId: number): void;
        /** PairedRoleBankStep as JSON. A veto returns the original role. */
        proposeStepJson(primaryIndex: number, shared: Float32Array, role: Float32Array, gain: number, site: CausalLmRoleSite, maxDistance: number, direction: PairedRoleDirection): string;
        /** PairedRoleCommonStep as JSON. All active lanes determine the direction. */
        proposeCommonStepJson(shared: Float32Array, role: Float32Array, gain: number, site: CausalLmRoleSite, maxDistance: number): string;
        free(): void;
    }
    /** Immutable prefix for external cue intervention on the final vocabulary readout. */
    export class NativeCausalLmKeyedReadout {
        private constructor();
        cueRouteJson(): string | undefined;
        readonly width: number;
        readonly tokenCount: number;
        readonly cacheValues: number;
        logits(cue: Float32Array, gain: number, polarityRadius?: number | null): Float32Array;
        tokenNllGradientJson(cue: Float32Array, targetId: number, gain: number, polarityRadius?: number | null): string;
        roleCueLogits(shared: Float32Array, role: Float32Array, gain: number): Float32Array;
        roleCueLogitsAt(shared: Float32Array, role: Float32Array, gain: number, site: CausalLmRoleSite): Float32Array;
        /** Test one candidate; a rejected step returns the original role. */
        proposePairedRoleStepJson(other: NativeCausalLmKeyedReadout, shared: Float32Array, role: Float32Array, firstId: number, secondId: number, gain: number, site: CausalLmRoleSite, maxDistance: number, direction: PairedRoleDirection): string;
        roleCueMarginGradientAtJson(shared: Float32Array, role: Float32Array, preferredId: number, alternativeId: number, gain: number, site: CausalLmRoleSite): string;
        normalizedRoleContrastJson(displacement: Float32Array, preferredId: number, alternativeId: number): string;
        proposeRoleCueMarginJson(shared: Float32Array, role: Float32Array, preferredId: number, alternativeId: number, gain: number, targetMargin: number, maxDistance: number): string;
        roleCueNllGradientJson(shared: Float32Array, role: Float32Array, targetId: number, gain: number): string;
        /** Role placement defaults to history, independently of the objective. */
        pairedRoleCueGradientJson(other: NativeCausalLmKeyedReadout, shared: Float32Array, role: Float32Array, firstId: number, secondId: number, gain: number, objective: PairedGapKind, referenceCenter?: number | null, stiffness?: number | null, site?: CausalLmRoleSite): string;
        withSuffix(suffix: Uint32Array): NativeCausalLmKeyedReadout;
        free(): void;
    }
    /** Read-only progress and cooperative cancellation for one immutable File import. */
    export class CausalLmGpt2BlobImport {
        private constructor();
        progressJson(): string;
        cancel(): boolean;
        /** Repeated calls return the same Promise and model handle. */
        result(): Promise<NativeCausalLm>;
        free(): void;
    }
    /** Frozen content observation before a late absolute route position is supplied. */
    export class NativeCausalLmBoundRolePrefix {
        bindSuffixFromPrefixKeys(suffix: Uint32Array, position: number): NativeCausalLmBoundRoleReadout;
        private constructor();
        readonly tokenCount: number;
        readonly features: Float32Array;
        readonly cacheValues: number;
        bindSuffix(suffix: Uint32Array, routeJson: string): NativeCausalLmBoundRoleReadout;
        probeSuffixPositions(suffix: Uint32Array, positionIds: Uint32Array, routeJson: string): NativeCausalLmPositionedRoleProbe;
        prepareSuffixPositionPair(suffix: Uint32Array, left: Uint32Array, right: Uint32Array, targetId: number, routeJson: string): NativeCausalLmSuffixPositionPair;
        prepareSuffixKeySwapPair(suffix: Uint32Array, planJson: string): NativeCausalLmSuffixKeySwapPair;
        prepareObservedSuffixKeySwapPair(suffix: Uint32Array, planJson: string): NativeCausalLmSuffixKeySwapPair;
        free(): void;
    }
    export class NativeCausalLmPositionedRoleProbe {
        private constructor();
        readonly tokenCount: number;
        readonly cacheValues: number;
        roleLogits(artifact: NativeCausalLmBoundRoleArtifact): Float32Array;
        free(): void;
    }
    export interface CausalLmSuffixViewCredit {
        active: boolean;
        nll: number;
        logp_gradient: [number, number, number, number];
        modulation_logp_gradient: [number, number, number, number] | null;
    }
    export interface CausalLmSuffixPositionCredit {
        schema: "spiraltorch.suffix_position_credit.v1";
        parent_id: string;
        prompt_id: string;
        target_id: number;
        modulation_signal: "cue" | "bound_order" | null;
        preparation_ids: [string, string];
        views: [CausalLmSuffixViewCredit, CausalLmSuffixViewCredit];
    }
    export class NativeCausalLmSuffixPositionPair {
        private constructor();
        readonly promptId: string;
        observeCredit(artifact: NativeCausalLmBoundRoleArtifact): CausalLmSuffixPositionCredit;
        /** Two consecutive vocabulary rows, left then right. */
        roleLogits(artifact: NativeCausalLmBoundRoleArtifact): Float32Array;
        free(): void;
    }
    export class NativeCausalLmSuffixCeTrack {
        private constructor();
        readonly attempts: number;
        readonly committedSteps: number;
        readonly finished: boolean;
        readonly checkpointId: string;
        studentArtifact(): NativeCausalLmBoundRoleArtifact;
        referenceArtifact(): NativeCausalLmBoundRoleArtifact;
        advanceJson(): string;
        replayToCheckpoint(attempts: number, expectedId: string): void;
        free(): void;
    }
    export class NativeCausalLmSuffixKeySwapPair {
        private constructor();
        readonly preparationIds: string[];
        roleLogits(artifact: NativeCausalLmBoundRoleArtifact): Float32Array;
        free(): void;
    }
    export class NativeCausalLmSuffixKeySwapPairs {
        constructor();
        add(pair: NativeCausalLmSuffixKeySwapPair): void;
        free(): void;
    }
    export class NativeCausalLmSuffixPositionPairs {
        constructor();
        add(pair: NativeCausalLmSuffixPositionPair): void;
        free(): void;
    }
    export class NativeCausalLmBoundRoleReadout {
        observedSuffixBoundKeys(): {status:"unique";inspected:number;offsets:[number,number];ids:[number,number]} | {status:"missing"|"ambiguous"|"identical_bound_ids";inspected:number};
        observeCompanions(prompt: Uint32Array, positions: Uint32Array, keyDecision: number, applyDecision: number): NativeCausalLmBoundRoleReadout;
        private constructor();
        readonly width: number;
        readonly tokenCount: number;
        readonly features: Float32Array;
        readonly cacheValues: number;
        readonly roleValues: number;
        withSuffix(suffix: Uint32Array): NativeCausalLmBoundRoleReadout;
        reversedBinding(): NativeCausalLmBoundRoleReadout;
        prepareContinuation(planJson: string): NativeCausalLmPreparedBoundRoleContinuation;
        free(): void;
    }
    export class NativeCausalLmPreparedBoundRoleMatch {
        private constructor();
        readonly preparationId: string;
        scoreJson(artifact: NativeCausalLmBoundRoleArtifact, mix: number): string;
        propose(artifact: NativeCausalLmBoundRoleArtifact, mix: number, maxDistance: number): NativeCausalLmBoundRoleReleaseUpdate;
        free(): void;
    }
    export class NativeCausalLmPreparedBoundRoleContinuation {
        proposeRoleDoublet(other: NativeCausalLmPreparedBoundRoleContinuation, artifact: NativeCausalLmBoundRoleArtifact, planJson: string): NativeCausalLmBoundRoleReleaseUpdate;
        readonly trainingExampleId: string;
        decisionGradientComponentsJson(artifact: NativeCausalLmBoundRoleArtifact, competitionJson: string, releaseJson?: string | null): string;
        proposeSuccessorCredit(artifact: NativeCausalLmBoundRoleArtifact, competitionJson: string, maxDistance: number, policy?: 'baseline_protected' | 'origin_guarded' | null, releaseJson?: string | null): NativeCausalLmBoundRoleReleaseUpdate;
        proposeWitnessedSuccessorCredit(artifact: NativeCausalLmBoundRoleArtifact, left: NativeCausalLmPreparedBoundRoleContinuation, right: NativeCausalLmPreparedBoundRoleContinuation, competitionJson: string, maxDistance: number, releaseJson?: string | null): NativeCausalLmBoundRoleReleaseUpdate;
        decisionGradientTrials(artifact: NativeCausalLmBoundRoleArtifact, decision: number, competitionJson: string, maxDistance: number, releaseJson?: string | null): Record<'baseline' | 'norm_only' | 'direction_only' | 'both', NativeCausalLmBoundRoleArtifact> | undefined;
        compareDecisionRivalsJson(origin: NativeCausalLmBoundRoleArtifact, trial: NativeCausalLmBoundRoleArtifact, decision: number, releaseJson?: string | null): string;
        scoreSourcePlaneJson(role: NativeCausalLmBoundRoleArtifact, forms: Uint32Array, objective: 'full' | 'membership' | 'conditional', releaseJson?: string | null): string;
        proposeSourcePlaneStep(role: NativeCausalLmBoundRoleArtifact, forms: Uint32Array, objective: 'full' | 'membership' | 'conditional', maxDistance: number, releaseJson?: string | null): NativeCausalLmBoundRoleReleaseUpdate;
        proposeSourcePlaneAlternatives(role: NativeCausalLmBoundRoleArtifact, forms: Uint32Array, maxDistance: number, releaseJson?: string | null): Record<'full' | 'membership' | 'conditional', NativeCausalLmBoundRoleReleaseUpdate>;
        scoreCenteredDecisionPairJson(other: NativeCausalLmPreparedBoundRoleContinuation, role: NativeCausalLmBoundRoleArtifact, decision: number, mix: number, releaseJson?: string | null): string;
        proposeCenteredDecisionPair(other: NativeCausalLmPreparedBoundRoleContinuation, role: NativeCausalLmBoundRoleArtifact, decision: number, mix: number, maxDistance: number, releaseJson?: string | null): NativeCausalLmBoundRoleReleaseUpdate;
        decisionLogits(role: NativeCausalLmBoundRoleArtifact, decision: number, releaseJson?: string | null): Float32Array;
        scoreDecisionJson(role: NativeCausalLmBoundRoleArtifact, decision: number, releaseJson?: string | null): string;
        proposeDecisionLandmarkStep(role: NativeCausalLmBoundRoleArtifact, decision: number, maxDistance: number, releaseJson?: string | null): NativeCausalLmBoundRoleReleaseUpdate;
        private constructor();
        readonly targetCount: number;
        readonly preparationId: string;
        scoreJson(role: NativeCausalLmBoundRoleArtifact, releaseJson?: string | null, competitionJson?: string | null, objectiveJson?: string | null): string;
        free(): void;
    }
    export class NativeCausalLmSourceRadiusCohort {
        constructor();
        add(parent: NativeCausalLmBoundRoleArtifact, cases: NativeCausalLmSourceRadiusCases): void;
        free(): void;
    }
    export class NativeCausalLmSourceRadiusCohortUpdate {
        private constructor();
        reportJson(): string;
        takeArtifact(parent: NativeCausalLmBoundRoleArtifact): NativeCausalLmBoundRoleArtifact | undefined;
        free(): void;
    }
    export class NativeCausalLmSourceRadiusCases {
        private readonly __nativeHandle: void;
        constructor();
        add(sample: NativeCausalLmPreparedBoundRoleContinuation): void;
        free(): void;
    }
    export class NativeCausalLmBoundRoleReleasePairs {
        private readonly __nativeHandle: void;
        constructor();
        free(): void;
        addPair(first: NativeCausalLmBoundRoleReadout, second: NativeCausalLmBoundRoleReadout): void;
    }
    export class NativeCausalLmPreparedBoundRoleReleaseBank {
        private readonly __nativeHandle: void;
        private constructor();
        free(): void;
        propose(artifact: NativeCausalLmBoundRoleArtifact, maxDistance: number): NativeCausalLmBoundRoleReleaseUpdate;
        readonly caseCount: number;
    }
    export class NativeCausalLmPreparedPolarityQuery {
        private constructor();
        free(): void;
        queryGenerator(selector: NativeCausalLmSpanKeySelector): NativeCausalLmSpanQueryGenerator;
        readonly hasCandidateProjection: boolean;
        readonly sourceSelectorId: string;
    }
    export class NativeCausalLmSpanBypassReference {
        private readonly __nativeHandle: void;
        private constructor();
        free(): void;
        reportJson(): string;
    }
    export class NativeCausalLmSpanBypassReferences {
        private readonly __nativeHandle: void;
        constructor();
        free(): void;
        add(r: NativeCausalLmSpanBypassReference): void;
    }
    export class NativeCausalLmSpanTapDeployment {
        private constructor();
        free(): void;
        queryGenerator(selector: NativeCausalLmSpanKeySelector, inventory: NativeCausalLmSpanInventory, suffix: Uint32Array, horizon: number): NativeCausalLmSpanQueryGenerator;
        queryPrepared(prepared: NativeCausalLmPreparedPolarityQuery, selector: NativeCausalLmSpanKeySelector): NativeCausalLmSpanQueryGenerator;
        withSpanStopUpdate(updated: NativeCausalLmBoundRoleArtifact): NativeCausalLmSpanTapDeployment;
        withSpanSuccessorTrustUpdate(updated: NativeCausalLmBoundRoleArtifact): NativeCausalLmSpanTapDeployment;
        withSpanSuccessorUpdate(updated: NativeCausalLmBoundRoleArtifact): NativeCausalLmSpanTapDeployment;
        readonly readoutHeadId: string;
        readonly sourceHeadId: string;
    }
    export class NativeCausalLmBoundRoleNllCases {
        private readonly __nativeHandle: void;
        constructor();
        add(sample: NativeCausalLmPreparedBoundRoleContinuation): void;
        free(): void;
    }
    export class NativeCausalLmBoundRoleReleaseUpdate {
        private constructor();
        reportJson(): string;
        takeArtifact(): NativeCausalLmBoundRoleArtifact | undefined;
        free(): void;
    }
    /** One frozen role and its runtime and admitted routes. */
    export class NativeCausalLmBoundRoleArtifact {
        bindSpanTapUpdate(updated: NativeCausalLmBoundRoleArtifact): NativeCausalLmSpanTapDeployment;
        fitSpanGainCalibrationWithConstraint(copies: NativeCausalLmSourceRadiusCases, references: NativeCausalLmSpanBypassReferences, requiredCopyMargin: number, delegateConstraint: "soft" | "zero_interval"): NativeCausalLmBoundRoleReleaseUpdate;
        fitSpanGainCalibrationWithObjective(copies: NativeCausalLmSourceRadiusCases, references: NativeCausalLmSpanBypassReferences, requiredCopyMargin: number, delegateConstraint: "soft" | "zero_interval", objective: "latent_mse" | "deployed_mse"): NativeCausalLmBoundRoleReleaseUpdate;
        fitSpanGainCalibration(copies: NativeCausalLmSourceRadiusCases, references: NativeCausalLmSpanBypassReferences, requiredCopyMargin: number): NativeCausalLmBoundRoleReleaseUpdate;
        observeSpanSuccessorTrust(sample: NativeCausalLmPreparedBoundRoleContinuation, decision: number): string;
        prepareReleaseBank(pairs: NativeCausalLmBoundRoleReleasePairs, planJson: string): NativeCausalLmPreparedBoundRoleReleaseBank;
        prepareSpanBypassReference(prompt: NativeCausalLmBoundRoleReadout, horizon: number): NativeCausalLmSpanBypassReference;
        proposeBacktrackedSpanSuccessorTrustStep(cases: NativeCausalLmSourceRadiusCases, maxDistance: number, maxTrials: number, splitAt?: number | null): NativeCausalLmBoundRoleReleaseUpdate;
        proposeCrossedFirstOutsideStep(cases: NativeCausalLmBoundRoleNllCases, abPositive: Uint32Array, mix: number, outsidePolicy: "hardest" | "uniform", outsideWeight: number, maxDistance: number): NativeCausalLmBoundRoleReleaseUpdate;
        proposeCrossedFirstStep(cases: NativeCausalLmBoundRoleNllCases, abPositive: Uint32Array, mix: number, maxDistance: number): NativeCausalLmBoundRoleReleaseUpdate;
        proposeCrossedSourcePlaneStep(cases: NativeCausalLmBoundRoleNllCases, abPositive: Uint32Array, fit: "full" | "factorized", maxDistance: number): NativeCausalLmBoundRoleReleaseUpdate;
        proposePartitionedSpanSuccessorTrustStep(cases: NativeCausalLmSourceRadiusCases, splitAt: number, maxDistance: number): NativeCausalLmBoundRoleReleaseUpdate;
        proposeReleaseStep(first: NativeCausalLmBoundRoleReadout, second: NativeCausalLmBoundRoleReadout, planJson: string): NativeCausalLmBoundRoleReleaseUpdate;
        proposeSpanDelegationStepWithDirection(copies: NativeCausalLmSourceRadiusCases, references: NativeCausalLmSpanBypassReferences, fit: "bypass_greedy_ce" | "bypass_margin", maxDistance: number, maxTrials: number, direction: "loss_gradient" | "training_bipolar" | "training_oriented"): NativeCausalLmBoundRoleReleaseUpdate;
        proposeSpanDelegationStep(copies: NativeCausalLmSourceRadiusCases, references: NativeCausalLmSpanBypassReferences, fit: "bypass_greedy_ce" | "bypass_margin", maxDistance: number, maxTrials: number): NativeCausalLmBoundRoleReleaseUpdate;
        proposeSpanStopStep(cases: NativeCausalLmSourceRadiusCases, maxDistance: number): NativeCausalLmBoundRoleReleaseUpdate;
        proposeSpanSuccessorStep(cases: NativeCausalLmSourceRadiusCases, maxDistance: number): NativeCausalLmBoundRoleReleaseUpdate;
        proposeSpanSuccessorTrustStep(cases: NativeCausalLmSourceRadiusCases, maxDistance: number): NativeCausalLmBoundRoleReleaseUpdate;
        proposeSpanTrajectoryStep(cases: NativeCausalLmSourceRadiusCases, maxDistance: number, fit: "full_answer" | "first_token"): NativeCausalLmBoundRoleReleaseUpdate;
        spanQueryCacheRequirement(model: NativeCausalLm, path: string, prefixTokens: number, suffixTokens: number, maxNewTokens: number, policyJson: string): number;
        withSourcePlaneTurn(turns: number): NativeCausalLmBoundRoleArtifact;
        withSpanPrefixKeys(enabled?: boolean | null): NativeCausalLmBoundRoleArtifact;
        withSpanStopPhase(mode: "addressed_endpoint" | "length_progress"): NativeCausalLmBoundRoleArtifact;
        withSpanSuccessorTrustMidpoint(coordinate: number): NativeCausalLmBoundRoleArtifact;
        withSpanSuccessorTrustTransfer(feature: "constant" | "tag_contrast" | "tag_identity", marker: number, anchors: Uint32Array, transfer: "sigmoid" | "simplex_projection"): NativeCausalLmBoundRoleArtifact;
        withSpanSuccessorTrust(feature: "constant" | "tag_contrast" | "tag_identity", marker: number, anchors: Uint32Array): NativeCausalLmBoundRoleArtifact;
        withSpanSuccessor(mode: "uniform_embedding" | "addressed_embedding" | "uniform_logit" | "addressed_logit"): NativeCausalLmBoundRoleArtifact;
        withSuffixValueSpans(start: number, delimiter: number, maxTokens: number, follow?: boolean | null): NativeCausalLmBoundRoleArtifact;
        withoutSpanStopPhase(): NativeCausalLmBoundRoleArtifact;
        withoutSpanSuccessorTrust(): NativeCausalLmBoundRoleArtifact;
        withoutSpanSuccessor(): NativeCausalLmBoundRoleArtifact;
        withoutSuffixValueSpans(): NativeCausalLmBoundRoleArtifact;
        readonly spanStopPhaseJson: string;
        readonly spanSuccessorJson: string;
        readonly spanSuccessorTrustPolicyJson: string;
        readonly spanSuccessorTrustWeightsJson: string;
        readonly spanSuccessorTrustWindowJson: string;
        fitSpanKeySelector(model: NativeCausalLm, path: string, policyJson: string, planJson: string): NativeCausalLmSpanKeySelector;
        /** Minimum persistent cache in f32-sized words; no token data or decoding. */
        spanInventoryCacheRequirement(model: NativeCausalLm, path: string, prefixTokens: number, suffixTokens: number, maxNewTokens: number, policyJson: string): number;
        prepareSpanInventory(model: NativeCausalLm, path: string, prefix: Uint32Array, maxCacheValues: number, policyJson: string): NativeCausalLmSpanInventory;
        inventoryQueryGenerator(inventory: NativeCausalLmSpanInventory, suffix: Uint32Array, horizon: number): NativeCausalLmSpanQueryGenerator;
        spanQueryGenerator(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, boundary: number, cap: number, horizon: number): NativeCausalLmSpanQueryGenerator;
        withSourcePlane(): NativeCausalLmBoundRoleArtifact;
        readonly sourcePlaneGains: Float32Array | undefined;
        readonly sourcePlaneScope: 'continuous' | 'cue_anchors' | 'cue_anchors_repeat_tail' | 'cue_anchors_distinct_tail' | undefined;
        withSourcePlaneScale(factor: number): NativeCausalLmBoundRoleArtifact;
        withSourcePlaneScope(scope: 'continuous' | 'cue_anchors' | 'cue_anchors_repeat_tail' | 'cue_anchors_distinct_tail'): NativeCausalLmBoundRoleArtifact;
        withSuffixOccurrenceContrast(): NativeCausalLmBoundRoleArtifact;
        withSuffixOccurrenceOrderControl(): NativeCausalLmBoundRoleArtifact;
        withSuffixKeyValueReadout(keyOffsets: Uint32Array, valueSlots: Uint32Array, assignment?: "aligned" | "bound_order_control", initialization?: "keep" | "shared_only" | "signal_only" | "zero"): NativeCausalLmBoundRoleArtifact;
        withObservedSuffixKeyValueReadout(valueSlots: Uint32Array, assignment?: "aligned" | "bound_order_control", initialization?: "keep" | "shared_only" | "signal_only" | "zero"): NativeCausalLmBoundRoleArtifact;
        withObservedSuffixKeySource(): NativeCausalLmBoundRoleArtifact;
        withoutSuffixKeyValueReadout(): NativeCausalLmBoundRoleArtifact;
        withoutSuffixOccurrenceContrast(): NativeCausalLmBoundRoleArtifact;
        withSuffixModulation(signal: "cue" | "bound_order"): NativeCausalLmBoundRoleArtifact;
        withoutSuffixModulation(): NativeCausalLmBoundRoleArtifact;
        suffixModulationWeights(): Float32Array | undefined;
        withSuffixReadout(mode: "position" | "id_rank", scope: "continuous" | "cue_anchors" | "cue_anchors_repeat_tail" | "cue_anchors_distinct_tail"): NativeCausalLmBoundRoleArtifact;
        withoutSuffixReadout(): NativeCausalLmBoundRoleArtifact;
        suffixReadoutWeights(): Float32Array | undefined;
        proposeSuffixReadoutStep(cases: NativeCausalLmSourceRadiusCases, maxDistance: number, competitionJson?: string | null): NativeCausalLmBoundRoleReleaseUpdate;
        proposeSuffixPositionPairStep(cases: NativeCausalLmSuffixPositionPairs, maxDistance: number): NativeCausalLmBoundRoleReleaseUpdate;
        proposeSuffixAddressStep(cases: NativeCausalLmSourceRadiusCases, maxDistance: number, fit: "joint" | "address_only" | "complement_only" | "equal_energy"): NativeCausalLmBoundRoleReleaseUpdate;
        proposeSuffixKeySwapStep(pairs: NativeCausalLmSuffixKeySwapPairs, maxDistance: number, strength: number, rightOrder?: Uint32Array | null): NativeCausalLmBoundRoleReleaseUpdate;
        suffixPairingPreflightJson(pairs: NativeCausalLmSuffixKeySwapPairs, rightOrder?: Uint32Array | null): string;
        proposeSuffixPairMarginStep(pairs: NativeCausalLmSuffixKeySwapPairs, maxDistance: number, strength: number, reduction: "mean" | "worst" | "worst_excess" | "fixed_left" | "fixed_right", rightOrder?: Uint32Array | null): NativeCausalLmBoundRoleReleaseUpdate;
        proposeSuffixPairCeStep(pairs: NativeCausalLmSuffixKeySwapPairs, maxDistance: number): NativeCausalLmBoundRoleReleaseUpdate;
        proposeSuffixMassGuardStep(pairs: NativeCausalLmSuffixKeySwapPairs, maxDistance: number, strength: number, rightOrder?: Uint32Array | null): NativeCausalLmBoundRoleReleaseUpdate;
        proposeSuffixMassSearchStep(pairs: NativeCausalLmSuffixKeySwapPairs, maxDistance: number, strength: number, search: "fixed" | "bracket" | "grid", rightOrder?: Uint32Array | null): NativeCausalLmBoundRoleReleaseUpdate;
        beginSuffixCeTrack(pairs: NativeCausalLmSuffixKeySwapPairs, maxDistance: number, strength: number, gate: "observe" | "mass" | "mass_and_ce", maxSteps: number, rightOrder?: Uint32Array | null): NativeCausalLmSuffixCeTrack;
        fitSourcePlaneRadius(cases: NativeCausalLmSourceRadiusCases, maxScale: number, l2: number): NativeCausalLmBoundRoleReleaseUpdate;
        static fitSourceRadiusCohort(cohort: NativeCausalLmSourceRadiusCohort, maxScale: number, l2: number): NativeCausalLmSourceRadiusCohortUpdate;
        withSourcePlanePolicy(policy: 'joint' | 'common' | 'routed' | 'muted' | 'reversed'): NativeCausalLmBoundRoleArtifact;
        withoutSourcePlane(): NativeCausalLmBoundRoleArtifact;
        withCenteredDecisionResidual(): NativeCausalLmBoundRoleArtifact;
        withCenteredDecisionPolicy(policy: 'active' | 'muted' | 'reversed'): NativeCausalLmBoundRoleArtifact;
        withoutCenteredDecisionResidual(): NativeCausalLmBoundRoleArtifact;
        withDecisionLandmarks(cases: NativeCausalLmBoundRoleNllCases, planJson: string): NativeCausalLmBoundRoleArtifact;
        withDecisionLandmarkPolicy(basis: 'angular' | 'uniform', scope: 'selected' | 'all' | 'muted'): NativeCausalLmBoundRoleArtifact;
        withoutDecisionLandmarks(): NativeCausalLmBoundRoleArtifact;
        prepareMatchedContrast(low: NativeCausalLmBoundRoleReadout, high: NativeCausalLmBoundRoleReadout, lowIds: Uint32Array, highIds: Uint32Array, lowTarget: number, highTarget: number): NativeCausalLmPreparedBoundRoleMatch;
        roleDistanceTo(endpoint: NativeCausalLmBoundRoleArtifact): number;
        roleToward(endpoint: NativeCausalLmBoundRoleArtifact, maxDistance: number): NativeCausalLmBoundRoleArtifact;
        withPrefixRotation(low: NativeCausalLmBoundRoleReadout, high: NativeCausalLmBoundRoleReadout, mode: 'contextual' | 'static'): NativeCausalLmBoundRoleArtifact;
        withPrefixRotationMode(mode: 'contextual' | 'static'): NativeCausalLmBoundRoleArtifact;
        withoutPrefixRotation(): NativeCausalLmBoundRoleArtifact;
        withPrefixCueCarrier(mode: 'muted' | 'route_odd' | 'route_even'): NativeCausalLmBoundRoleArtifact;
        withoutPrefixCueCarrier(): NativeCausalLmBoundRoleArtifact;
        prefixRotationObservationJson(view: NativeCausalLmBoundRoleReadout): string;
        withCompanionLink(readout: NativeCausalLmBoundRoleReadout): NativeCausalLmBoundRoleArtifact;
        withoutCompanionLink(): NativeCausalLmBoundRoleArtifact;
        private constructor();
        withContentContrast(contrastJson?: string | null): NativeCausalLmBoundRoleArtifact;
        withContentOutputScope(scope: "vocabulary" | "observed_tokens"): NativeCausalLmBoundRoleArtifact;
        withObservedContentPrefix(decisions: number): NativeCausalLmBoundRoleArtifact;
        roleLogitsAfter(readout: NativeCausalLmBoundRoleReadout, completedDecisions: number): Float32Array;
        normalizedContentPrecisionJson(readout: NativeCausalLmBoundRoleReadout): string;
        static fromReadout(readout: NativeCausalLmBoundRoleReadout, shared: Float32Array, role: Float32Array, gain: number, site: CausalLmRoleSite): NativeCausalLmBoundRoleArtifact;
        static fromJson(payload: string, expectedId: string): NativeCausalLmBoundRoleArtifact;
        readonly artifactId: string;
        readonly roleParameters: Float32Array;
        toJson(): string;
        /** Check the prepared origin without projecting logits or advancing the cache. */
        validateOrigin(readout: NativeCausalLmBoundRoleReadout): void;
        roleLogits(readout: NativeCausalLmBoundRoleReadout): Float32Array;
        proposeContinuationNllStep(cases: NativeCausalLmBoundRoleNllCases, planJson: string, competitionJson?: string | null, objectiveJson?: string | null): NativeCausalLmBoundRoleReleaseUpdate;
        proposeContinuationNllAlternatives(cases: NativeCausalLmBoundRoleNllCases, planJson: string): Record<'full' | 'membership' | 'conditional', NativeCausalLmBoundRoleReleaseUpdate>;
        greedyGenerator(readout: NativeCausalLmBoundRoleReadout, maxNewTokens: number, eosIds?: Uint32Array | null): NativeCausalLmBoundRoleGenerator;
        generator(readout: NativeCausalLmBoundRoleReadout, prompt: Uint32Array, configJson: string): NativeCausalLmBoundRoleGenerator;
        /** Keep the payload and its independent pin verbatim. Configured decoding needs the original IDs. */
        restoreGenerator(readout: NativeCausalLmBoundRoleReadout, payload: string, expectedId: string, prompt?: Uint32Array | null): NativeCausalLmBoundRoleGenerator;
        free(): void;
    }
    export class NativeCausalLmSpanInventory {
        /** A new view sharing the fixed prefill, with a private, empty 1..64-row LRU. */
        withMarkerCache(maxRows: number): NativeCausalLmSpanInventory;
        markerCacheReportJson(): string | undefined;
        private constructor();
        readonly tokenCount: number;
        readonly cacheValues: number;
        free(): void;
    }
    export class NativeCausalLmSpanKeySelector {
        preparePolarityQuery(head: NativeCausalLmBoundRoleArtifact, inventory: NativeCausalLmSpanInventory, suffix: Uint32Array, horizon: number): NativeCausalLmPreparedPolarityQuery;
        rankAdmissionReportJson(): string | undefined;
        fitRankAdmission(head: NativeCausalLmBoundRoleArtifact, model: NativeCausalLm, path: string, planJson: string, evidence: "offset" | "scores" | "lanes"): NativeCausalLmSpanKeySelector;
        /** One contrast per field/governor, or two with paired_margin. With field_signed_carrier, link two examples per governor across at least two governors per field. */
        fitGovernorSupport(head: NativeCausalLmBoundRoleArtifact, model: NativeCausalLm, path: string, planJson: string): NativeCausalLmSpanKeySelector;
        /** Reverse only registered field/governor routes at their original fitted strengths. */
        withGovernorPolarityControl(requestJson: string): NativeCausalLmSpanKeySelector;
        readonly polaritySourceSelectorId: string | undefined;
        /** Fit the null channel only: offset, scores, scope_scores, or scope_geometry. */
        fitScopeNullResidual(head: NativeCausalLmBoundRoleArtifact, model: NativeCausalLm, path: string, planJson: string, evidence: "offset" | "scores" | "scope_scores" | "scope_geometry"): NativeCausalLmSpanKeySelector;
        withRankAdmission(trained: NativeCausalLmSpanKeySelector): NativeCausalLmSpanKeySelector;
        eligibilityReportJson(): string | undefined;
        withScopeAdmission(policy: "singleton" | "gap_only"): NativeCausalLmSpanKeySelector;
        readonly sourceScopeSelectorId: string | undefined;
        withFrozenScope(scope: NativeCausalLmSpanKeySelector): NativeCausalLmSpanKeySelector;
        readonly frozenSelectorId: string | undefined;
        /** Read-only target/rival gap Jacobian Gram, conditional norms and shared pivots on declared cases. */
        scopeRivalGeometryJson(head: NativeCausalLmBoundRoleArtifact, model: NativeCausalLm, path: string, planJson: string): string;
        /** JSON modifier_basis: governed (default), fixed_carrier, governor_interaction, polarized_carrier, or polarized_governed.
         * polarized_governed fits separate weights for the two trace-matched blocks in each field.
         * For a polarized_carrier receiver, a pinned scope_anchor (selector_id, shared: frozen or trainable)
         * continues from its exact scores. With set labels, candidate_gap_objective can be hardest_rival,
         * empty_guard, or both. Only training changes; fitReportJson records the active initial/final terms.
         * The polarized carrier uses the training prior; fitReportJson includes its per-field polar_frame.
         * With set supervision, pass decision_margin_gate=gate.selectorId on the original rank gate
         * to optimize candidate and null margins. fitReportJson records the frozen gate and both losses.
         * Optional quartets group aligned, set-supervised pairs across opposite governors.
         * Configure singleton scope admission before attaching the rank gate for an additional veto. */
        fitScopeResidual(head: NativeCausalLmBoundRoleArtifact, model: NativeCausalLm, path: string, planJson: string): NativeCausalLmSpanKeySelector;
        readonly featureSource: string;
        private constructor();
        readonly selectorId: string;
        readonly parentId: string;
        fitReportJson(): string;
        toJson(): string;
        static fromJson(raw: string, pin: string): NativeCausalLmSpanKeySelector;
        queryGenerator(head: NativeCausalLmBoundRoleArtifact, inventory: NativeCausalLmSpanInventory, suffix: Uint32Array, horizon: number): NativeCausalLmSpanQueryGenerator;
        free(): void;
    }
    export type SpanCommandMode = "geometry" | "seen_copy" | "bypass";
    export class NativeCausalLmSpanCommandGate {
        private constructor();
        static fit(model: NativeCausalLm, copy: Uint32Array, delegate: Uint32Array): NativeCausalLmSpanCommandGate;
        static fromJson(model: NativeCausalLm, raw: string, pin: string): NativeCausalLmSpanCommandGate;
        readonly gateId: string;
        toJson(): string;
        queryGenerator(head: NativeCausalLmBoundRoleArtifact, prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, policy: string, horizon: number, mode: SpanCommandMode): NativeCausalLmSpanQueryGenerator;
        valueConsensusGenerator(head: NativeCausalLmBoundRoleArtifact, prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, policy: string, horizon: number, commandErrorTicks: number, evidenceErrorTicks: number): NativeCausalLmSpanQueryGenerator;
        successorFit(head: NativeCausalLmBoundRoleArtifact, policy: string, maxDistance: number, mode: SpanCommandMode): NativeCausalLmSpanCommandFit;
        riskFit(head: NativeCausalLmBoundRoleArtifact, policy: string, maxTicks: number): NativeCausalLmSpanCommandRiskFit;
        delegateResponseFit(head: NativeCausalLmBoundRoleArtifact, policy: string): NativeCausalLmSpanDelegateFit;
        free(): void;
    }
    export class NativeCausalLmSpanDelegateFit {
        declareOutputSupport(ids: Uint32Array, maxVocabScores?: number): void;
        storageReportJson(): string;
        private constructor();
        addAnswer(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, targets: Uint32Array): number;
        proposeStep(maxGain: number, features: "bias" | "hidden_affine"): NativeCausalLmSpanDelegateUpdate;
        free(): void;
    }
    export class NativeCausalLmSpanDelegateUpdate {
        private constructor();
        reportJson(): string;
        takeResponse(): NativeCausalLmSpanDelegateResponse | undefined;
        free(): void;
    }
    export class CausalLmInstructionFitCheckpoint {
        private constructor();
        readonly payload: string;
        readonly id: string;
        free(): void;
    }
    export class NativeCausalLmInstructionCandidateScan {
        refresh(fit: NativeCausalLmInstructionPairFit): number;
        private constructor();
        consider(prefix: NativeCausalLmBoundRolePrefix, tail: Uint32Array): number;
        rankingJson(): string;
        free(): void;
    }
    export class NativeCausalLmInstructionPairFit {
        optimalCandidateScan(objective: "ordinary" | "response"): NativeCausalLmInstructionCandidateScan;
        candidateScan(objective: "ordinary" | "response"): NativeCausalLmInstructionCandidateScan;
        proposeCrossFitStep(objective: "ordinary" | "response"): NativeCausalLmSpanResponseRouteUpdate;
        checkpoint(): CausalLmInstructionFitCheckpoint;
        restoreCheckpoint(payload: string, expectedId: string): void;
        /** Cross-fit on existing complete training pairs. Returns no deployable route. */
        pairHoldoutJson(objective: "ordinary" | "response", radiusTicks: number): string;
        choicePairCacheValues(pre: NativeCausalLmBoundRolePrefix, tailTokens: number, firstTokens: number, secondTokens: number): number;
        addSharedChoicePairJson(prefix: NativeCausalLmBoundRolePrefix, tail: Uint32Array, answerA: Uint32Array, answerB: Uint32Array, firstChoice: 0 | 1, secondChoice: 0 | 1, maxPairCacheValues: number): string;
        proposeStableStep(objective: "ordinary" | "response", radiusTicks: number): NativeCausalLmSpanResponseRouteUpdate;
        private constructor();
        addPairJson(prefix: NativeCausalLmBoundRolePrefix, tail: Uint32Array, first: Uint32Array, second: Uint32Array): string;
        addChoicePairJson(prefix: NativeCausalLmBoundRolePrefix, tail: Uint32Array, answerA: Uint32Array, answerB: Uint32Array, firstChoice: 0 | 1, secondChoice: 0 | 1): string;
        proposeStep(objective: "ordinary" | "response"): NativeCausalLmSpanResponseRouteUpdate;
        free(): void;
    }
    export class NativeCausalLmSpanResponseRouteFit {
        private constructor();
        addAnswerJson(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, targets: Uint32Array): string;
        enableValueContrast(): void;
        proposeValueStep(model: NativeCausalLm, maxNorm: number): NativeCausalLmSpanResponseRouteUpdate;
        proposeValueReliabilityStep(model: NativeCausalLm, maxNorm: number, commandErrorTicks: number, evidenceErrorTicks: number): NativeCausalLmSpanResponseRouteUpdate;
        proposeStep(): NativeCausalLmSpanResponseRouteUpdate;
        free(): void;
    }
    export class NativeCausalLmSpanResponseRouteUpdate {
        private constructor();
        reportJson(): string;
        takeRoute(): NativeCausalLmSpanResponseRoute | undefined;
        free(): void;
    }
    export class NativeCausalLmProjectedContinuationFit {
        private constructor();
        addAnswer(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, targets: Uint32Array): number;
        proposeJson(mode: "boost_successor" | "defer_delimiter"): string;
        free(): void;
    }

    export class NativeCausalLmProjectedStopFit {
        private constructor();
        addAnswer(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, targets: Uint32Array): number;
        proposeJson(): string;
        free(): void;
    }
    export class NativeCausalLmProjectedOnsetFit {
        private constructor();
        addFirst(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, target: number): boolean;
        proposeJson(): string;
        free(): void;
    }
    export class NativeCausalLmSpanResponseRoute {
        projectedContinuationFit(stop: string, pin: string, ticks: Uint32Array): NativeCausalLmProjectedContinuationFit;
        projectedContinuationGenerator(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, horizon: number, recipe: string, pin: string): NativeCausalLmSpanQueryGenerator;
        projectedContinuationTeacherJson(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, targets: Uint32Array, recipe: string, pin: string): string;

        projectedStopFit(onset: string, pin: string, ticks: Uint32Array): NativeCausalLmProjectedStopFit;
        projectedStopGenerator(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, horizon: number, recipe: string, pin: string): NativeCausalLmSpanQueryGenerator;
        projectedStopTeacherJson(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, targets: Uint32Array, recipe: string, pin: string): string;
        projectedOnsetFit(ticks: Uint32Array): NativeCausalLmProjectedOnsetFit;
        projectedOnsetGenerator(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, horizon: number, recipe: string, pin: string): NativeCausalLmSpanQueryGenerator;
        projectedOnsetTeacherJson(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, targets: Uint32Array, recipe: string, pin: string): string;
        sharedTeacherAnswerJson(other: NativeCausalLmSpanResponseRoute, prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, targets: Uint32Array): string;
        teacherAnswerJson(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, targets: Uint32Array): string;
        private constructor();
        static fromJson(head: NativeCausalLmBoundRoleArtifact, gate: NativeCausalLmSpanCommandGate, response: NativeCausalLmSpanDelegateResponse, recipe: string, pin: string): NativeCausalLmSpanResponseRoute;
        static fromModelJson(model: NativeCausalLm, head: NativeCausalLmBoundRoleArtifact, gate: NativeCausalLmSpanCommandGate, response: NativeCausalLmSpanDelegateResponse, recipe: string, pin: string): NativeCausalLmSpanResponseRoute;
        comparisonCacheBudgetJson(prefix: NativeCausalLmBoundRolePrefix, suffixTokens: number, horizon: number): string;
        compareResponseJson(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, horizon: number, maxPairCacheValues: number, hashLogits: boolean): string;
        queryWithoutResponse(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, horizon: number): NativeCausalLmSpanQueryGenerator;
        readonly artifactId: string;
        toJson(): string;
        queryGenerator(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, horizon: number): NativeCausalLmSpanQueryGenerator;
        free(): void;
    }
    export class NativeCausalLmSpanFieldReader {
        sharedTeacherAnswerJson(other: NativeCausalLmSpanResponseRoute, prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, targets: Uint32Array): string;
        tiedInstructionPairFit(model: NativeCausalLm, first: number, second: number, maxTicks: number, gradeSchemaJson: string): NativeCausalLmInstructionPairFit;
        private constructor();
        static fromJson(head: NativeCausalLmBoundRoleArtifact, gate: NativeCausalLmSpanCommandGate, response: NativeCausalLmSpanDelegateResponse, recipe: string, expectedId: string): NativeCausalLmSpanFieldReader;
        readonly artifactId: string;
        toJson(): string;
        fieldStart(prefix: NativeCausalLmBoundRolePrefix): number;
        teacherAnswerJson(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, targets: Uint32Array): string;
        queryGenerator(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, horizon: number): NativeCausalLmSpanQueryGenerator;
        free(): void;
    }
    export class NativeCausalLmSpanDelegateResponse {
        fieldReader(head: NativeCausalLmBoundRoleArtifact, gate: NativeCausalLmSpanCommandGate, policyJson: string, marker: Uint32Array, skipTokens: number): NativeCausalLmSpanFieldReader;
        instructionPairFit(model: NativeCausalLm, head: NativeCausalLmBoundRoleArtifact, gate: NativeCausalLmSpanCommandGate, policyJson: string, first: number, second: number, maxTicks: number): NativeCausalLmInstructionPairFit;
        routeFit(head: NativeCausalLmBoundRoleArtifact, gate: NativeCausalLmSpanCommandGate, policy: string, maxTicks: number): NativeCausalLmSpanResponseRouteFit;
        private constructor();
        static fromJson(recipe: string, expectedId: string): NativeCausalLmSpanDelegateResponse;
        readonly artifactId: string;
        toJson(): string;
        queryGenerator(head: NativeCausalLmBoundRoleArtifact, gate: NativeCausalLmSpanCommandGate, prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, policy: string, horizon: number): NativeCausalLmSpanQueryGenerator;
        free(): void;
    }
    export class NativeCausalLmSpanCommandRiskFit {
        private constructor();
        addAnswerJson(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, targetIds: Uint32Array): string;
        proposeStep(): NativeCausalLmSpanCommandRiskUpdate;
        proposeDirectionStep(model: NativeCausalLm, maxNorm: number): NativeCausalLmSpanCommandRiskUpdate;
        proposeDeclarationStep(model: NativeCausalLm, maxNorm: number): NativeCausalLmSpanCommandRiskUpdate;
        enableValueContrast(): void;
        proposeValueStep(model: NativeCausalLm, maxNorm: number): NativeCausalLmSpanCommandRiskUpdate;
        proposeValueMarginStep(model: NativeCausalLm, maxNorm: number, marginTicks: number): NativeCausalLmSpanCommandRiskUpdate;
        proposeValueReliabilityStep(model: NativeCausalLm, maxNorm: number, commandErrorTicks: number, evidenceErrorTicks: number): NativeCausalLmSpanCommandRiskUpdate;
        free(): void;
    }
    export class NativeCausalLmSpanCommandRiskUpdate {
        private constructor();
        reportJson(): string;
        takeGate(): NativeCausalLmSpanCommandGate | undefined;
        free(): void;
    }
    export class NativeCausalLmSpanCommandFit {
        private constructor();
        addAnswerJson(prefix: NativeCausalLmBoundRolePrefix, suffix: Uint32Array, targets: Uint32Array): string;
        proposeStep(): NativeCausalLmBoundRoleReleaseUpdate;
        free(): void;
    }
    export class NativeCausalLmSpanQueryGenerator {
        commandDecisionJson(): string | undefined;
        advanceIds(count: number): Uint32Array;
        successorGainCrossoverJson(target: number): string;
        successorLogitsAtGain(gain: number): Float32Array | undefined;
        selectionJson(): string | undefined;
        inventoryJson(): string | undefined;
        private constructor();
        readonly parentId: string;
        readonly policyId: string;
        readonly finishReason: "length" | "eos" | undefined;
        observationJson(): string;
        stepWithLogits(): [string, Float32Array] | undefined;
        stepTokenId(): number | undefined;
        free(): void;
    }
    export class NativeCausalLmBoundRoleGenerator {
        private constructor();
        readonly artifactId: string;
        readonly generatedIds: Uint32Array;
        readonly evaluatedTokenCount: number;
        readonly cacheValues: number;
        readonly finishReason: "length" | "eos" | undefined;
        readonly finished: boolean;
        stepJson(): string | undefined;
        /** Post-role, pre-decoding scores from this decision; no second projection. */
        stepWithLogits(): [stepJson: string, logits: Float32Array] | undefined;
        stepTokenId(): number | undefined;
        advanceIds(count: number): Uint32Array;
        /** Advance once; return token IDs and KV, role/vocabulary and selection times in ms. */
        advanceIdsProfiledJson(count: number): string;
        /** Share the frozen cache while keeping independent cursor state. */
        fork(): NativeCausalLmBoundRoleGenerator;
        checkpoint(): CausalLmBoundRoleGenerationCheckpoint;
        free(): void;
    }
    export class CausalLmBoundRoleGenerationCheckpoint {
        private constructor();
        readonly payload: string;
        readonly id: string;
        free(): void;
    }
    /** Immutable single-sequence Rust KV cache; fork with already known continuation IDs. */
    export class NativeCausalLmContext {
        private constructor();
        readonly cacheValues: number;
        readonly tokenCount: number;
        readonly geometryArtifactId: string | undefined;
        nextLogits(): Float32Array;
        withSuffix(suffixIds: Uint32Array): NativeCausalLmContext;
        keyedPrefixWidth(path: string): number;
        readKeyedPrefix(path: string, cue: Float32Array): Float32Array;
        readKeyedPrefixCueVjp(path: string, cue: Float32Array, upstream: Float32Array): Float32Array;
        /** Full-vocabulary NLLs including one stop per sorted line; IDs packed by candidate. */
        scoreLinesJson(content: Uint32Array, lengths: Uint32Array, stopId: number, maxTileValues?: number): string;
        free(): void;
    }
    export class GeometryAdapterArtifact {
        private constructor();
        static createJson(payload: string): GeometryAdapterArtifact;
        static fromJson(payload: string, expected_id: string, expected_base_model_identity: string): GeometryAdapterArtifact;
        readonly artifactId: string;
        readonly layoutId: string;
        readonly baseModelIdentity: string;
        toJson(): string;
        stateJson(): string;
        anchorWaveProjection(path: string): GeometryAdapterArtifact;
        free(): void;
    }
    export class NativeCausalLmLineTrainingSession {
        constructor(origin: NativeCausalLm, plan: string);
        static fromJson(origin: NativeCausalLm, plan: string, payload: string, expectedId: string): NativeCausalLmLineTrainingSession;
        readonly planId: string;
        readonly completedUpdates: number;
        readonly totalUpdates: number;
        readonly exhausted: boolean;
        modelSnapshot(): NativeCausalLm;
        stepJson(): string | undefined;
        /** Applied, bounded KL refusal (unchanged state), or undefined when exhausted. */
        attemptStepJson(): string | undefined;
        checkpoint(): CausalLmLineCheckpoint;
        free(): void;
    }
    export class CausalLmLineCheckpoint {
        private constructor();
        readonly payload: string;
        readonly id: string;
        free(): void;
    }
    export class CausalLmLineRayStep {
        private constructor();
        reportJson(): string;
        /** Consumes the step; the original model and sealed gradient remain usable. */
        intoModel(): NativeCausalLm;
        free(): void;
    }
    export class CausalLmUnitPairStep {
        private constructor();
        reportJson(): string;
        /** Consumes only the step; the origin and both gradients remain usable. */
        intoModel(): NativeCausalLm;
        free(): void;
    }
    export class CausalLmLineGradients {
        private constructor();
        readonly linePromptId: string | undefined;
        reportJson(): string;
        trainingWorkJson(): string;
        parameterGradientsJson(): string;
        free(): void;
    }
    export class CausalLmDeclaredBatch {
        private constructor();
        static fromJson(windows: string): CausalLmDeclaredBatch;
        free(): void;
    }
    export class CausalLmDeclaredStep {
        private constructor();
        reportJson(): string;
        /** Consumes this handle. Returns the original weights on a finite rejection. */
        intoModel(): NativeCausalLm;
        free(): void;
    }
    /** Requires nn; GPU methods additionally require webgpu. Rust owns all study semantics. */
    export class ByteCorpusStudy {
        private constructor();
        static fromJson(input: string): ByteCorpusStudy;
        readonly requestSha256: string;
        readonly totalUpdates: number;
        readonly designSchema: string;
        readonly optimizerRecipeJson: string;
        readonly gradientClipRecipeJson: string;
        checkpointSizeBound(): number;
        checkpointFromJson(input: string): ByteCorpusStudyCheckpoint;
        /** Same cursor, all cases. Counts and first differing positions without WebGPU. */
        compareCheckpoints(left: ByteCorpusStudyCheckpoint, right: ByteCorpusStudyCheckpoint): string;
        compareResumeCheckpoints(saved: ByteCorpusStudyCheckpoint, full: ByteCorpusStudyCheckpoint, resumed: ByteCorpusStudyCheckpoint): string;
        /** Canonical model JSON including any optimizer state. No device required. */
        caseCheckpointJson(checkpoint: ByteCorpusStudyCheckpoint, case_name: string): string;
        /** Host-only preflight for retaining the owner before update N (N >= 2). */
        validateRetainedAdvance(case_name: string, before_update: number): void;
        /** Host-only raw staging budget for a portable forward comparison. */
        forwardComparisonCaptureBytes(case_name: string): number;
        /** Original UTF-8 files only. Returns a diagnostic JSON string without WebGPU. */
        compareForwardParameters(checkpoint: ByteCorpusStudyCheckpoint, observation_json: string, expected_sha256: string, outcome_json: string, capture_json: string): string;
        compareForwardLoss(observation_json: string, expected_sha256: string, outcome_json: string, capture_json: string): string;
        /** Pure Rust preflight; pass opaque checkpoint JSON without reserializing it. */
        selectFeedVjpDiagnostic(case_name: string, update: number, block: number, max_bytes?: number | null, resume_json?: string | null): ByteCorpusFeedVjpSelection;
        /** Select one accepted, one-based update in a geometry case without opening a device. */
        selectGeometryVjpDiagnostic(case_name: string, update: number, max_bytes?: number | null, resume_json?: string | null): ByteCorpusGeometryVjpSelection;
        caseArtifact(checkpoint: ByteCorpusStudyCheckpoint, case_name: string, inference_policy: string): ByteCorpusModelArtifact;
        checkpointCandidates(): ByteCorpusCheckpointCandidates;
        validateArtifact(checkpoint: ByteCorpusStudyCheckpoint, artifact: ByteCorpusModelArtifact): void;
        advanceWebGpu(stop_after: number): Promise<ByteCorpusStudySegment>;
        /** WebGPU only. Fresh full advance with one earlier owner retained for a deferred read. */
        advanceWebGpuWithRetainedBoundary(case_name: string, before_update: number): Promise<ByteCorpusBoundaryObservation>;
        resumeWebGpu(checkpoint: ByteCorpusStudyCheckpoint, stop_after: number): Promise<ByteCorpusStudySegment>;
        free(): void;
    }

    /** WebGPU only. Save the outcome and any terminal checkpoint before reading. */
    export class ByteCorpusBoundaryObservation {
        private constructor();
        readonly runOutcomeJson: string;
        readonly reportJson: string | undefined;
        /** Each access returns a new handle on success. Free it separately. */
        readonly checkpoint: ByteCorpusStudyCheckpoint | undefined;
        /** Earlier single-model JSON. Consumes the retained owner even on failure. */
        readBoundaryJson(): Promise<string>;
        free(): void;
    }

    export class ByteCorpusGeometryVjpSelection {
        private constructor();
        readonly caseName: string;
        readonly update: number;
        readonly maxBytes: number;
        /** Exact logical staging cost, not encoded JSON size. */
        readonly captureBytes: number;
        readonly startAfterUpdate: number;
        /** WebGPU only. Starts the original study once, including on rejection. */
        runWebGpu(): Promise<ByteCorpusGeometryVjpObservation>;
        free(): void;
    }

    /** WebGPU only. Save the outcome before consuming the pre-clip gradients. */
    export class ByteCorpusGeometryVjpObservation {
        private constructor();
        readonly runOutcomeJson: string;
        readonly reportJson: string | undefined;
        readDiagnosticJson(): Promise<string>;
        free(): void;
    }

    export class ByteCorpusFeedVjpSelection {
        private constructor();
        readonly caseName: string;
        readonly update: number;
        readonly block: number;
        readonly maxBytes: number;
        readonly startAfterUpdate: number;
        /** WebGPU only. Starts the original study once, including on rejection. */
        runWebGpu(): Promise<ByteCorpusFeedVjpObservation>;
        free(): void;
    }

    /** WebGPU only. Mapping the optional diagnostic does not replace the run outcome. */
    export class ByteCorpusFeedVjpObservation {
        private constructor();
        readonly runOutcomeJson: string;
        readonly reportJson: string | undefined;
        readDiagnosticJson(): Promise<string>;
        free(): void;
    }

    export class ByteCorpusStudyCheckpoint {
        private constructor();
        readonly completedUpdates: number;
        readonly requestSha256: string;
        toJson(): string;
        free(): void;
    }

    /** Requires nn. Imports exact checkpoint JSON; owns its originating study. */
    export class ByteCorpusCheckpointCandidates {
        private constructor();
        readonly length: number;
        readonly capacity: number;
        appendJson(input: string): void;
        selectCheckpoint(case_name: string, inference_policy: string): ByteCorpusCheckpointSelection;
        free(): void;
    }

    /** Development selection, not a serving permit. The artifact getter owns a new handle. */
    export class ByteCorpusCheckpointSelection {
        private constructor();
        readonly artifact: ByteCorpusModelArtifact;
        readonly reportJson: string;
        free(): void;
    }

    export class ByteCorpusStudySegment {
        private constructor();
        readonly checkpoint: ByteCorpusStudyCheckpoint;
        readonly reportJson: string;
        free(): void;
    }

    /** Immutable weights, learned geometry and routers; identity is not authentication. */
    export class ByteCorpusModelArtifact {
        private constructor();
        static fromJson(input: string, expected_id: string): ByteCorpusModelArtifact;
        readonly artifactId: string;
        readonly attemptedRevision: string;
        readonly caseName: string;
        readonly policy: string;
        readonly requestSha256: string;
        readonly studyCheckpointSha256: string;
        toJson(): string;
        restoreWebGpu(): Promise<ResidentByteInference>;
        free(): void;
    }

    export class ByteCorpusServingGate {
        private constructor();
        static fromJson(input: string): ByteCorpusServingGate;
        readonly batchCount: number;
        readonly batchShape: Uint32Array;
        readonly cohortNames: string[];
        readonly requestSha256: string;
        readonly schemaVersion: number;
        toJson(): string;
        validateArtifact(artifact: ByteCorpusModelArtifact): void;
        bootstrapWebGpu(artifact: ByteCorpusModelArtifact): Promise<ResidentByteServing>;
        free(): void;
    }

    /** Bounded host-side next-byte correction. Available with nn, no GPU required. */
    export class ByteCouncil {
        constructor();
        static fromBytes(data: Uint8Array): ByteCouncil;
        static fromConfigJson(input: string): ByteCouncil;
        readonly observations: number;
        configJson(): string;
        toBytes(): Uint8Array;
        predictJson(window: Uint8Array, logits: Float32Array): string;
        observeJson(window: Uint8Array, logits: Float32Array, target: number): string;
        free(): void;
    }

    /** webgpu only. Pending operations retain ownership; concurrent work fails busy. */
    export class ResidentByteInference {
        private constructor();
        readonly artifactId: string;
        readonly windowShape: Uint32Array;
        forward(windows: Uint8Array): Promise<string>;
        generateGreedy(input: Uint8Array, max_new_bytes: number): Promise<string>;
        nextByteLogits(input: Uint8Array): Promise<Float32Array>;
        generateWithCouncil(input: Uint8Array, max_new_bytes: number, council: ByteCouncil): Promise<string>;
        free(): void;
    }

    /** Process-local, one-use permit; JSON reports cannot reconstruct this handle. */
    export class ResidentByteCandidate {
        private constructor();
        readonly accepted: boolean;
        readonly consumed: boolean;
        readonly artifactId: string;
        toJson(): string;
        free(): void;
    }

    export class ResidentByteServing {
        private constructor();
        readonly artifactId: string;
        readonly gateSha256: string;
        readonly generation: string;
        readonly previousArtifactId: string | undefined;
        readonly windowShape: Uint32Array;
        bootstrapJson(): string;
        prepareCandidate(artifact: ByteCorpusModelArtifact): Promise<ResidentByteCandidate>;
        activate(candidate: ResidentByteCandidate): string;
        rollback(expected_generation: string): string;
        forward(windows: Uint8Array): Promise<string>;
        generateGreedy(input: Uint8Array, max_new_bytes: number, expected_generation: string): Promise<string>;
        free(): void;
    }

    /** Causal zero-padded GL, Rust f32 host execution; no WebGPU claim. */
    export class FractionalGlAngleChart {
        constructor(angle: number);
        readonly angle: number;
        readonly alpha: number;
        readonly alpha_derivative: number;
        vjp(alpha_upstream: number): number;
        jvp(angle_tangent: number): number;
        free(): void;
    }

    export class FractionalGlKernel {
        static gain_from_log_gain(log_gain: number): number;
        constructor(kernel_len: number, step: number, max_values: number, max_products: number);
        forward(input: Float32Array, shape: Uint32Array, axis: number, alpha: number): FractionalGlLearningBatch;
        forward_history(input: Float32Array, shape: Uint32Array, axis: number, alpha: number): FractionalGlLearningBatch;
        forward_history_l2(input: Float32Array, shape: Uint32Array, axis: number, alpha: number, gain: number): FractionalGlLearningBatch;
        forward_history_log_gain(input: Float32Array, shape: Uint32Array, axis: number, alpha: number, log_gain: number): FractionalGlGainLearningBatch;
        validate_history_window(lag_start: number, lag_end: number): void;
        forward_history_log_gain_window(input: Float32Array, shape: Uint32Array, axis: number, alpha: number, log_gain: number, lag_start: number, lag_end: number): FractionalGlGainLearningBatch;
        free(): void;
    }
    export class FractionalGlGainLearningBatch {
        private constructor();
        readonly output: Float32Array;
        readonly gain: number;
        vjp(upstream: Float32Array): FractionalGlGainGradients;
        vjp_input(upstream: Float32Array): Float32Array;
        vjp_alpha(upstream: Float32Array): number;
        vjp_log_gain(upstream: Float32Array): number;
        /** [alpha, log_gain], with no input adjoint allocation. */
        vjp_parameters(upstream: Float32Array): Float32Array;
        jvp(input_tangent: Float32Array, alpha_tangent: number, log_gain_tangent: number): Float32Array;
        free(): void;
    }
    export class FractionalGlGainGradients {
        private constructor();
        readonly input: Float32Array;
        readonly alpha: number;
        readonly log_gain: number;
        free(): void;
    }
    export class FractionalGlLearningBatch {
        private constructor();
        readonly output: Float32Array;
        vjp(upstream: Float32Array): FractionalGlGradients;
        vjp_input(upstream: Float32Array): Float32Array;
        vjp_alpha(upstream: Float32Array): number;
        jvp(input_tangent: Float32Array, alpha_tangent: number): Float32Array;
        free(): void;
    }
    export class FractionalGlGradients {
        private constructor();
        readonly input: Float32Array;
        readonly alpha: number;
        free(): void;
    }
    /** Rust f32 CPU feature map and first-order snapshots; not resident WebGPU. */
    export class EllipticWarpKernel {
        constructor(radius: number, sheets: number, harmonics: number, max_rows: number);
        forward(orientations: Float32Array): EllipticLearningBatch;
        /** Full unpadded [batch, sequence, 3]; max_pairs bounds batch*sequence^2. */
        forwardCausal(orientations: Float32Array, batch: number, sequence: number, max_pairs: number): EllipticCausalLearningBatch;
        /** Signed ambient correction; raw_mix is shared, finite and narrowed to f32. */
        forwardGatedCausal(orientations: Float32Array, batch: number, sequence: number, raw_mix: number, max_pairs: number): EllipticGatedCausalLearningBatch;
        forwardAnchored(orientations: Float32Array, raw_mix: number): EllipticAnchoredLearningBatch;
        free(): void;
    }
    export class EllipticLearningBatch {
        chartStep(proposal: Float32Array, relativeDamping: number): EllipticChartStep;
        private constructor();
        readonly features: Float32Array;
        vjp(upstream: Float32Array): Float32Array;
        jvp(tangent: Float32Array): Float32Array;
        free(): void;
    }
    export class EllipticChartStep {
        private constructor();
        readonly values: Float32Array;
        readonly metric: Float64Array;
        readonly dampedCondition: number;
        readonly proposalL2: number;
        readonly stepL2: number;
        readonly cosine: number | undefined;
        free(): void;
    }
    /** Immutable causal snapshot with all tied query/key/value derivatives. */
    export class EllipticCausalLearningBatch {
        private constructor();
        readonly features: Float32Array;
        vjp(upstream: Float32Array): Float32Array;
        free(): void;
    }
    export class EllipticAnchoredLearningBatch {
        private constructor();
        readonly features: Float32Array;
        readonly mix: number;
        vjp(upstream: Float32Array): EllipticAnchoredGradients;
        jvp(orientations: Float32Array, rawMix: number): Float32Array;
        free(): void;
    }
    export class EllipticAnchoredGradients {
        private constructor();
        readonly orientations: Float32Array;
        readonly rawMix: number;
        free(): void;
    }
    export class EllipticGatedCausalLearningBatch {
        private constructor();
        readonly features: Float32Array;
        readonly mix: number;
        vjp(upstream: Float32Array): EllipticGatedCausalGradients;
        free(): void;
    }
    export class EllipticGatedCausalGradients {
        private constructor();
        readonly orientations: Float32Array;
        /** Sum over all batch/token/feature contributions, not a mean. */
        readonly rawMix: number;
        free(): void;
    }
    export class ToposResonatorKernel {
        free(): void;
        /**
         * Returns per-element `grad_input` and `grad_gate`; callers reduce broadcasts.
         */
        backward(input: Float32Array, gate: Float32Array, grad_output: Float32Array, rows: number, features: number): any;
        captureSharedRows(input: Float32Array, gate: Float32Array, rows: number, features: number): ToposResonatorLearningBatch;
        capture(input: Float32Array, gate: Float32Array, rows: number, features: number): ToposResonatorLearningBatch;
        forwardSharedRows(input: Float32Array, gate: Float32Array, rows: number, features: number): Float32Array;
        forward(input: Float32Array, gate: Float32Array, rows: number, features: number): Float32Array;
        constructor(coupling: number, iterations: number, saturation: number, porosity: number, max_values: number);
        readonly executionBackend: string;
    }

    export class ToposResonatorLearningBatch {
        private constructor();
        free(): void;
        audit_json(): string;
        vjp(upstream: Float32Array): ToposResonatorPullback;
        readonly gateLayout: string;
        readonly gateValues: number;
        readonly output: Float32Array;
    }

    export class ToposResonatorPullback {
        private constructor();
        free(): void;
        readonly grad_gate: Float32Array;
        readonly grad_input: Float32Array;
    }

    /** Original Rust NN Module. Requires webgpu; inputs/outputs stay resident. */
    export class Sequential {
        constructor();
        addLinear(name: string, input_dim: number, output_dim: number): void;
        addScaler(name: string, gain: Float32Array): void;
        addLayerNorm(name: string, features: number, curvature: number, epsilon: number): void;
        addToposResonator(name: string, gate: Float32Array, kernel: ToposResonatorKernel): void;
        addGelu(): void;
        addRelu(): void;
        forward(input: WgpuTensor): WgpuTensor;
        forwardSnapshot(input: WgpuTensor): WgpuTensorSnapshot;
        inferencePlan(shape: number[]): InferencePlan;
        residentCacheInfo(): ResidentForwardStats;
        clearResidentCache(): void;
        free(): void;
    }
    /** Host cache/submission counts, not GPU completion receipts. */
    export class ResidentForwardStats {
        private constructor();
        readonly compilations: bigint;
        readonly cacheHits: bigint;
        readonly submittedForwards: bigint;
        free(): void;
    }
    /** Rust-owned immutable NN parameter plan, available with nn or webgpu. */
    export class InferencePlan {
        private constructor();
        applyParametersTo(module: Sequential, updated: InferencePlan, optimizer_state?: string | null): number;
        static fromJson(payload: string, max_bytes?: number | null): InferencePlan;
        toJson(): string;
        /** New checked Rust plan; parameter IDs stay fixed, stage IDs may change. */
        fusePointwise(): InferencePlan;
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        readonly stageCount: number;
        readonly sourceOperationCount: number;
        readonly isDense: boolean;
        /** Requires webgpu; the plan may be freed while the returned promise runs. */
        compileWebGpu(tile_mnk?: number[] | null, kernel?: string | null, accumulation?: string | null): Promise<ResidentInference>;
        compileGraphWebGpu(tile_mnk?: number[] | null, kernel?: string | null, accumulation?: string | null): Promise<ResidentGraphInference>;
        /** Frozen parameters, exact arbitrary-cotangent VJPs; no loss or optimizer. */
        compileGraphAutogradWebGpu(tile_mnk?: number[] | null, kernel?: string | null, accumulation?: string | null): Promise<ResidentGraphAutograd>;
        /** Custom cotangents and weighted SGD; explicit Rust update policy. */
        compileGraphLearnerWebGpu(gradient_policy: string, tile_mnk?: number[] | null, kernel?: string | null, accumulation?: string | null): Promise<ResidentGraphLearner>;
        /** Mean-MSE, VJP and plain SGD use the same Rust core as native training. */
        compileTrainingWebGpu(tile_mnk?: number[] | null, kernel?: string | null, accumulation?: string | null): Promise<ResidentTraining>;
        /** Explicit Rust policy: "exact" or "module_compatible". Requires webgpu. */
        compileGraphTrainingWebGpu(gradient_policy: string, tile_mnk?: number[] | null, kernel?: string | null, accumulation?: string | null): Promise<ResidentGraphTraining>;
        free(): void;
    }

    /** CPU, feature nn. Components [B,H,Q,S,K], projection [B,Q,H*K], shared logits [H,K]. */
    export class ProjectedQueryMixture {
        static from_metric_pair(shape: readonly [number, number, number, number] | Uint32Array, coordinates: Float32Array, raw_gain: Float32Array, curvature: number, projection: Float32Array, shared_logits?: Float32Array | null): ProjectedQueryMixture;
        constructor(shape: readonly [number, number, number, number, number] | Uint32Array,
                    components: Float32Array, projection: Float32Array, shared_logits?: Float32Array | null);
        readonly execution_backend: "rust_f32_cpu";
        readonly shape: Uint32Array;
        readonly projection_shape: Uint32Array;
        readonly output: Float32Array;
        readonly weights: Float32Array;
        backward(seed: Float32Array): ProjectedQueryGradients;
        causal_attention(query: Float32Array, key: Float32Array, value: Float32Array,
                         head_dim: number, query_offset?: number | null, key_lag?: number | null): ProjectedQueryAttention;
        free(): void;
    }
    export class ProjectedQueryAttention {
        private constructor();
        readonly output: Float32Array;
        backward(seed: Float32Array): ProjectedQueryAttentionGradients;
        backward_router(seed: Float32Array): ProjectedQueryGradients;
        free(): void;
    }
    export class ProjectedQueryAttentionGradients {
        private constructor();
        readonly query: Float32Array;
        readonly key: Float32Array;
        readonly value: Float32Array;
        /** Consumes this handle. Read Q/K/V before calling. */
        intoRouter(): ProjectedQueryGradients;
        free(): void;
    }
    export class MetricPairParameters {
        private constructor();
        readonly coordinates: Float32Array;
        readonly raw_gain: Float32Array;
        readonly curvature: number;
        free(): void;
    }
    export class MetricPairGradients {
        private constructor();
        readonly coordinates: Float32Array;
        readonly raw_gain: Float32Array;
        readonly curvature: number;
        sgd(coordinate_rate: number, gain_rate: number, curvature_rate: number): MetricPairParameters;
        free(): void;
    }
    export class ProjectedQueryGradients {
        private constructor();
        metric_gradients(): MetricPairGradients;
        readonly components: Float32Array;
        readonly projection: Float32Array;
        sum_for_shared_logits(): Float32Array;
        sgd_shared_logits(learning_rate: number): Float32Array;
        free(): void;
    }

    /** Four single-Linear snapshots composed by Rust; richer plans are rejected. */
    export class AttentionInferencePlan {
        private constructor();
        static fromProjectionPlans(query: InferencePlan, key: InferencePlan, value: InferencePlan, output: InferencePlan, heads: number, causal_offset?: number | null): AttentionInferencePlan;
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        /** Separate trainable owner; this plan may be freed before compilation completes. */
        compileTrainingWebGpu(tile_mnk?: number[] | null, kernel?: string | null, accumulation?: string | null): Promise<ResidentAttentionTraining>;
        free(): void;
    }
    /** Fused QKV -> attention -> output. Requires webgpu, no implicit readback. */
    export class ResidentAttentionTraining {
        private constructor();
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        /** Submission count, not proof of update acceptance. */
        readonly attemptedUpdates: bigint;
        /** Order: fused QKV weight/bias, output weight/bias. Owning immutable handles. */
        parameterTensors(): WgpuTensor[];
        tensorDevice(): WgpuTensorDevice;
        forward(input: WgpuTensor, biases: WgpuAttentionBiases): AttentionForward;
        /** Same owner/version and latest forward only. */
        backward(forward: AttentionForward, cotangent: WgpuTensor): AttentionGradients;
        /** All-or-none SGD of the four projection parameters, never runtime biases. */
        sgd(gradients: AttentionGradients, rate: number): ResidentParameterUpdate;
        free(): void;
    }
    export class AttentionForward {
        private constructor();
        readonly parameterRevision: bigint;
        predictionTensor(): WgpuTensor;
        free(): void;
    }
    export class AttentionGradients {
        private constructor();
        inputGradientTensor(): WgpuTensor;
        parameterGradientTensors(): WgpuTensor[];
        /** Logical bias derivatives; callers own broadcast/view adjoints and updates. */
        zBiasGradientTensor(): WgpuTensor | undefined;
        pairBiasGradientTensor(): WgpuTensor | undefined;
        free(): void;
    }
    export class ResidualAttentionPlan {
        private constructor();
        static fromPlans(pre: InferencePlan, attention: AttentionInferencePlan, feed_forward: InferencePlan): ResidualAttentionPlan;
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        /** Separate trainable owner; this plan may be freed before compilation completes. */
        compileTrainingWebGpu(tile_mnk?: number[] | null, kernel?: string | null, accumulation?: string | null): Promise<ResidentResidualAttentionTraining>;
        free(): void;
    }
    /** Pre-graph -> residual attention -> residual feed-forward. Requires webgpu, no implicit readback. */
    export class ResidentResidualAttentionTraining {
        private constructor();
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        /** Submission count, not proof of update acceptance. */
        readonly attemptedUpdates: bigint;
        /** Order: pre, fused QKV, output projection, then feed-forward parameters. Owning immutable handles. */
        parameterTensors(): WgpuTensor[];
        tensorDevice(): WgpuTensorDevice;
        forward(input: WgpuTensor, biases: WgpuAttentionBiases): ResidualAttentionForward;
        /** Same owner/version and latest forward only. */
        backward(forward: ResidualAttentionForward, cotangent: WgpuTensor): ResidualAttentionGradients;
        /** All-or-none SGD of every block parameter, never runtime biases. */
        sgd(gradients: ResidualAttentionGradients, rate: number): ResidentParameterUpdate;
        free(): void;
    }
    export class ResidualAttentionForward {
        private constructor();
        readonly parameterRevision: bigint;
        predictionTensor(): WgpuTensor;
        free(): void;
    }
    export class ResidualAttentionGradients {
        private constructor();
        inputGradientTensor(): WgpuTensor;
        parameterGradientTensors(): WgpuTensor[];
        /** Logical bias derivatives; callers own broadcast/view adjoints and updates. */
        zBiasGradientTensor(): WgpuTensor | undefined;
        pairBiasGradientTensor(): WgpuTensor | undefined;
        free(): void;
    }
    export class ResidentParameterUpdate {
        private constructor();
        readonly attemptedRevision: bigint;
        /** Explicit flag readback; rejects on a numerically rejected transaction. */
        read(): Promise<bigint>;
        free(): void;
    }

    /** Immutable N-D GPU storage; available with webgpu, never host Tensor storage. */
    export class WgpuTensorDevice {
        private constructor();
        static create(): Promise<WgpuTensorDevice>;
        upload(shape: number[], data: Float32Array): WgpuTensor;
        adapterInfo(): { name: string; backend: string; device_type: string };
        free(): void;
    }
    export class WgpuPointwiseInputs {
        constructor();
        free(): void;
        readonly length: number;
        add(tensor: WgpuTensor): void;
        set(slot: number, tensor: WgpuTensor): void;
        compile(steps: string): WgpuPointwisePlan;
    }

    export class WgpuPointwisePlan {
        private constructor();
        free(): void;
        run(inputs: WgpuPointwiseInputs, execution: string): WgpuTensor;
    }

    export class WgpuTensor {
        private constructor();
        readonly shape: Uint32Array;
        readonly strides: Uint32Array;
        readonly offset: number;
        readonly numel: number;
        readonly isContiguous: boolean;
        device(): WgpuTensorDevice;
        sharesStorageWith(other: WgpuTensor): boolean;
        reshape(shape: number[]): WgpuTensor;
        permute(axes: number[]): WgpuTensor;
        narrow(axis: number, start: number, length: number): WgpuTensor;
        broadcastTo(shape: number[]): WgpuTensor;
        contiguous(): WgpuTensor;
        add(rhs: WgpuTensor): WgpuTensor;
        mul(rhs: WgpuTensor): WgpuTensor;
        relu(): WgpuTensor;
        gelu(): WgpuTensor;
        /** NCHW channel-wise convolution with resident [C, KH, KW] weights and [C] bias. */
        depthwiseConv2d(weights: WgpuTensor, bias: WgpuTensor, strideH: number, strideW: number, padH: number, padW: number, dilationH: number, dilationW: number): WgpuTensor;
        /** NCHW dense convolution with resident [O, I, KH, KW] weights and [O] bias. */
        conv2d(weights: WgpuTensor, bias: WgpuTensor, strideH: number, strideW: number, padH: number, padW: number, dilationH: number, dilationW: number): WgpuTensor;
        /** Null/undefined is unmasked; zero is causal prefill. Inputs and biases are borrowed. */
        scaledDotAttention(keys: WgpuTensor, values: WgpuTensor, scale: number, causal_offset: number | null | undefined, biases: WgpuAttentionBiases): WgpuTensor;
        /** Logical input-shaped gradients; no implicit broadcast reduction or averaging. */
        scaledDotAttentionVjp(keys: WgpuTensor, values: WgpuTensor, upstream: WgpuTensor, scale: number, causal_offset: number | null | undefined, biases: WgpuAttentionBiases): WgpuAttentionGradients;
        snapshot(): WgpuTensorSnapshot;
        free(): void;
    }
    export class WgpuTensorSnapshot {
        private constructor();
        readonly shape: Uint32Array;
        readValues(): Promise<Float32Array>;
        free(): void;
    }

    /** Optional attention inputs retained as immutable Rust handles, not copied GPU storage. */
    export class WgpuAttentionBiases {
        constructor();
        setZBias(bias: WgpuTensor): void;
        setPairBias(bias: WgpuTensor): void;
        clearZBias(): void;
        clearPairBias(): void;
        free(): void;
    }

    /** Each getter returns an independently retained handle into the packed gradient allocation. */
    export class WgpuAttentionGradients {
        private constructor();
        readonly query: WgpuTensor;
        readonly key: WgpuTensor;
        readonly value: WgpuTensor;
        readonly zBias: WgpuTensor | undefined;
        readonly pairBias: WgpuTensor | undefined;
        free(): void;
    }

    /** Checked geometry and normalization using the same Rust contracts as native st-vision. */
    export class VisionTransformPipeline {
        private constructor();
        checkpointJson(): string;
        /** Restore RNG into matching transforms, retaining the local GPU device. */
        restoreCheckpointJson(payload: string): void;
        static createCpu(seed: number): VisionTransformPipeline;
        static createGpu(seed: number): Promise<VisionTransformPipeline>;
        addResize(height: number, width: number): void;
        addNormalize(means: Float32Array, stds: Float32Array): void;
        addCenterCrop(height: number, width: number): void;
        addRandomHorizontalFlip(probability: number): void;
        apply(channels: number, height: number, width: number, data: Float32Array): Promise<VisionImage>;
        /** Submit on WebGPU; the returned image remains resident until snapshot. */
        applyResident(channels: number, height: number, width: number, data: Float32Array): WgpuTensor;
        /** Transform packed NCHW images with one image-data upload; returns a resident rank-4 tensor. */
        applyResidentBatch(batchSize: number, channels: number, height: number, width: number, data: Float32Array): WgpuTensor;
        /** Continue an NCHW image pipeline with no host transfer. */
        applyFromResident(input: WgpuTensor): WgpuTensor;
        readonly backend: "cpu" | "webgpu";
        readonly adapterInfo: string | undefined;
        free(): void;
    }
    /** Rust-owned fixed-shape classifier and plain SGD; submission is not acceptance. */
    export class ResidentConvNeXtClassifier {
        private constructor();
        static defaultConfigJson(): string;
        static create(device: WgpuTensorDevice, config_json: string, num_classes: number, batch_size: number, seed: bigint): ResidentConvNeXtClassifier;
        static fromCheckpointJson(device: WgpuTensorDevice, payload: string): ResidentConvNeXtClassifier;
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        readonly attemptedUpdates: bigint;
        tensorDevice(): WgpuTensorDevice;
        parameterNames(): string[];
        parameterTensors(): WgpuTensor[];
        forward(input: WgpuTensor): ConvNeXtForward;
        backward(forward: ConvNeXtForward, cotangent: WgpuTensor): ConvNeXtGradients;
        sgd(gradients: ConvNeXtGradients, rate: number): ConvNeXtUpdate;
        checkpointSnapshot(): ConvNeXtCheckpointSnapshot;
        free(): void;
    }
    export class ConvNeXtForward {
        private constructor();
        readonly parameterRevision: bigint;
        predictionTensor(): WgpuTensor;
        free(): void;
    }
    export class ConvNeXtGradients {
        private constructor();
        inputGradientTensor(): WgpuTensor;
        parameterGradientTensors(): WgpuTensor[];
        free(): void;
    }
    export class ConvNeXtUpdate {
        private constructor();
        readonly attemptedRevision: bigint;
        /** Explicit readback; rejects unless every parameter update was accepted. */
        read(): Promise<bigint>;
        free(): void;
    }
    export class ConvNeXtCheckpointSnapshot {
        private constructor();
        /** Consume one frozen model snapshot; does not save DataLoader/RNG state. */
        readJson(): Promise<string>;
        free(): void;
    }
    /** Caller-populated classification data; trainers freeze a copy at creation. */
    export class TensorVisionDataset {
        constructor(descriptor: string);
        readonly length: number;
        push(channels: number, height: number, width: number, data: Float32Array, class_id: number, label?: string | null): void;
        free(): void;
    }
    /** Rust model/input/schedule owner. Seed fields in config JSON are decimal strings. */
    export class ResidentVisionTrainer {
        private constructor();
        static defaultConfigJson(): string;
        static create(device: WgpuTensorDevice, dataset: TensorVisionDataset, dataset_sha256: string, config_json: string): ResidentVisionTrainer;
        static createWithPipeline(device: WgpuTensorDevice, dataset: TensorVisionDataset, dataset_sha256: string, config_json: string, pipeline: VisionTransformPipeline): ResidentVisionTrainer;
        static fromCheckpointJson(device: WgpuTensorDevice, dataset: TensorVisionDataset, dataset_sha256: string, payload: string): ResidentVisionTrainer;
        static fromCheckpointJsonWithPipeline(device: WgpuTensorDevice, dataset: TensorVisionDataset, dataset_sha256: string, payload: string, pipeline: VisionTransformPipeline): ResidentVisionTrainer;
        restoreCheckpointJson(payload: string): void;
        stateJson(): string;
        applyZSpaceMetaOptimizerReportJson(report: string): string;
        readonly hasPendingUpdate: boolean;
        submitNext(): ResidentVisionSubmission;
        /** Holds a mutable owner borrow until resolved. No concurrent reuse/free. */
        settle(): Promise<ResidentVisionStepOutcome>;
        checkpointSnapshot(): VisionTrainingCheckpointSnapshot;
        free(): void;
    }
    export class ResidentVisionSubmission {
        private constructor();
        readonly attemptedRevision: bigint;
        readonly epoch: bigint;
        readonly learningRate: number;
        labels(): (string | null)[];
        images(): WgpuTensor;
        lossTensor(): WgpuTensor;
        free(): void;
    }
    export class ResidentVisionStepOutcome {
        private constructor();
        readonly attemptedRevision: bigint;
        readonly accepted: boolean;
        free(): void;
    }
    export class VisionTrainingCheckpointSnapshot {
        private constructor();
        /** Consumes a frozen, settled model/input/schedule checkpoint. */
        readJson(): Promise<string>;
        free(): void;
    }
    export class VisionImage {
        private constructor();
        readonly shape: Uint32Array;
        readonly values: Float32Array;
        free(): void;
    }
    export class ResidentGraphInference {
        private constructor();
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        readonly stageCount: number;
        readonly parameterCount: number;
        readonly generation: bigint;
        readonly submittedDispatches: bigint;
        adapterInfo(): { name: string; backend: string; device_type: string };
        tensorDevice(): WgpuTensorDevice;
        upload(data: Float32Array): void;
        setInputTensor(input: WgpuTensor): void;
        forwardTensor(input: WgpuTensor): WgpuTensor;
        forwardTensorSnapshot(input: WgpuTensor): WgpuTensorSnapshot;
        dispatch(): bigint;
        outputTensor(): WgpuTensor;
        snapshot(): GraphInferenceSnapshot;
        free(): void;
    }
    export class ResidentGraphAutograd {
        private constructor();
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        readonly stageCount: number;
        readonly parameterCount: number;
        readonly inputGeneration: bigint;
        readonly submittedForwards: bigint;
        readonly submittedBackwards: bigint;
        adapterInfo(): { name: string; backend: string; device_type: string };
        tensorDevice(): WgpuTensorDevice;
        upload(data: Float32Array): void;
        setInputTensor(input: WgpuTensor): void;
        /** Bind a resident input and predict in one GPU submission. */
        forwardWithInput(input: WgpuTensor): GraphForward;
        forward(): GraphForward;
        backward(forward: GraphForward, cotangent: WgpuTensor): GraphGradients;
        free(): void;
    }
    export class ResidentGraphLearner {
        private constructor();
        readonly momentumDamping: number | undefined;
        setMomentumDamping(damping: number): void;
        clearMomentum(): void;
        resetMomentum(): void;
        momentumTensors(): WgpuTensor[];
        readonly gradClipMaxNorm: number | undefined;
        setGradClipMaxNorm(max_norm: number): void;
        clearGradClip(): void;
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        readonly stageCount: number;
        readonly parameterCount: number;
        readonly gradientPolicy: string;
        readonly inputGeneration: bigint;
        readonly submittedForwards: bigint;
        readonly submittedBackwards: bigint;
        readonly submittedUpdates: bigint;
        adapterInfo(): { name: string; backend: string; device_type: string };
        tensorDevice(): WgpuTensorDevice;
        upload(input: Float32Array): void;
        setInputTensor(input: WgpuTensor): void;
        /** Bind a resident input and predict in one GPU submission. */
        forwardWithInput(input: WgpuTensor): GraphForward;
        forward(): GraphForward;
        backward(forward: GraphForward, cotangent: WgpuTensor): GraphGradients;
        /** Attempt number; acceptance requires reading an update snapshot. */
        sgd(gradients: GraphGradients, rate: number): bigint;
        sgdWeighted(batch: GraphGradientBatch, rate: number): bigint;
        gradientAccumulator(): GraphGradientAccumulator;
        zeroAccumulator(accumulator: GraphGradientAccumulator): void;
        accumulate(accumulator: GraphGradientAccumulator, gradients: GraphGradients, weight: number): bigint;
        sgdAccumulated(accumulator: GraphGradientAccumulator, rate: number): bigint;
        parameterSnapshot(): GraphTrainingParametersSnapshot;
        updateSnapshot(): GraphUpdateSnapshot;
        free(): void;
    }
    export class GraphGradientBatch {
        constructor();
        readonly length: number;
        add(gradients: GraphGradients, weight: number): void;
        free(): void;
    }
    export class GraphGradientAccumulator {
        private constructor();
        readonly length: bigint;
        readonly parameterGeneration: bigint;
        parameterGradientTensors(): WgpuTensor[];
        free(): void;
    }
    export class GraphUpdateSnapshot {
        private constructor();
        readonly inputGeneration: bigint;
        readonly submittedForward: bigint;
        readonly submittedUpdate: bigint;
        read(): Promise<bigint>;
        free(): void;
    }
    export class GraphForward {
        private constructor();
        readonly inputGeneration: bigint;
        readonly submittedForward: bigint;
        predictionTensor(): WgpuTensor;
        free(): void;
    }
    export class MeanSquaredError {
        constructor();
        /** Joint whole-loss-guarded value and exact prediction cotangent; no host read. */
        evaluateResident(prediction: WgpuTensor, target: WgpuTensor): ResidentLoss;
        free(): void;
    }
    export class CrossEntropyWithLogits {
        constructor(reduction?: string | null, ignore_index?: bigint | null, label_smoothing?: number | null);
        /** Class-last integer-label loss. None reduction uses an all-ones loss seed. */
        evaluateResident(prediction: WgpuTensor, target: WgpuTensor): ResidentLoss;
        free(): void;
    }
    export class ResidentLoss {
        private constructor();
        lossTensor(): WgpuTensor;
        predictionGradientTensor(): WgpuTensor;
        free(): void;
    }
    export class GraphGradients {
        private constructor();
        readonly inputGeneration: bigint;
        readonly submittedForward: bigint;
        readonly submittedBackward: bigint;
        readonly parameterCount: number;
        inputGradientTensor(): WgpuTensor;
        parameterGradientTensor(index: number): WgpuTensor;
        free(): void;
    }
    export class GraphInferenceSnapshot {
        private constructor();
        readonly shape: Uint32Array;
        readonly generation: bigint;
        readonly submittedDispatch: bigint;
        readValues(): Promise<Float32Array>;
        free(): void;
    }

    export class ResidentGraphTraining {
        private constructor();
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        readonly stageCount: number;
        readonly parameterCount: number;
        readonly gradientPolicy: string;
        readonly submittedSteps: bigint;
        readonly batchGeneration: bigint;
        adapterInfo(): { name: string; backend: string; device_type: string };
        uploadBatch(input: Float32Array, target: Float32Array): void;
        uploadBatchTensors(input: WgpuTensor, target: WgpuTensor): void;
        predictionTensor(): WgpuTensor;
        inputGradientTensor(): WgpuTensor;
        /** Submitted attempt, not acceptance. Read its owning snapshot. */
        step(learning_rate: number): bigint;
        lossSnapshot(): TrainingLossSnapshot;
        stateSnapshot(): GraphTrainingSnapshot;
        parameterSnapshot(): GraphTrainingParametersSnapshot;
        free(): void;
    }

    export class GraphTrainingSnapshot {
        private constructor();
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        readonly submittedStep: bigint;
        readonly batchGeneration: bigint;
        readonly gradientPolicy: string;
        readState(): Promise<GraphTrainingState>;
        free(): void;
    }

    export class GraphTrainingParametersSnapshot {
        private constructor();
        readPlan(): Promise<InferencePlan>;
        free(): void;
    }

    /** Pre-update loss/VJPs, post-update parameters, addressed by stable parameter ID. */
    export class GraphTrainingState {
        private constructor();
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        readonly stageCount: number;
        readonly parameterCount: number;
        readonly gradientPolicy: string;
        readonly submittedStep: bigint;
        readonly batchGeneration: bigint;
        readonly loss: number;
        predictionValues(): Float32Array;
        inputGradientValues(): Float32Array;
        parameterRole(parameter: number): string;
        parameterShape(parameter: number): Uint32Array;
        parameterValues(parameter: number): Float32Array;
        parameterGradientValues(parameter: number): Float32Array;
        effectiveGradientValues(parameter: number): Float32Array;
        /** Versioned parameter plan (v2 or v3), not runtime state or gradient policy. */
        toPlan(): InferencePlan;
        free(): void;
    }

    export class ResidentTraining {
        private constructor();
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        readonly stageCount: number;
        readonly submittedSteps: bigint;
        readonly batchGeneration: bigint;
        adapterInfo(): { name: string; backend: string; device_type: string };
        uploadBatch(input: Float32Array, target: Float32Array): void;
        /** Submitted attempt, not acceptance. Read its owning snapshot. */
        step(learning_rate: number): bigint;
        lossSnapshot(): TrainingLossSnapshot;
        stateSnapshot(): TrainingSnapshot;
        parameterSnapshot(): TrainingParametersSnapshot;
        free(): void;
    }

    export class TrainingLossSnapshot {
        private constructor();
        readonly submittedStep: bigint;
        readonly batchGeneration: bigint;
        read(): Promise<number>;
        free(): void;
    }

    export class TrainingSnapshot {
        private constructor();
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        readonly submittedStep: bigint;
        readonly batchGeneration: bigint;
        readState(): Promise<TrainingState>;
        free(): void;
    }

    export class TrainingParametersSnapshot {
        private constructor();
        readPlan(): Promise<InferencePlan>;
        free(): void;
    }

    /** Immutable host snapshot: pre-update loss/VJP and post-update parameters. */
    export class TrainingState {
        private constructor();
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        readonly stageCount: number;
        readonly submittedStep: bigint;
        readonly batchGeneration: bigint;
        readonly loss: number;
        predictionValues(): Float32Array;
        inputGradientValues(): Float32Array;
        layerShape(stage: number): Uint32Array;
        weightValues(stage: number): Float32Array;
        biasValues(stage: number): Float32Array;
        weightGradientValues(stage: number): Float32Array;
        biasGradientValues(stage: number): Float32Array;
        toPlan(): InferencePlan;
        free(): void;
    }

    export class ResidentInference {
        private constructor();
        readonly inputShape: Uint32Array;
        readonly outputShape: Uint32Array;
        readonly stageCount: number;
        readonly generation: bigint;
        adapterInfo(): { name: string; backend: string; device_type: string };
        upload(values: Float32Array): void;
        setInputTensor(input: WgpuTensor): void;
        tensorSnapshot(device: WgpuTensorDevice): WgpuTensor;
        dispatch(): bigint;
        snapshot(): InferenceSnapshot;
        free(): void;
    }

    /** Output and validation flags are captured at snapshot request time. */
    export class InferenceSnapshot {
        private constructor();
        readonly shape: Uint32Array;
        readonly generation: bigint;
        readValues(): Promise<Float32Array>;
        free(): void;
    }

    /** Ordered-f64 arithmetic means in WASM linear memory, not GPU storage. */
    export class TensorMeanBatch {
        constructor(rows: number, cols: number, partial_count: number, data: Float32Array);
        /** Finite scale; returns a new row-major Float32Array. */
        meanScaled(scale: number): Float32Array;
        free(): void;
    }

    /** Explicit WebGPU feature; persistent device-local matrix storage. */
    export class WgpuMatmul {
        private constructor();
        static create(rows: number, inner: number, cols: number): Promise<WgpuMatmul>;
        static createWithTile(rows: number, inner: number, cols: number, tile_m: number, tile_n: number, tile_k: number): Promise<WgpuMatmul>;
        static createWithKernel(rows: number, inner: number, cols: number, tile_m: number, tile_n: number, tile_k: number, kernel: string): Promise<WgpuMatmul>;
        static createWithOptions(rows: number, inner: number, cols: number, tile_m: number, tile_n: number, tile_k: number, kernel: string, accumulation: string): Promise<WgpuMatmul>;
        free(): void;
        readonly generation: bigint;
        readonly outputIsCurrent: boolean;
        readonly kernel: string;
        readonly accumulation: string;
        shape(): Uint32Array;
        tileMNK(): Uint32Array;
        workgroupSize(): Uint32Array;
        outputsPerThread(): Uint32Array;
        adapterInfo(): unknown;
        upload(lhs: Float32Array, rhs: Float32Array): void;
        uploadRhs(rhs: Float32Array): void;
        setLhsFrom(source: WgpuMatmul): void;
        dispatch(repetitions?: number | null): bigint;
        synchronize(): Promise<void>;
        readback(): Promise<Float32Array>;
    }

    /** Explicit WebGPU feature; exact two-stage rank, no CPU fallback. */
    export class WgpuRank {
        private constructor();
        static create(kind: "topk" | "midk" | "bottomk", rows: number, cols: number, k: number, tile_cols?: number | null, timestamp_queries?: boolean | null): Promise<WgpuRank>;
        static createFromAdaptation(session: RankAdaptationSession, candidate_index: number, timestamp_queries?: boolean | null): Promise<WgpuRank>;
        free(): void;
        readonly kind: string;
        readonly tileCols: number;
        readonly generation: bigint;
        readonly outputIsCurrent: boolean;
        readonly timestampQueriesEnabled: boolean;
        shape(): Uint32Array;
        adapterInfo(): unknown;
        upload(input: Float32Array): void;
        /** Enqueue a device-local snapshot copy; no host staging or persistent alias. */
        setInputFromMatmul(source: WgpuMatmul): void;
        dispatchFromMatmul(source: WgpuMatmul, repetitions?: number): bigint;
        dispatch(repetitions?: number): bigint;
        /** Opt-in private-device diagnostics; never policy feedback or fast-path timing. */
        profile(repetitions?: number | null): Promise<Record<string, unknown>>;
        synchronize(): Promise<void>;
        readback(): Promise<{values: Float32Array; indices: Int32Array; generation: bigint}>;
    }

    /** Structural receipt from the Rust-owned immutable reverse-mode graph. */
    export type AutogradGraphSummary = {
        contract_version: "spiraltorch.autograd.v1";
        semantic_owner: "st-tensor";
        node_count: number;
        operation_count: number;
        leaf_count: number;
        trainable_leaf_count: number;
        max_depth: number;
    };

    /** Atomic backward-pass receipt emitted by the shared Rust contract. */
    export type AutogradBackwardReport = AutogradGraphSummary & {
        gradient_node_count: number;
        leaf_gradient_count: number;
        seed_l2: number;
    };

    /** Return the reverse-mode contract version compiled into this WASM client. */
    export function autogradContractVersion(): "spiraltorch.autograd.v1";

    /** Return the crate that owns graph and reverse-mode semantics. */
    export function autogradSemanticOwner(): "st-tensor";

    /** Frozen packed source. Repack new optimizer parameters explicitly. */
    export class AutogradPackedRhs {
        private constructor();
        free(): void;
        sourceId(): string;
        rows(): number;
        cols(): number;
        requiresGrad(): boolean;
    }

    export interface CrossedRoleContrast {
        tokens: [number, number];
        bias: number;
        layout: number;
        cue: number;
        binding: number;
        layout_gains: [number, number];
        weakest: number;
        pair_winners: [number, number, number, number];
        greedy_ids: [number, number, number, number];
        pair_ties: [boolean, boolean, boolean, boolean];
    }

    /** Thin browser handle over the Rust-owned reverse-mode graph. */
    export class AutogradTensor {
        free(): void;
        constructor(rows: number, cols: number, values: Float32Array, requires_grad: boolean);
        id(): string;
        rows(): number;
        cols(): number;
        requiresGrad(): boolean;
        operationName(): string;
        values(): Float32Array;
        hasGradient(): boolean;
        gradientValues(): Float32Array;
        detach(): AutogradTensor;
        zeroGrad(): void;
        zeroGradGraph(): void;
        add(rhs: AutogradTensor): AutogradTensor;
        addRow(bias: AutogradTensor): AutogradTensor;
        relu(): AutogradTensor;
        gelu(): AutogradTensor;
        rowSoftmax(): AutogradTensor;
        rowEntmax15(): AutogradTensor;
        rowLogSoftmax(): AutogradTensor;
        choiceMirrorStep(learningRate: number, geometry?: "root" | "euclidean" | null): AutogradTensor;
        choicePatch(routes: AutogradTensor, plan: ChoicePatchSpec): AutogradTensor;
        choiceRelay(routes: AutogradTensor): AutogradTensor;
        choiceTransportLoss(plan: ChoiceTransportSpec): AutogradTensor;
        choiceWeave(plan: ChoiceWeaveSpec): AutogradTensor;
        crossedRoleContrast(firstId: number, secondId: number): CrossedRoleContrast;
        crossedRoleLoss(firstId: number, secondId: number): AutogradTensor;
        crossEntropyWithLogits(labels: Int32Array, reduction?: string | null, ignore_index?: number | null, label_smoothing?: number | null): AutogradTensor;
        sub(rhs: AutogradTensor): AutogradTensor;
        hadamard(rhs: AutogradTensor): AutogradTensor;
        matmul(rhs: AutogradTensor): AutogradTensor;
        prepackRhs(): AutogradPackedRhs;
        matmulPrepacked(rhs: AutogradPackedRhs): AutogradTensor;
        /** Affine gradients sum rows; defaults to epsilon=1e-5. */
        layerNormAffine(gamma: AutogradTensor, beta: AutogradTensor, epsilon?: number | null): AutogradTensor;
        gatherRows(indices: number[] | Uint32Array): AutogradTensor;
        scatterAddRows(indices: number[] | Uint32Array, outputRows: number): AutogradTensor;
        scale(factor: number): AutogradTensor;
        transpose(): AutogradTensor;
        sum(): AutogradTensor;
        mean(): AutogradTensor;
        dot(rhs: AutogradTensor): AutogradTensor;
        meanSquaredError(target: AutogradTensor): AutogradTensor;
        item(): number;
        backward(): AutogradBackwardReport;
        backwardWithGrad(values: Float32Array): AutogradBackwardReport;
        vectorJacobianProduct(input: AutogradTensor, values: Float32Array): Float32Array;
        graphSummary(): AutogradGraphSummary;
    }

    export class AutogradSgd {
        free(): void;
        constructor(learningRate: number);
        addParameter(parameter: AutogradTensor): number;
        learningRate(): number;
        parameterCount(): number;
        parameter(index: number): AutogradTensor;
        setLearningRate(learningRate: number): void;
        stepAndParameters(): AutogradTensor[];
        step(): void;
        zeroGrad(): void;
    }

    export type ChoiceGeometry = "probability" | "root";
    export type ChoicePatchSpec = {
        candidates: number[][];
        geometry: ChoiceGeometry;
        write_mask?: boolean[];
    };
    export type ChoiceLedgerEvent = Omit<ChoicePatchSpec, "write_mask"> & {
        event_mask?: boolean[];
        write_mask?: never;
    };
    export type ChoiceLedgerSpec = { write_mask: boolean[] };
    export type ChoiceLedgerAxes = { row_ids: string[]; column_ids: string[] };
    export type ChoiceLedgerSnapshot = ChoiceLedgerSpec & {
        contract_version: string;
        axes: ChoiceLedgerAxes;
        logit_bits: number[];
    };
    export class ChoiceLedger {
        free(): void;
        constructor(state: AutogradTensor, spec: ChoiceLedgerSpec);
        advance(routes: AutogradTensor, spec: ChoiceLedgerEvent): ChoiceLedger;
        detach(): ChoiceLedger;
        restrict(spec: ChoiceLedgerSpec): ChoiceLedger;
        routeHistory(): boolean[];
        writeMask(): boolean[];
        state(): AutogradTensor;
        snapshot(axes: ChoiceLedgerAxes): ChoiceLedgerSnapshot;
        static fromSnapshot(data: ChoiceLedgerSnapshot, axes: ChoiceLedgerAxes, spec: ChoiceLedgerSpec): ChoiceLedger;
    }

    export type ChoiceTraceSpec = { starts: number[]; width: number; paths: number; watch?: number | null };
    export type ChoiceTraceEdit = { holders?: number[] | null } & (
        | { shared: number[]; maps?: null }
        | { maps: number[][]; shared?: null }
    );
    export type ChoiceTraceQuery = { ids: number[]; include_hits?: boolean };
    export type ChoiceTraceFrame = {
        starts: number[]; width: number; watch: number | null; step: number;
        positions: number[][]; first_hits: (number | null)[][] | null;
    };
    export type ChoiceTraceOutcome = { positions: number[]; first_hits: (number | null)[] | null };
    export class ChoiceTrace {
        free(): void;
        constructor(spec: ChoiceTraceSpec);
        advance(edit: ChoiceTraceEdit): ChoiceTrace;
        frame(): ChoiceTraceFrame;
        gatherOrders(): number[][];
        outcomes(query: ChoiceTraceQuery): { outcomes: ChoiceTraceOutcome[]; path_to_outcome: number[] };
        weighted(laws: AutogradTensor, query: ChoiceTraceQuery): {
            outcome: ChoiceTraceOutcome; paths: number[]; probabilities: number[];
        }[];
        readout(laws: AutogradTensor, query: ChoiceTraceQuery): AutogradTensor;
    }

    type ChoiceTransportWeights = { transitions: number[][]; move_weight: number; keep_weight: number };
    export type ChoiceTransportSpec = ChoiceTransportWeights & { logits?: never };
    export type ChoiceTransportRequest = ChoiceTransportWeights & { logits: number[][] };
    type ChoiceReport = { contract_version: string; semantic_owner: string };
    export type ChoiceTransportPenalty = ChoiceReport & {
        orders: number[][];
        penalty: number;
        edges: { moved_ids: number; moved_dispersion: number; fixed_dispersion: number }[];
        logit_gradient: number[][];
    };
    export type ChoicePathRequest = { paths: number[][][] };
    export type ChoicePathReport = ChoiceReport & {
        frames: { candidates: number[][]; unanimous: (number | null)[] }[];
    };
    export type ChoiceProbeRequest = {
        likelihoods: number[][]; budget: number; geometry?: ChoiceGeometry; ridge?: number;
    };
    export type ChoiceTargetRequest = ChoiceProbeRequest & { targets: number[][] };
    type ChoiceDesign = ChoiceReport & {
        geometry: ChoiceGeometry; ridge: number; budget: number; hypotheses: number;
        selected: number[]; inert: number[]; near_best: { id: number; gain: number }[][];
    };
    export type ChoiceProbePlan = ChoiceDesign & { log_gains: number[] };
    export type ChoiceTargetPlan = ChoiceDesign & {
        target_count: number; risk_before: number; risk_after: number; risk_gains: number[];
    };
    export type ChoiceDecisionRequest = {
        checks: number[][]; outcome: number[]; selected: number[]; answers: (number | null)[];
        mistake_cost?: number | null; hold_cost?: number | null;
    };
    export type ChoiceDecision = {
        contract_version: string; decision: 0 | 1 | null;
        reason: "no_observations" | "missing" | "contradiction" | "consensus" | "ambiguous" | "cost" | "tie" | "review";
        matching: number[]; missing: number[]; counts: [number, number];
        costs: { zero: number; one: number; hold: number } | null;
    };
    type ChoiceMargins = { left: number[]; right: number[] };
    export type ChoiceWeaveSpec = ChoiceMargins & { orders?: number[][] | null };
    export type ChoiceWeave = ChoiceReport & ChoiceMargins & { orders: number[][]; basis: number[][] };
    type ChoiceEventFields = ChoiceMargins & { event: boolean[][] };
    export type ChoiceEventRequest = ChoiceEventFields & { limits?: never };
    export type ChoiceCellLimit = { row: number; column: number; lower?: number; upper?: number };
    export type ChoiceLimitedEventRequest = ChoiceEventFields & { limits: ChoiceCellLimit[] };
    export type ChoiceEventWitness = { count: number; table: number[][]; cover_left: number[]; cover_right: number[] };
    export type ChoiceEventBounds = ChoiceReport & {
        total: number; minimum: ChoiceEventWitness; maximum: ChoiceEventWitness;
    };
    export type ChoiceLimitedEventWitness = {
        count: number; table: number[][]; left_potential: number[]; right_potential: number[];
    };
    export type ChoiceLimitObstruction = { required: number; available: number } & (
        { reason: "lower"; axis: string; index: number } |
        { reason: "cut"; rows: number[]; columns: number[] }
    );
    export type ChoiceLimitedEventBounds = ChoiceReport & {
        total: number; feasible: boolean; obstruction: ChoiceLimitObstruction | null;
        minimum: ChoiceLimitedEventWitness | null; maximum: ChoiceLimitedEventWitness | null;
    };
    export type ChoiceEventQuestionRequest = ChoiceEventFields & {
        limits?: ChoiceCellLimit[]; threshold: number;
        questions: { row: number; column: number; at_least: number }[];
    };
    export type ChoiceEventRange = { minimum: number; maximum: number; decision: boolean | null };
    export type ChoiceEventQuestion = ChoiceReport & {
        threshold: number; before: ChoiceEventRange | null;
        branches: { no: ChoiceEventRange | null; yes: ChoiceEventRange | null }[];
        resolving: number[]; selected: number | null;
        reason: "infeasible" | "already_decided" | "ask" | "no_resolving_question";
    };

    export class Hypergrad {
        free(): void;
        constructor(curvature: number, learningRate: number, rows: number, cols: number);
        accumulateWave(values: Float32Array): void;
        accumulateVjp(values: Float32Array): void;
        applyProjected(values: Float32Array): Float32Array;
        gradient(): Float32Array;
        reset(): void;
    }
    export function encodeCausalPiecesJson(piecesJson: string, window: number, curvature: number, temperature: number): Float32Array;
    export function encodeCausalSuffixJson(piecesJson: string, start: number, window: number, curvature: number, temperature: number): Float32Array;
    export function clipPoincareRows(data: Float32Array, width: number, curvature: number): Float32Array;
    export function poincareDistances(data: Float32Array, other: Float32Array, width: number, curvature: number): Float64Array;

    export type ZSpaceTextSpec = {
        texts: string[]; width: number; encoding?: "bucket" | "lifted";
        normalization?: "none" | "nfc" | "nfkc"; curvature?: number; temperature?: number;
    };
    export type ZSpaceTextReport = ChoiceReport & Required<Omit<ZSpaceTextSpec, "texts">> & {
        unicode_version: [number, number, number]; normalized: string[];
        original_widths: number[]; widths: number[]; overflow: { index: number; suffix: string }[];
        prefix_collisions: number[][]; normalized_collisions: number[][]; symbol_collisions: number[][];
        coordinate_collisions: number[][] | null;
    };
    export type EncodedTextRows = { report: ZSpaceTextReport; rows: number[][] };
    export function choiceDecisionObject(request: ChoiceDecisionRequest): ChoiceDecision;
    export function choiceDecisionJson(requestJson: string): string;
    export function choicePathsObject(request: ChoicePathRequest): ChoicePathReport;
    export function choicePathsJson(requestJson: string): string;
    export function choiceEventBoundsObject(request: ChoiceEventRequest): ChoiceEventBounds;
    export function choiceEventBoundsJson(requestJson: string): string;
    export function choiceEventQuestionObject(request: ChoiceEventQuestionRequest): ChoiceEventQuestion;
    export function choiceEventQuestionJson(requestJson: string): string;
    export function choiceLimitedEventBoundsObject(request: ChoiceLimitedEventRequest): ChoiceLimitedEventBounds;
    export function choiceLimitedEventBoundsJson(requestJson: string): string;
    export function choiceProbePlanObject(request: ChoiceProbeRequest): ChoiceProbePlan;
    export function choiceProbePlanJson(requestJson: string): string;
    export function choiceTargetPlanObject(request: ChoiceTargetRequest): ChoiceTargetPlan;
    export function choiceTargetPlanJson(requestJson: string): string;
    export function choiceTransportPenaltyObject(request: ChoiceTransportRequest): ChoiceTransportPenalty;
    export function choiceTransportPenaltyJson(requestJson: string): string;
    export function choiceWeavePlanObject(request: ChoiceWeaveSpec): ChoiceWeave;
    export function choiceWeavePlanJson(requestJson: string): string;
    export function inspectZSpaceTextsObject(request: ZSpaceTextSpec): ZSpaceTextReport;
    export function inspectZSpaceTextsJson(requestJson: string): string;
    export function encodeZSpaceBatchObject(request: ZSpaceTextSpec): EncodedTextRows;
    export function encodeZSpaceBatchJson(requestJson: string): string;

    /** Bounds for the Rust-owned trailing periodic-suffix kernel. */
    export type ZSpacePeriodicityConfig = {
        maximum_period?: number;
        minimum_repetitions?: number;
    };

    /** Token sequence and optional proposal analyzed without duplicating Rust semantics. */
    export type ZSpacePeriodicityRequest = {
        token_ids: number[];
        appended_token_id?: number | null;
        config?: ZSpacePeriodicityConfig;
    };

    export type ZSpacePeriodicSuffix = {
        period: number;
        token_count: number;
        repeated_token_count: number;
        repetition_count: number;
    };

    /** Replayable periodicity report computed and validated by `st-core`. */
    export type ZSpacePeriodicityReport = {
        contract_version: "spiraltorch.zspace_periodicity.v1";
        kind: "spiraltorch.zspace_periodicity";
        semantic_owner: "st-core::runtime::zspace_periodicity";
        semantic_backend: "rust";
        analysis_validated: true;
        analysis_id: string;
        status: "ready";
        request: {
            token_ids: number[];
            appended_token_id: number | null;
            config: Required<ZSpacePeriodicityConfig>;
        };
        rule: string;
        analysis_id_rule: string;
        analysis_scope: "observed_sequence" | "observed_sequence_with_appended_token";
        input_token_count: number;
        effective_token_count: number;
        candidate_period_count: number;
        comparison_work_upper_bound: number;
        periodic_loop_detected: boolean;
        periodic_suffix: ZSpacePeriodicSuffix | null;
        periodic_suffix_token_ratio: number | null;
        periodic_suffix_repeated_token_ratio: number | null;
        efficacy_claim_ready: false;
        evidence_boundary: string;
    };

    /** Analyze a JSON request and return the canonical report as JSON. */
    export function zspacePeriodicityJson(requestJson: string): string;

    /** Analyze an object request and return the canonical report. */
    export function zspacePeriodicityObject(
        request: ZSpacePeriodicityRequest,
    ): ZSpacePeriodicityReport;

    /** Recompute a serialized report in Rust and reject any changed field. */
    export function validateZspacePeriodicityJson(reportJson: string): string;

    /** Recompute an object report in Rust and reject any changed field. */
    export function validateZspacePeriodicityObject(
        report: ZSpacePeriodicityReport,
    ): ZSpacePeriodicityReport;

    /** Numerical controls for the Rust-owned real-time stochastic step. */
    export type ZSpaceStochasticSchrodingerConfig = {
        time_step?: number;
        hopping_rate?: number;
        loss_rate?: number;
        noise_scale?: number;
    };

    /** Explicit state, potential, and standard-normal witness for one transition. */
    export type ZSpaceStochasticSchrodingerForwardRequest = {
        input: number[];
        potential: number[];
        standard_normal: number[];
        rows: number;
        features: number;
        config?: ZSpaceStochasticSchrodingerConfig;
    };

    /** Rust-normalized forward request embedded in replayable receipts. */
    export type ZSpaceStochasticSchrodingerCanonicalForwardRequest = Omit<
        ZSpaceStochasticSchrodingerForwardRequest,
        "config"
    > & {
        config: Required<ZSpaceStochasticSchrodingerConfig>;
    };

    export type ZSpaceStochasticSchrodingerAudit = {
        rows: number;
        features: number;
        pair_count: number;
        damping_factor: number;
        ensemble_dephasing_rate: number;
        expected_norm_ratio: number;
        initial_norm_squared: number;
        final_norm_squared: number;
        expected_final_norm_squared: number;
        max_row_norm_error: number;
        max_row_norm_tolerance_ratio: number;
        aggregate_norm_error: number;
        aggregate_norm_tolerance: number;
        max_phase_error: number;
        max_output_error: number;
        max_formula_tolerance_ratio: number;
        phase_rms: number;
        standard_normal_rms: number;
    };

    export type ZSpaceStochasticSchrodingerStep = {
        kind: "spiraltorch.stochastic_real_time_schrodinger";
        contract_version: "spiraltorch.stochastic_real_time_schrodinger.v1";
        semantic_owner: "st-core::dynamics::stochastic_schrodinger";
        semantic_backend: "rust";
        integrator: "strang_diagonal_pair_unitary";
        stochastic_calculus: "stratonovich";
        hamiltonian: string;
        noise_model: "independent_gaussian_phase_diffusion";
        open_system_mode: "uniform_no_jump_loss";
        output_observable: "real_quadrature";
        config: Required<ZSpaceStochasticSchrodingerConfig>;
        output_real: number[];
        output_imaginary: number[];
        phase: number[];
        audit: ZSpaceStochasticSchrodingerAudit;
    };

    /** Content-addressed transition receipt recomputable by every client. */
    export type ZSpaceStochasticSchrodingerForwardReceipt = {
        contract_version: "spiraltorch.zspace_stochastic_schrodinger_forward.v1";
        kind: "spiraltorch.zspace_stochastic_schrodinger_forward";
        semantic_owner: "st-core::dynamics::stochastic_schrodinger";
        semantic_backend: "rust";
        protocol_owner: "st-core::runtime::zspace_stochastic_schrodinger";
        forward_validated: true;
        forward_id: string;
        id_rule: string;
        status: "ready";
        request: ZSpaceStochasticSchrodingerCanonicalForwardRequest;
        step: ZSpaceStochasticSchrodingerStep;
        efficacy_claim_ready: false;
        evidence_boundary: string;
    };

    export type ZSpaceStochasticSchrodingerVjpRequest = {
        forward_request: ZSpaceStochasticSchrodingerForwardRequest;
        grad_output_real: number[];
    };

    /** Rust-normalized VJP request embedded in replayable receipts. */
    export type ZSpaceStochasticSchrodingerCanonicalVjpRequest = Omit<
        ZSpaceStochasticSchrodingerVjpRequest,
        "forward_request"
    > & {
        forward_request: ZSpaceStochasticSchrodingerCanonicalForwardRequest;
    };

    export type ZSpaceStochasticSchrodingerBackward = {
        grad_input: number[];
        grad_potential: number[];
    };

    export type ZSpaceStochasticSchrodingerBackwardAudit = {
        rows: number;
        features: number;
        max_grad_input_error: number;
        max_grad_potential_error: number;
        max_formula_tolerance_ratio: number;
    };

    /** Input/potential VJP of output_real; noise/config are fixed witnesses. */
    export type ZSpaceStochasticSchrodingerVjpReceipt = {
        contract_version: "spiraltorch.zspace_stochastic_schrodinger_vjp.v1";
        kind: "spiraltorch.zspace_stochastic_schrodinger_vjp";
        semantic_owner: "st-core::dynamics::stochastic_schrodinger";
        semantic_backend: "rust";
        protocol_owner: "st-core::runtime::zspace_stochastic_schrodinger";
        vjp_validated: true;
        vjp_id: string;
        forward_id: string;
        id_rule: string;
        status: "ready";
        request: ZSpaceStochasticSchrodingerCanonicalVjpRequest;
        output_observable: "real_quadrature";
        gradient_semantics: string;
        result: ZSpaceStochasticSchrodingerBackward;
        audit: ZSpaceStochasticSchrodingerBackwardAudit;
        efficacy_claim_ready: false;
        evidence_boundary: string;
    };

    /** Run a bounded JSON forward request and return its canonical receipt JSON. */
    export function zspaceStochasticSchrodingerForwardJson(
        requestJson: string,
    ): string;

    /** Recompute a forward receipt in Rust and reject any changed field. */
    export function validateZspaceStochasticSchrodingerForwardJson(
        receiptJson: string,
    ): string;

    /** Run a bounded JSON VJP request and return its canonical receipt JSON. */
    export function zspaceStochasticSchrodingerVjpJson(
        requestJson: string,
    ): string;

    /** Recompute a VJP receipt in Rust and reject any changed field. */
    export function validateZspaceStochasticSchrodingerVjpJson(
        receiptJson: string,
    ): string;

    /** Both quadratures are mandatory; omit cotangent for forward-only evolution. */
    export type ZSpaceSchrodingerComplexRequest = {
        forward_request: ZSpaceStochasticSchrodingerForwardRequest;
        input_imaginary: number[];
        cotangent?: { real: number[]; imaginary: number[] } | null;
    };

    export type ZSpaceSchrodingerComplexReceipt = {
        contract_version: "spiraltorch.zspace_stochastic_schrodinger_complex_step.v1";
        kind: "spiraltorch.zspace_stochastic_schrodinger_complex_step";
        semantic_owner: "st-core::dynamics::stochastic_schrodinger";
        semantic_backend: "rust";
        protocol_owner: "st-core::runtime::zspace_stochastic_schrodinger";
        evaluation_id: string;
        id_rule: string;
        status: "ready";
        request: {
            forward_request: ZSpaceStochasticSchrodingerCanonicalForwardRequest;
            input_imaginary: number[];
            cotangent: { real: number[]; imaginary: number[] } | null;
        };
        step: {
            contract_version: "spiraltorch.stochastic_complex_schrodinger.v1";
            arithmetic: "libm_0.2.16_f32_phase_f64_complex";
            output_real: number[];
            output_imaginary: number[];
            phase: number[];
            initial_norm_squared: number;
            final_norm_squared: number;
            expected_norm_ratio: number;
            max_row_norm_error: number;
        };
        gradient: {
            grad_input_real: number[];
            grad_input_imaginary: number[];
            grad_potential: number[];
        } | null;
        gradient_semantics: string;
        efficacy_claim_ready: false;
        evidence_boundary: string;
    };

    /** Rust-owned complex evolution and optional real Euclidean VJP. */
    export function zspaceStochasticSchrodingerComplexStepJson(requestJson: string): string;
    export function validateZspaceStochasticSchrodingerComplexJson(receiptJson: string): string;

    /** One content type owned by a Rust runtime protocol. */
    export type ZSpaceRuntimeProtocolArtifact = {
        name: string;
        contract_version: string;
        discriminator_field: "kind" | "schema";
        discriminator_value: string;
    };

    /** Rust-published bounds charged before protocol deserialization. */
    export type ZSpaceRuntimeProtocolAdmissionLimits = {
        maximum_bytes: number;
        maximum_nodes: number;
        maximum_depth: number;
    };

    /** Exact normal-ingress guarantee; trusted legacy replay is separate. */
    export type ZSpaceRuntimeProtocolAdmission = {
        profile:
            | "typed_native"
            | "passive_json_containers"
            | "bounded_json_string";
        guarantee: string;
        limits: ZSpaceRuntimeProtocolAdmissionLimits | null;
    };

    /** Exact admission-certified operations exposed without local semantics. */
    export type ZSpaceRuntimeProtocolClientSurface = {
        client: "rust" | "python" | "wasm";
        package: "st-core" | "spiraltorch" | "spiraltorch-wasm";
        transport: "native" | "bounded_mapping" | "bounded_json";
        normal_admission: ZSpaceRuntimeProtocolAdmission;
        operations: string[];
        trusted_legacy_replay: boolean;
    };

    /** One protocol family whose admission and semantics remain Rust-owned. */
    export type ZSpaceRuntimeProtocolDescriptor = {
        name:
            | "generation_evidence"
            | "periodicity"
            | "stochastic_schrodinger"
            | "stochastic_schrodinger_complex"
            | "repetition_unlikelihood"
            | "semantic_review";
        semantic_owner: string;
        semantic_backend: "rust";
        admission_owner: "rust";
        artifacts: ZSpaceRuntimeProtocolArtifact[];
        clients: ZSpaceRuntimeProtocolClientSurface[];
    };

    /** Content-addressed cross-client surface generated and validated by `st-core`. */
    export type ZSpaceRuntimeProtocolCatalog = {
        contract_version: "spiraltorch.zspace_runtime_protocol_catalog.v4";
        kind: "spiraltorch.zspace_runtime_protocol_catalog";
        semantic_owner: "st-core::runtime::zspace_runtime_protocol_catalog";
        semantic_backend: "rust";
        catalog_validated: true;
        catalog_id: string;
        catalog_id_rule: string;
        status: "ready";
        protocol_count: number;
        protocol_order_rule: "generation_evidence,periodicity,stochastic_schrodinger,stochastic_schrodinger_complex,repetition_unlikelihood,semantic_review";
        client_order_rule: "rust,python,wasm";
        legacy_replay_policy: string;
        protocols: ZSpaceRuntimeProtocolDescriptor[];
    };

    export function zspaceRuntimeProtocolCatalogJson(): string;
    export function zspaceRuntimeProtocolCatalogObject(): ZSpaceRuntimeProtocolCatalog;
    export function validateZspaceRuntimeProtocolCatalogJson(
        catalogJson: string,
    ): string;

    /** A held-out continuation committed to the shared Rust evidence protocol. */
    export type ZSpaceGenerationEvidenceSample = {
        prompt_id: string;
        seed: number;
        continuation_token_ids: number[];
    };

    /** Content-addressed identities and tokenizer-agnostic continuation tokens. */
    export type ZSpaceGenerationEvidenceRequest = {
        protocol_id: string;
        runtime_identity_id: string;
        model_artifact_id: string;
        prompt_set_id: string;
        decoding_config_id: string;
        samples: ZSpaceGenerationEvidenceSample[];
    };

    export type ZSpaceGenerationNgramEvidence = {
        order: number;
        possible_count: number;
        unique_count: number;
        repeated_occurrence_count: number;
        maximum_occurrence_count: number;
        distinct_ratio: number | null;
        repetition_ratio: number | null;
    };

    export type ZSpaceGenerationSampleEvidence = {
        prompt_id: string;
        seed: number;
        token_count: number;
        empty_continuation: boolean;
        adjacent_transition_count: number;
        consecutive_repeated_token_count: number;
        consecutive_repetition_ratio: number | null;
        periodic_loop_detected: boolean;
        periodic_suffix_period: number | null;
        periodic_suffix_token_count: number;
        periodic_suffix_repeated_token_count: number;
        periodic_suffix_repetition_count: number;
        periodic_suffix_repeated_token_ratio: number | null;
        loop_score: number;
        ngrams: ZSpaceGenerationNgramEvidence[];
    };

    export type ZSpaceGenerationAggregateEvidence = {
        sample_count: number;
        nonempty_sample_count: number;
        empty_sample_count: number;
        total_token_count: number;
        minimum_token_count: number;
        maximum_token_count: number;
        adjacent_transition_count: number;
        consecutive_repeated_token_count: number;
        consecutive_repetition_ratio: number | null;
        periodic_loop_sample_count: number;
        periodic_loop_sample_ratio: number;
        periodic_suffix_repeated_token_count: number;
        periodic_suffix_repeated_token_ratio: number | null;
        sample_mean_loop_score: number;
        maximum_loop_score: number;
        ngrams: ZSpaceGenerationNgramEvidence[];
    };

    /** Canonical, replayable generation evidence computed by `st-core`. */
    export type ZSpaceGenerationEvidenceReport = {
        contract_version: "spiraltorch.zspace_generation_evidence.v1";
        kind: "spiraltorch.zspace_generation_evidence";
        semantic_owner: "st-core::runtime::zspace_generation_evidence";
        semantic_backend: "rust";
        evidence_validated: true;
        evidence_id: string;
        status: "ready";
        request: ZSpaceGenerationEvidenceRequest;
        metric_rule: string;
        loop_score_rule: string;
        ngram_orders: [1, 2, 3, 4];
        periodic_suffix_max_period: number;
        periodic_suffix_min_repetitions: number;
        sample_count: number;
        evidence_scope: "held_out_generation_token_observation";
        samples: ZSpaceGenerationSampleEvidence[];
        aggregate: ZSpaceGenerationAggregateEvidence;
        efficacy_claim_ready: false;
        evidence_boundary: string;
        efficacy_claim_requirements: string;
    };

    /** Summarize held-out continuation tokens through the Rust semantic core. */
    export function zspaceGenerationEvidenceJson(requestJson: string): string;
    /** Trusted-local convenience; use the JSON route for untrusted input. */
    export function zspaceGenerationEvidenceObject(
        request: ZSpaceGenerationEvidenceRequest,
    ): ZSpaceGenerationEvidenceReport;

    /** Recompute persisted evidence and reject any changed field. */
    export function validateZspaceGenerationEvidenceJson(reportJson: string): string;
    /** Trusted-local convenience; use the JSON route for untrusted input. */
    export function validateZspaceGenerationEvidenceObject(
        report: ZSpaceGenerationEvidenceReport,
    ): ZSpaceGenerationEvidenceReport;

    export type ZSpaceRepetitionUnlikelihoodCandidateSource =
        | { kind: "prior_continuation"; ngram_order: number }
        | { kind: "model_topk_history"; proposal_top_k: number }
        | { kind: "model_topk_periodic"; proposal_top_k: number };

    export type ZSpaceRepetitionUnlikelihoodConfig = {
        strength: number;
        candidate_source: ZSpaceRepetitionUnlikelihoodCandidateSource;
        context_window: number;
        max_candidates_per_position: number;
    };

    export type ZSpaceRepetitionUnlikelihoodSequence = {
        token_ids: number[];
        token_mask: boolean[];
        label_mask: boolean[];
        proposal_token_ids?: number[][] | null;
    };

    export type ZSpaceRepetitionUnlikelihoodRequest = {
        config: ZSpaceRepetitionUnlikelihoodConfig;
        sequences: ZSpaceRepetitionUnlikelihoodSequence[];
    };

    export type ZSpaceRepetitionUnlikelihoodCandidate = {
        token_id: number;
        occurrence_count: number;
        most_recent_distance: number;
        proposal_rank?: number;
        periodic_suffix_period?: number;
        periodic_suffix_token_count?: number;
        periodic_suffix_repeated_token_count?: number;
        periodic_suffix_repetition_count?: number;
    };

    export type ZSpaceRepetitionUnlikelihoodPosition = {
        sequence_index: number;
        prediction_index: number;
        target_index: number;
        target_token_id: number;
        matched_prefix_token_ids?: number[];
        candidates: ZSpaceRepetitionUnlikelihoodCandidate[];
    };

    export type ZSpaceRepetitionUnlikelihoodAggregate = {
        sequence_count: number;
        total_token_count: number;
        eligible_target_count: number;
        active_position_count: number;
        candidate_count: number;
        excluded_target_match_count: number;
        proposal_count: number;
        excluded_target_proposal_count: number;
        excluded_out_of_history_proposal_count: number;
        excluded_non_periodic_proposal_count: number;
        periodic_candidate_count: number;
        truncated_candidate_count: number;
        maximum_candidates_per_active_position: number;
        active_position_ratio: number | null;
        mean_candidates_per_active_position: number | null;
    };

    /** Canonical negative-token plan owned and bounded by `st-core`. */
    export type ZSpaceRepetitionUnlikelihoodPlan = {
        contract_version: "spiraltorch.zspace_repetition_unlikelihood.v3";
        kind: "spiraltorch.zspace_repetition_unlikelihood_plan";
        semantic_owner: "st-core::runtime::zspace_repetition_unlikelihood";
        semantic_backend: "rust";
        differentiation_owner: "model-client-autograd";
        proposal_owner: "model-client-no-grad";
        plan_validated: true;
        plan_id: string;
        status: "ready";
        request: ZSpaceRepetitionUnlikelihoodRequest;
        proposal_rule: string;
        candidate_rule: string;
        objective_rule: string;
        probability_epsilon: number;
        periodic_suffix_max_period: number;
        periodic_suffix_min_repetitions: number;
        positions: ZSpaceRepetitionUnlikelihoodPosition[];
        aggregate: ZSpaceRepetitionUnlikelihoodAggregate;
        efficacy_claim_ready: false;
        evidence_boundary: string;
    };

    /** Plan in Rust within shared work/output budgets and bounded browser ingress. */
    export type ZSpaceRepetitionObjectiveConfig = {
        normalization: "active_positions" | "eligible_targets";
        schedule: { kind: "constant" } | {
            kind: "linear_decay";
            start_update: number;
            end_update: number;
            final_scale: number;
        };
    };
    export type ZSpaceRepetitionObjectiveRequest = {
        config: ZSpaceRepetitionObjectiveConfig;
        base_strength: number;
        completed_update_slots: number;
        active_position_count: number;
        eligible_target_count: number;
    };
    export type ZSpaceRepetitionObjectiveControl = {
        policy: {
            contract_version: "spiraltorch.zspace_repetition_objective.v1";
            semantic_owner: "st-core::runtime::zspace_repetition_objective";
            clock_rule: string;
            objective_rule: string;
            config: ZSpaceRepetitionObjectiveConfig;
            base_strength: number;
            policy_id: string;
        };
        completed_update_slots: number;
        active_position_count: number;
        eligible_target_count: number;
        schedule_scale: number;
        normalization_scale: number;
        effective_strength: number;
    };
    /** Per-microbatch scaling of the active-position mean; not a global token mean. */
    export function zspaceRepetitionObjectiveControlObject(request: ZSpaceRepetitionObjectiveRequest): ZSpaceRepetitionObjectiveControl;
    export function zspaceRepetitionObjectiveControlJson(requestJson: string): string;

    export type ZSpaceRepetitionNormalization = "original_active" | "retained_active";
    export type ZSpaceRepetitionScopeRequest = {
        request: ZSpaceRepetitionUnlikelihoodRequest;
        filter: { kind: "exempt_target"; token_id: number }
            | { kind: "target_mask"; penalty_mask: boolean[][] };
        normalization: ZSpaceRepetitionNormalization;
    };
    export type ZSpaceRepetitionScope = {
        contract_version: "spiraltorch.zspace_repetition_scope.v1";
        normalization: ZSpaceRepetitionNormalization;
        original: ZSpaceRepetitionUnlikelihoodAggregate;
        active_position_count: number;
        excluded_position_count: number;
        denominator: number;
        mean_scale: number;
        positions: ZSpaceRepetitionUnlikelihoodPosition[];
    };
    /** Target-indexed auxiliary loss only. Does not remove labels or edit token history. */
    export function zspaceRepetitionScopeObject(request: ZSpaceRepetitionScopeRequest): ZSpaceRepetitionScope;
    export function zspaceRepetitionScopeJson(requestJson: string): string;
    export function zspaceRepetitionUnlikelihoodPlanJson(requestJson: string): string;
    export function zspaceRepetitionUnlikelihoodPlanObject(
        request: ZSpaceRepetitionUnlikelihoodRequest,
    ): ZSpaceRepetitionUnlikelihoodPlan;

    /** Recompute v3 after bounded browser ingress and reject any changed field. */
    export function validateZspaceRepetitionUnlikelihoodPlanJson(planJson: string): string;
    export function validateZspaceRepetitionUnlikelihoodPlanObject(
        plan: ZSpaceRepetitionUnlikelihoodPlan,
    ): ZSpaceRepetitionUnlikelihoodPlan;

    export type ZSpaceSemanticReviewCandidateLabel = "A" | "B" | "C";
    export type ZSpaceSemanticReviewPreference = ZSpaceSemanticReviewCandidateLabel | "tie";

    export type ZSpaceSemanticReviewCandidate = {
        candidate_label: ZSpaceSemanticReviewCandidateLabel;
        continuation: string;
    };

    export type ZSpaceSemanticReviewGroup = {
        group_id: string;
        prompt: string;
        candidates: [
            ZSpaceSemanticReviewCandidate,
            ZSpaceSemanticReviewCandidate,
            ZSpaceSemanticReviewCandidate,
        ];
    };

    export type ZSpaceSemanticReviewRubric = {
        fluency: "integer 1 through 5";
        prompt_relevance: "integer 1 through 5";
        local_coherence: "integer 1 through 5";
        non_repetition: "integer 1 through 5";
        preference: "A, B, C, or tie";
    };

    /** Uncommitted packet content; Rust owns fixed fields, counts, and packet identity. */
    export type ZSpaceSemanticReviewPacketRequest = {
        protocol_id: string;
        prompt_set_id: string;
        blinding_key_sha256: string;
        blinding_map_id: string;
        instructions: string;
        rubric: ZSpaceSemanticReviewRubric;
        groups: ZSpaceSemanticReviewGroup[];
    };

    export type ZSpaceSemanticReviewPacket = {
        schema: "spiraltorch.hf_blinded_semantic_review_packet.v1";
        status: "ready_for_blinded_review";
        protocol_id: string;
        prompt_set_id: string;
        blinding_key_sha256: string;
        blinding_map_id: string;
        group_count: number;
        candidate_count: number;
        instructions: string;
        rubric: ZSpaceSemanticReviewRubric;
        groups: ZSpaceSemanticReviewGroup[];
        packet_id: string;
    };

    export type ZSpaceSemanticReviewMapEntry = {
        group_id: string;
        seed: number;
        prompt_id: string;
        candidate_to_arm: Record<ZSpaceSemanticReviewCandidateLabel, string>;
    };

    export type ZSpaceSemanticReviewMapIdRequest = {
        entries: ZSpaceSemanticReviewMapEntry[];
    };

    export type ZSpaceSemanticReviewMap = {
        schema: "spiraltorch.hf_blinded_semantic_review_map.v1";
        status: "sealed_pending_review";
        protocol_id: string;
        packet_id: string;
        blinding_key_sha256: string;
        entries: ZSpaceSemanticReviewMapEntry[];
    };

    export type ZSpaceSemanticReviewCandidateScore = {
        candidate_label: ZSpaceSemanticReviewCandidateLabel;
        fluency: 1 | 2 | 3 | 4 | 5;
        prompt_relevance: 1 | 2 | 3 | 4 | 5;
        local_coherence: 1 | 2 | 3 | 4 | 5;
        non_repetition: 1 | 2 | 3 | 4 | 5;
    };

    export type ZSpaceSemanticReviewGroupResponse = {
        group_id: string;
        scores: [
            ZSpaceSemanticReviewCandidateScore,
            ZSpaceSemanticReviewCandidateScore,
            ZSpaceSemanticReviewCandidateScore,
        ];
        preference: ZSpaceSemanticReviewPreference;
    };

    export type ZSpaceSemanticReviewDraft = {
        schema: "spiraltorch.hf_blinded_semantic_review_draft.v1";
        packet_id: string;
        reviewer_id: string;
        review_session_id: string;
        responses: ZSpaceSemanticReviewGroupResponse[];
    };

    export type ZSpaceSemanticReviewPacketReceipt = {
        contract_version: "spiraltorch.zspace_semantic_review_packet.v1";
        kind: "spiraltorch.zspace_semantic_review_packet";
        semantic_owner: "st-core::runtime::zspace_semantic_review";
        semantic_backend: "rust";
        packet_validated: true;
        status: "ready";
        packet_id: string;
        protocol_id: string;
        prompt_set_id: string;
        blinding_key_sha256: string;
        blinding_map_id: string;
        group_count: number;
        candidate_count: number;
        candidate_labels: ["A", "B", "C"];
        score_dimensions: [
            "fluency",
            "prompt_relevance",
            "local_coherence",
            "non_repetition",
        ];
        score_minimum: 1;
        score_maximum: 5;
        preference_values: ["A", "B", "C", "tie"];
        packet_id_rule: string;
        blinding_map_id_rule: string;
        human_review_complete: false;
        unblind_ready: false;
        efficacy_claim_ready: false;
        evidence_boundary: string;
        packet: ZSpaceSemanticReviewPacket;
    };

    export type ZSpaceSemanticReviewDraftRequest = {
        packet: ZSpaceSemanticReviewPacket;
        draft: ZSpaceSemanticReviewDraft;
    };

    export type ZSpaceSemanticReviewDraftReceipt = {
        contract_version: "spiraltorch.zspace_semantic_review_draft.v1";
        kind: "spiraltorch.zspace_semantic_review_draft";
        semantic_owner: "st-core::runtime::zspace_semantic_review";
        semantic_backend: "rust";
        draft_validated: true;
        status: "in_progress" | "ready_for_unblind";
        draft_id: string;
        response_id: string | null;
        packet_id: string;
        reviewer_id: string;
        review_session_id: string;
        group_count: number;
        completed_group_count: number;
        remaining_group_count: number;
        scored_candidate_count: number;
        completion_ratio: number;
        missing_group_ids: string[];
        human_review_complete: boolean;
        unblind_ready: boolean;
        efficacy_claim_ready: false;
        evidence_boundary: string;
        request: ZSpaceSemanticReviewDraftRequest;
    };

    export type ZSpaceSemanticReviewMeanScores = {
        fluency: number;
        prompt_relevance: number;
        local_coherence: number;
        non_repetition: number;
        overall: number;
    };

    export type ZSpaceSemanticReviewArmAggregate = {
        arm: string;
        candidate_count: number;
        mean_scores: ZSpaceSemanticReviewMeanScores;
        preference_win_count: number;
        preference_share_of_groups: number;
    };

    export type ZSpaceSemanticReviewSeedAggregate = {
        seed: number;
        group_count: number;
        tie_preference_count: number;
        arms: ZSpaceSemanticReviewArmAggregate[];
    };

    export type ZSpaceSemanticReviewUnblindRequest = {
        packet: ZSpaceSemanticReviewPacket;
        draft: ZSpaceSemanticReviewDraft;
        blinding_map: ZSpaceSemanticReviewMap;
    };

    export type ZSpaceSemanticReviewUnblindReport = {
        contract_version: "spiraltorch.zspace_semantic_review_unblind.v1";
        kind: "spiraltorch.zspace_semantic_review_unblind";
        semantic_owner: "st-core::runtime::zspace_semantic_review";
        semantic_backend: "rust";
        unblind_validated: true;
        status: "unblinded";
        unblind_id: string;
        packet_id: string;
        response_id: string;
        blinding_map_id: string;
        protocol_id: string;
        reviewer_id: string;
        review_session_id: string;
        reviewed_group_count: number;
        unblinded_candidate_count: number;
        arm_count: number;
        tie_preference_count: number;
        arms: ZSpaceSemanticReviewArmAggregate[];
        seeds: ZSpaceSemanticReviewSeedAggregate[];
        human_review_complete: true;
        structural_blinding_inputs_validated: true;
        reviewer_blinding_behavior_verified: false;
        efficacy_claim_ready: false;
        evidence_boundary: string;
        request: ZSpaceSemanticReviewUnblindRequest;
    };

    /** Seal and validate a packet in the Rust semantic core. */
    export function sealZspaceSemanticReviewPacketJson(requestJson: string): string;
    export function sealZspaceSemanticReviewPacketObject(
        request: ZSpaceSemanticReviewPacketRequest,
    ): ZSpaceSemanticReviewPacketReceipt;

    /** Commit the exact pre-review candidate-to-arm assignments in Rust. */
    export function zspaceSemanticReviewMapIdJson(requestJson: string): string;
    export function zspaceSemanticReviewMapIdObject(
        request: ZSpaceSemanticReviewMapIdRequest,
    ): string;

    export function validateZspaceSemanticReviewPacketJson(packetJson: string): string;
    export function validateZspaceSemanticReviewPacketObject(
        packet: ZSpaceSemanticReviewPacket,
    ): ZSpaceSemanticReviewPacketReceipt;
    export function validateZspaceSemanticReviewPacketReceiptJson(receiptJson: string): string;
    export function validateZspaceSemanticReviewPacketReceiptObject(
        receipt: ZSpaceSemanticReviewPacketReceipt,
    ): ZSpaceSemanticReviewPacketReceipt;

    export function summarizeZspaceSemanticReviewDraftJson(requestJson: string): string;
    export function summarizeZspaceSemanticReviewDraftObject(
        request: ZSpaceSemanticReviewDraftRequest,
    ): ZSpaceSemanticReviewDraftReceipt;
    export function validateZspaceSemanticReviewDraftReceiptJson(receiptJson: string): string;
    export function validateZspaceSemanticReviewDraftReceiptObject(
        receipt: ZSpaceSemanticReviewDraftReceipt,
    ): ZSpaceSemanticReviewDraftReceipt;

    export function unblindZspaceSemanticReviewJson(requestJson: string): string;
    export function unblindZspaceSemanticReviewObject(
        request: ZSpaceSemanticReviewUnblindRequest,
    ): ZSpaceSemanticReviewUnblindReport;
    export function validateZspaceSemanticReviewUnblindJson(reportJson: string): string;
    export function validateZspaceSemanticReviewUnblindObject(
        report: ZSpaceSemanticReviewUnblindReport,
    ): ZSpaceSemanticReviewUnblindReport;

    /** Palette identifiers accepted by {@link FractalCanvas.set_palette}. */
    export type CanvasPaletteName =
        | "blue-magenta"
        | "blue_magenta"
        | "blue"
        | "turbo"
        | "grayscale"
        | "grey"
        | "gray";

    /** Canonical palette names reported by {@link FractalCanvas.palette}. */
    export type CanvasPaletteCanonicalName = "blue-magenta" | "turbo" | "grayscale";

    export type WasmReportAuditStatus = "ready" | "usable" | "needs_attention";

    export type ToposRuntimeMode =
        | "balanced"
        | "guarded"
        | "exploratory"
        | "contextual"
        | "training_first"
        | "inference_first";

    export type ToposRuntimeProfileInput = {
        training_gain?: number;
        inference_gain?: number;
        closure_risk?: number;
        exploration_budget?: number;
        control_energy?: number;
        training_rate_scale?: number;
        training_gradient_bias_scale?: number;
        inference_temperature?: number;
        inference_top_p?: number;
        inference_context_weight?: number;
        learning_inference_balance?: number;
    };

    export type ToposRuntimeProfile = Required<ToposRuntimeProfileInput> & {
        vector: [number, number, number, number, number];
    };

    export type ToposRuntimeRouteScores = {
        training: number;
        inference: number;
        guard: number;
        exploration: number;
        context: number;
        vector: number[];
    };

    export type ToposRuntimeRoute = {
        kind: "spiraltorch.topos_runtime_route";
        contract_version: "spiraltorch.topos_runtime_route.v1";
        semantic_owner: "st-tensor::pure::topos";
        semantic_backend: "rust";
        execution_client: "wasm";
        mode: ToposRuntimeMode;
        mode_id: number;
        score: number;
        score_key: "training" | "inference" | "guard" | "exploration" | "context";
        learning_action: string;
        inference_action: string;
        scores: ToposRuntimeRouteScores;
        runtime_profile: ToposRuntimeProfile;
    };

    export type RuntimeDeviceRouteEvidence = {
        requested_backend: string;
        effective_backend?: string | null;
        runtime_ready?: boolean | null;
        requested_backend_runtime_ready?: boolean | null;
        effective_backend_runtime_ready?: boolean | null;
        available?: boolean | null;
        runtime_status?: string | null;
        requested_backend_runtime_status?: string | null;
        effective_backend_runtime_status?: string | null;
        status?: string | null;
        error?: string | null;
    };

    export type RuntimeDeviceRouteRequest = {
        reports?: RuntimeDeviceRouteEvidence[];
        requested_backends?: string[];
        required_available_backends?: string[];
        required_ready_backends?: string[];
    };

    export type RuntimeDeviceRouteProbeRequest = {
        probes: RuntimeDeviceProbe[];
        diagnostic_reports?: RuntimeDeviceRouteEvidence[];
        requested_backends?: string[];
        required_available_backends?: string[];
        required_ready_backends?: string[];
    };

    export type RuntimeDeviceReadiness = "ready" | "not_ready" | "unknown";

    export type RuntimeDeviceRouteRow = {
        requested_backend: string;
        effective_backend: string;
        probe_succeeded: boolean;
        native_readiness: RuntimeDeviceReadiness;
        native_ready: boolean | null;
        route_readiness: RuntimeDeviceReadiness;
        route_ready: boolean;
        fallback: boolean;
        route: "direct" | "surrogate" | "unavailable";
        route_status: "ready" | "surrogate_ready" | "not_ready" | "unknown" | "error";
        runtime_status: string;
        requested_backend_runtime_status: string | null;
        effective_backend_runtime_status: string | null;
        diagnostic: string | null;
    };

    export type RuntimeDeviceRouteSelection = {
        requested_backend: string;
        effective_backend: string;
        native_readiness: RuntimeDeviceReadiness;
        route_readiness: RuntimeDeviceReadiness;
        fallback: boolean;
        route: "direct" | "surrogate" | "unavailable";
        route_status: "ready" | "surrogate_ready" | "not_ready" | "unknown" | "error";
    };

    export type RuntimeDeviceRoute = {
        kind: "spiraltorch.runtime_device_route";
        contract_version: "spiraltorch.runtime_device_route.v5";
        semantic_owner: "st-core::backend::runtime_route";
        semantic_backend: "rust";
        execution_client?: string;
        evidence: RuntimeDeviceRouteEvidence[];
        requested_backends: string[];
        backends: string[];
        report_count: number;
        routes: RuntimeDeviceRouteRow[];
        successful_probe_backends: string[];
        available_backends: string[];
        native_ready_backends: string[];
        native_not_ready_backends: string[];
        native_readiness_unknown_backends: string[];
        ready_backends: string[];
        not_ready_backends: string[];
        route_not_ready_backends: string[];
        route_readiness_unknown_backends: string[];
        fallback_backends: string[];
        error_backends: string[];
        missing_report_backends: string[];
        status_by_backend: Record<string, string>;
        all_ready: boolean;
        has_errors: boolean;
        runtime_readiness: RuntimeDeviceReadiness;
        runtime_ready: boolean;
        runtime_ready_basis:
            | "required_ready_backends"
            | "required_available_backends"
            | "required_available_and_ready_backends"
            | "any_ready_backend";
        runtime_missing_ready_backends: string[];
        runtime_unknown_ready_backends: string[];
        selection_candidates: string[];
        selection_policy: "first_ready_candidate";
        selection: RuntimeDeviceRouteSelection | null;
        required_available_backends: string[];
        required_available_backends_missing: string[];
        required_available_backends_unknown: string[];
        required_available_backends_passed: boolean | null;
        required_ready_backends: string[];
        required_ready_backends_missing: string[];
        required_ready_backends_unknown: string[];
        required_ready_backends_passed: boolean | null;
        failures: string[];
        passed: boolean;
        request_sha256: string;
        output_sha256: string;
        committed: true;
    };

    export type RuntimeBackendKind = "wgpu" | "mps" | "cuda" | "hip" | "cpu";

    export type RuntimeDeviceCaps = {
        backend: RuntimeBackendKind;
        subgroup: boolean;
        lane_width: number;
        max_workgroup: number;
        shared_mem_per_workgroup: number | null;
    };

    export type RuntimeDeviceCapsOverrides = {
        lane_width?: number;
        subgroup?: boolean;
        max_workgroup?: number;
        shared_mem_per_workgroup?: number;
    };

    export type RuntimeMpsProbeReport = {
        feature_enabled: boolean;
        platform_supported: boolean;
        host_class: "non-mac-host" | "apple-silicon-mac" | "intel-mac";
        backend_wired: boolean;
        initialized: boolean;
        planner_surrogate_backend: RuntimeBackendKind;
        planner_caps: RuntimeDeviceCaps;
    };

    export type RuntimeDeviceProbeRequest = {
        requested_backend: RuntimeBackendKind;
        caps: RuntimeDeviceCaps;
        mps_probe?: RuntimeMpsProbeReport;
        requested_workgroup?: number;
        cols?: number;
        tile_hint?: number;
        compaction_hint?: number;
    };

    export type RuntimeDeviceProbeObservationRequest = {
        requested_backend: RuntimeBackendKind;
        caps_overrides?: RuntimeDeviceCapsOverrides;
        requested_workgroup?: number;
        cols?: number;
        tile_hint?: number;
        compaction_hint?: number;
    };

    export type RuntimeBackendState = {
        backend: RuntimeBackendKind;
        integration_compiled: boolean;
        feature_enabled: boolean;
        real_kernels_compiled: boolean;
        placeholder: boolean;
        kernel_status:
            | "feature_disabled"
            | "cpu"
            | "kernel_wired"
            | "placeholder"
            | "stub_without_hip_real";
        runtime_probe_attempted: boolean;
        runtime_initialized: boolean;
        runtime_status:
            | "feature_disabled"
            | "cpu"
            | "ready"
            | "initialization_failed"
            | "placeholder"
            | "stub_without_hip_real";
        runtime_ready: boolean;
        runtime_error?: string;
        recommendation: string;
    };

    export type RuntimeDeviceProbe = {
        kind: "spiraltorch.runtime_device_probe";
        contract_version: "spiraltorch.runtime_device_probe.v1";
        semantic_owner: "st-core::backend::runtime_probe";
        semantic_backend: "rust";
        execution_client?: string;
        request: RuntimeDeviceProbeRequest;
        requested_runtime: RuntimeBackendState;
        effective_runtime: RuntimeBackendState;
        aligned_workgroup: number | null;
        occupancy_score: number | null;
        preferred_tile: number | null;
        preferred_compaction_tile: number | null;
        route_evidence: RuntimeDeviceRouteEvidence;
        request_sha256: string;
        output_sha256: string;
        committed: true;
    };

    export type RuntimeExecutionComponent =
        | "dense_matmul"
        | "prepacked_matmul"
        | "layer_norm"
        | "attention"
        | "softmax"
        | "tensor_util";

    export type RuntimeTensorBackend =
        | "auto"
        | "cpu"
        | "faer"
        | "cpu_simd"
        | "naive"
        | "wgpu"
        | "hip";

    export type TensorExecutionRouteStatus =
        | "direct"
        | "auto_resolved"
        | "cpu_threshold"
        | "runtime_fallback"
        | "no_op";

    export type TensorExecutionKernelBackend =
        | "cpu"
        | "cpu_simd"
        | "naive"
        | "faer"
        | "wgpu_dense"
        | "hip";

    export type TensorExecutionReceipt = {
        kind: "spiraltorch.tensor_execution_receipt";
        contract_version: "spiraltorch.tensor_execution_receipt.v1";
        semantic_owner: "st-tensor::execution";
        component: RuntimeExecutionComponent;
        operation: string;
        workload: RuntimeComponentWorkload;
        requested_backend: RuntimeTensorBackend;
        selected_backend: RuntimeTensorBackend;
        executed_backend?: RuntimeTensorBackend;
        kernel_backend?: TensorExecutionKernelBackend;
        route_status: TensorExecutionRouteStatus;
        fallback?: {
            from: RuntimeTensorBackend;
            to: RuntimeTensorBackend;
            reason: "runtime_unavailable";
        };
        runtime_execution_plan_output_sha256?: string;
    };

    export type RuntimeComponentWorkload =
        | { component: "dense_matmul"; rows: number; inner: number; cols: number }
        | {
              component: "prepacked_matmul";
              rows: number;
              inner: number;
              cols: number;
              bias?: boolean;
          }
        | { component: "layer_norm"; rows: number; cols: number }
        | {
              component: "attention";
              contexts: number;
              sequence: number;
              head_dim: number;
              z_bias?: boolean;
              attn_bias?: boolean;
          }
        | { component: "softmax"; rows: number; cols: number }
        | {
              component: "tensor_util";
              operation:
                  | "scale"
                  | "add_row"
                  | "sum_axis0"
                  | "sum_axis0_scaled"
                  | "max_axis0"
                  | "max_axis0_backward";
              rows: number;
              cols: number;
          };

    export type RuntimeComponentCapabilityStatus =
        | "ready"
        | "unavailable"
        | "not_built"
        | "unsupported";

    export type RuntimeComponentReadyProof =
        | "static_host_contract"
        | "runtime_dispatch_sentinel";

    export type RuntimeComponentCapabilityEvidence = {
        workload: RuntimeComponentWorkload;
        backend: RuntimeTensorBackend;
        status: RuntimeComponentCapabilityStatus;
        ready_proof: RuntimeComponentReadyProof | null;
    };

    export type RuntimeComponentCapabilityObservationRequest = {
        runtime_probe: RuntimeDeviceProbe;
        policy: RuntimeTensorBackendPolicy;
        component_workloads: RuntimeComponentWorkload[];
    };

    export type RuntimeComponentCapabilityObservation = {
        kind: "spiraltorch.runtime_component_capability_observation";
        contract_version: "spiraltorch.runtime_component_capability_observation.v4";
        semantic_owner: "st-core::backend::execution_capability";
        semantic_backend: "rust";
        request: RuntimeComponentCapabilityObservationRequest;
        runtime_probe_output_sha256: string;
        capabilities: RuntimeComponentCapabilityEvidence[];
        request_sha256: string;
        output_sha256: string;
        committed: true;
    };

    export type RuntimeExecutionConfig = {
        accelerator_fallback: "allow" | "forbid";
        tensor_util_wgpu_min_values: number;
    };

    export type RuntimeComponentResolution = "concrete" | "deferred";

    export type RuntimeExecutionPlanRequestInput = {
        runtime_probe: RuntimeDeviceProbe;
        execution_config: RuntimeExecutionConfig;
        component_resolution?: RuntimeComponentResolution;
        component_workloads?: RuntimeComponentWorkload[];
        component_capability_observation?: RuntimeComponentCapabilityObservation | null;
        tensor_util_values?: number | null;
        required_native_components?: RuntimeExecutionComponent[];
    };

    export type RuntimeExecutionPlanRequest = {
        runtime_probe: RuntimeDeviceProbe;
        execution_config: RuntimeExecutionConfig;
        component_resolution: RuntimeComponentResolution;
        component_workloads: RuntimeComponentWorkload[];
        component_capability_observation: RuntimeComponentCapabilityObservation | null;
        tensor_util_values: number | null;
        required_native_components: RuntimeExecutionComponent[];
    };

    export type RuntimeTensorBackendPolicy = {
        dense_matmul: RuntimeTensorBackend;
        prepacked_matmul: RuntimeTensorBackend;
        layer_norm: RuntimeTensorBackend;
        attention: RuntimeTensorBackend;
        softmax: RuntimeTensorBackend;
        tensor_util: RuntimeTensorBackend;
    };

    export type RuntimeComponentRoute = {
        component: RuntimeExecutionComponent;
        requested_backend: RuntimeTensorBackend;
        selected_backend: RuntimeTensorBackend;
        route: "direct" | "automatic" | "conditional" | "cpu_threshold_fallback";
        workloads?: RuntimeComponentWorkload[];
        capability_state:
            | "static"
            | "ready"
            | "unobserved"
            | "unavailable"
            | "not_built"
            | "unsupported"
            | "not_applicable";
        native: boolean;
        fallback: boolean;
        values?: number;
        threshold?: number;
    };

    export type RuntimeExecutionPlan = {
        kind: "spiraltorch.runtime_execution_plan";
        contract_version: "spiraltorch.runtime_execution_plan.v8";
        semantic_owner: "st-core::backend::execution_plan";
        semantic_backend: "rust";
        execution_client?: string;
        request: RuntimeExecutionPlanRequest;
        requested_backend: RuntimeBackendKind;
        effective_backend: RuntimeBackendKind;
        runtime_probe_output_sha256: string;
        component_capability_observation_output_sha256: string | null;
        runtime_route: RuntimeDeviceRoute;
        runtime_route_output_sha256: string;
        policy: RuntimeTensorBackendPolicy;
        component_routes: RuntimeComponentRoute[];
        native_components: RuntimeExecutionComponent[];
        automatic_components: RuntimeExecutionComponent[];
        conditional_components: RuntimeExecutionComponent[];
        fallback_components: RuntimeExecutionComponent[];
        required_native_components_missing: RuntimeExecutionComponent[];
        all_components_native: boolean;
        runtime_ready: boolean;
        surrogate: boolean;
        execution_allowed: boolean;
        status: "ready" | "blocked";
        blockers: string[];
        request_sha256: string;
        output_sha256: string;
        committed: true;
    };

    /** Trainer optimizer controls validated by the Rust semantic core. */
    export type TrainerOptimizerConfig = {
        curvature: number;
        hyper_learning_rate: number;
        fallback_learning_rate: number;
        real_learning_rate?: number | null;
        grad_clip_max_norm?: number | null;
    };

    /** Versioned validation receipt shared by native and browser clients. */
    export type TrainerOptimizerConfigContract = {
        kind: "spiraltorch.trainer_optimizer_config";
        contract_version: "spiraltorch.trainer_optimizer_config.v1";
        semantic_owner: "st-core::runtime::trainer_optimizer";
        semantic_backend: "rust";
        execution_client: "wasm";
        validation_rule: string;
        realgrad_enabled: boolean;
        gradient_clip_enabled: boolean;
        config: Required<TrainerOptimizerConfig>;
    };

    export type ToposOptimizerStateCheckpoint = {
        gradient_bias_scale: number;
        gradient_bias_basis: [
            number,
            number,
            number,
            number,
            number,
            number,
            number,
            number,
            number,
            number,
        ];
        gradient_clip_scale: number;
        momentum_damping: number;
    };

    export type OpenCartesianToposCheckpoint = {
        curvature: number;
        tolerance: number;
        saturation: number;
        porosity: number;
        max_depth: number;
        max_volume: number;
        site_radius_min: number;
        site_radius_max: number;
        guard_density_min: number;
        guard_density_max: number;
        guard_mass_tolerance: number;
    };

    export type AmegaHypergradCheckpoint = {
        curvature: number;
        learning_rate: number;
        rows: number;
        cols: number;
        gradient: number[];
        topos: OpenCartesianToposCheckpoint;
        optimizer_state: ToposOptimizerStateCheckpoint;
        optimizer_momentum: number[];
    };

    export type AmegaRealgradCheckpoint = {
        learning_rate: number;
        rows: number;
        cols: number;
        gradient: number[];
        optimizer_state: ToposOptimizerStateCheckpoint;
        optimizer_momentum: number[];
    };

    export type ZSpaceRegionDescriptor = {
        spin_alignment: number;
        normalized_radius: number;
        curvature_radius: number;
        geodesic_radius: number;
        sheet_index: number;
        sheet_count: number;
        topological_sector: number;
    };

    export type SpectralLrAdapterState = {
        sheet_hint: number;
        smoothing: number;
        curvature_target: number;
        curvature_gain: number;
        spin_gain: number;
        energy_gain: number;
        sheet_gain: number;
        min_scale: number;
        max_scale: number;
        avg_curvature: number;
        avg_spin: number;
        avg_energy: number;
    };

    export type TrainerCurvatureSchedulerState = {
        min_curvature: number;
        max_curvature: number;
        target_pressure: number;
        tolerance: number;
        step: number;
        proportional_gain: number;
        smoothing: number;
        current: number;
        ema_pressure: number | null;
        ema_pressure2: number | null;
        stability_threshold: number;
        stability_boost: number;
        stable_steps: number;
        dither_strength: number;
        dither_period: number;
        dither_sign: number;
    };

    export type TrainerSoftLogicConfigState = {
        inertia: number;
        inertia_min: number;
        inertia_drift_k: number;
        inertia_z_k: number;
        drift_gain: number;
        psi_gain: number;
        loss_gain: number;
        floor: number;
        scale_gain: number;
        region_gain: number;
        region_factor_gain: number;
        energy_equalize_gain: number;
        mean_normalize_gain: number;
        energy_equalize_auto: number;
        mean_normalize_auto: number;
    };

    export type TrainerSoftLogicFeedbackState = {
        z_signal: number;
        scale_log_radius: number | null;
    };

    export type TrainerSoftLogicState = {
        config: TrainerSoftLogicConfigState;
        last_weights: [number, number, number];
        last_z: number;
        last_feedback: TrainerSoftLogicFeedbackState | null;
        last_inertia: number;
        last_region: ZSpaceRegionDescriptor | null;
        last_region_factor: number;
        last_region_scale: [number, number, number];
        equalize_state: number;
        mean_normalize_state: number;
        pending_events: string[];
        equalize_guard_on: boolean;
        equalize_clamp_on: boolean;
        normalize_on: boolean;
    };

    export type TrainerSpectralPolicyState = {
        smoothing: number;
        event_smoothing: number;
        turnover_smoothing: number;
        coherence_gain: number;
        curvature_gain: number;
        sheet_gain: number;
        spin_gain: number;
        radius_gain: number;
        energy_gain: number;
        phase_gain: number;
        stuck_phase_gain: number;
        max_phase_gain: number;
        stuck_turnover_threshold: number;
        dominant_turnover: number;
        last_dominant: number | null;
        last_label: ZSpaceCoherenceLabel | null;
        min_lr_scale: number;
        max_lr_scale: number;
        max_lr_step: number;
        min_band_scale: number;
        max_band_scale: number;
        band_state: [number, number, number];
        lr_state: number;
        applied_lr_scale: number;
        local_lr_state: [number, number, number];
    };

    export type TrainerPhaseTrackerState = {
        turnover_spike_threshold: number;
        loss_ema_alpha: number;
        loss_spike_ratio: number;
        drift_spike_threshold: number;
        last_label: ZSpaceCoherenceLabel | null;
        last_turnover: number | null;
        last_band: number | null;
        last_drift_abs: number | null;
        loss_ema: number | null;
        loss_spiking: boolean;
    };

    export type TrainerBackendCounters = {
        epochs_recorded: number;
        ops_total: number;
        fallbacks: number;
        backend_wgpu: number;
        backend_cuda: number;
        backend_hip: number;
        backend_cpu: number;
        backend_other: number;
        requested_wgpu_hits: number;
        requested_wgpu_runtime_fallbacks: number;
        requested_wgpu_component_hits: number;
        requested_wgpu_component_fallbacks: number;
    };

    export type TrainerOptimizerRuntimeState = {
        epoch: number;
        meta_learning_rate_scale: number;
        meta_optimizer_step: number | null;
        spectral_adapter: SpectralLrAdapterState;
        curvature_scheduler: TrainerCurvatureSchedulerState | null;
        spectral_policy: TrainerSpectralPolicyState | null;
        phase_tracker: TrainerPhaseTrackerState;
        softlogic: TrainerSoftLogicState;
        backend_counters: TrainerBackendCounters;
        last_accumulator_sync_buffers: number;
        last_accumulator_sync_values: number;
    };

    export type TrainerParameterOptimizerState = {
        name: string;
        rows: number;
        cols: number;
        value_fingerprint: string;
        euclidean_gradient: number[] | null;
        hypergrad: AmegaHypergradCheckpoint | null;
        realgrad: AmegaRealgradCheckpoint | null;
    };

    export type TrainerOptimizerResumeScope =
        "trainer_optimizer_and_builtin_update_policy;parameter_values_external_and_fingerprint_guarded;external_runtime_components_reported";

    export type TrainerExecutionTopology = {
        backend: "cpu" | "wgpu" | "mps" | "cuda" | "hip";
        subgroup: boolean;
        lane_width: number;
        max_workgroup: number;
        shared_mem_per_workgroup: number | null;
        accelerator_fallback: "allow" | "forbid";
        tensor_util_wgpu_min_values: number;
        training_device_enabled: boolean;
        training_rank: number;
        training_world_size: number;
        external_state_required: string[];
    };

    /** Rust-produced optimizer checkpoint. WASM validates but does not execute it. */
    export type TrainerOptimizerCheckpoint = {
        kind: "spiraltorch.trainer_optimizer_checkpoint";
        contract_version: "spiraltorch.trainer_optimizer_checkpoint.v1";
        semantic_owner: "st-core::runtime::trainer_optimizer";
        semantic_backend: "rust";
        resume_scope: TrainerOptimizerResumeScope;
        config: Required<TrainerOptimizerConfig>;
        topology: TrainerExecutionTopology;
        state: TrainerOptimizerRuntimeState;
        parameters: TrainerParameterOptimizerState[];
    };

    /** Browser-side receipt produced by the same Rust checkpoint validator. */
    export type TrainerOptimizerCheckpointValidation = {
        kind: "spiraltorch.trainer_optimizer_checkpoint";
        contract_version: "spiraltorch.trainer_optimizer_checkpoint.v1";
        semantic_owner: "st-core::runtime::trainer_optimizer";
        semantic_backend: "rust";
        execution_client: "wasm";
        resume_scope: TrainerOptimizerResumeScope;
        parameter_count: number;
        hypergrad_parameters: number;
        realgrad_parameters: number;
        euclidean_parameters: number;
        captures_inflight_accumulators: boolean;
        parameter_values_external: true;
        deterministic_resume_ready: boolean;
        external_state_required: string[];
    };

    export type TrainerPsiComponent =
        | "act_drift"
        | "attn_entropy"
        | "band_energy"
        | "grad_norm"
        | "loss"
        | "positive_curvature"
        | "update_ratio";

    export type TrainerExternalPsiComponentValue = {
        component: TrainerPsiComponent;
        value: number;
    };

    export type TrainerPsiMeterCheckpoint = {
        kind: "spiraltorch.psi_meter_checkpoint";
        contract_version: "spiraltorch.psi_meter_checkpoint.v1";
        semantic_owner: "st-core::telemetry::psi";
        semantic_backend: "rust";
        enabled: boolean;
        components: TrainerPsiComponent[];
        weights: TrainerExternalPsiComponentValue[];
        ema_alpha: number;
        sample_rate: number;
        thresholds: TrainerExternalPsiComponentValue[];
        ema: TrainerExternalPsiComponentValue[];
        step: number;
    };

    export type TrainerTimestampCheckpoint = {
        unix_seconds: number;
        subsec_nanos: number;
    };

    export type TrainerDesirePhaseCheckpoint =
        | "observation"
        | "injection"
        | "integration";

    export type TrainerDesireWeightsCheckpoint = {
        alpha: number;
        beta: number;
        gamma: number;
        lambda: number;
    };

    export type TrainerDesireTriggerCheckpoint = {
        report_tokens: number[];
        report_scores: number[];
        mean_penalty: number;
        mean_entropy: number;
        temperature: number;
        samples: number;
    };

    export type TrainerDesireEventCheckpoint = {
        timestamp: TrainerTimestampCheckpoint;
        phase: TrainerDesirePhaseCheckpoint;
        temperature: number;
        entropy: number;
        hypergrad_penalty: number;
        weights: TrainerDesireWeightsCheckpoint;
        trigger: TrainerDesireTriggerCheckpoint | null;
    };

    export type TrainerDesireQueueCheckpoint = {
        events: TrainerDesireEventCheckpoint[];
    };

    export type TrainerDesireRoundtableImpulseCheckpoint = {
        multipliers: [number, number, number];
        drift: number;
        timestamp: TrainerTimestampCheckpoint;
    };

    export type TrainerDesireRoundtablePendingSummaryCheckpoint = {
        steps: number;
        triggers: number;
        sum_entropy: number;
        sum_temperature: number;
        sum_alpha: number;
        sum_beta: number;
        sum_gamma: number;
        sum_lambda: number;
        sum_above: number;
        sum_here: number;
        sum_beneath: number;
        sum_drift: number;
        last_timestamp: TrainerTimestampCheckpoint;
    };

    export type TrainerDesireRoundtableCheckpoint = {
        blend: number;
        drift_gain: number;
        latest: TrainerDesireRoundtableImpulseCheckpoint | null;
        pending_summary: TrainerDesireRoundtablePendingSummaryCheckpoint | null;
    };

    /** Minimal evidence replayed through the canonical Rust coherence contracts. */
    export type TrainerCoherenceSignalCheckpoint = {
        dominant_channel: number | null;
        preserved_channels: number;
        z_bias: number;
        distribution_witness: ZSpaceCoherenceDistributionWitness;
        energy_ratio: number;
        raw_mean_coherence: number;
        classification_policy: ZSpaceCoherenceClassificationPolicy;
        repaired_non_finite_weights: number;
        repaired_negative_weights: number;
        pre_discard_repaired_non_finite: number;
        pre_discard_repaired_negative: number;
    };

    export type TrainerCoherenceBridgeCheckpoint = {
        subscribed: boolean;
        pending: TrainerCoherenceSignalCheckpoint | null;
        latest: TrainerCoherenceSignalCheckpoint | null;
    };

    /** Raw evidence validated by the canonical Rust GNN roundtable contract. */
    export type GnnRoundtableSignalObservation = {
        band_energy: {
            above: number;
            here: number;
            beneath: number;
            drift: number;
        };
        band_sizes: {
            above: number;
            here: number;
            beneath: number;
        };
        spectral: {
            sheet_index: number;
            sheet_confidence: number;
            curvature: number;
            spin: number;
            energy: number;
        };
    };

    export type TrainerGnnRoundtableSignalCheckpoint = {
        observation: GnnRoundtableSignalObservation;
        issued_at: TrainerTimestampCheckpoint;
    };

    export type TrainerGnnRoundtableBridgeCheckpoint = {
        history_limit: number;
        history: TrainerGnnRoundtableSignalCheckpoint[];
        latest: TrainerGnnRoundtableSignalCheckpoint | null;
        trainer_last: TrainerGnnRoundtableSignalCheckpoint | null;
    };

    /** Native topology uses canonical decimal strings to preserve the complete Rust u64 range. */
    export type TrainerAccumulatorSynchronizerCheckpoint = {
        kind: "spiraltorch.accumulator_synchronizer_checkpoint";
        contract_version: "spiraltorch.accumulator_synchronizer_checkpoint.v2";
        semantic_owner: "st-core::distributed::AccumulatorSynchronizer";
        semantic_backend: "rust";
        provider: string;
        rank: string;
        world_size: string;
        state: Record<string, unknown> | null;
    };

    /** Rust-produced state for trainer components outside optimizer ownership. */
    export type TrainerExternalStateCheckpoint = {
        kind: "spiraltorch.trainer_external_state_checkpoint";
        contract_version: "spiraltorch.trainer_external_state_checkpoint.v5";
        semantic_owner: "st-core::runtime::trainer_external";
        semantic_backend: "rust";
        required_components: string[];
        desire_trainer: TrainerDesireQueueCheckpoint | null;
        desire_roundtable: TrainerDesireRoundtableCheckpoint | null;
        coherence_bridge: TrainerCoherenceBridgeCheckpoint | null;
        gnn_roundtable_bridge: TrainerGnnRoundtableBridgeCheckpoint | null;
        psi_meter: TrainerPsiMeterCheckpoint | null;
        accumulator_synchronizer: TrainerAccumulatorSynchronizerCheckpoint | null;
        unresolved_components: string[];
    };

    /** Browser preflight receipt; concrete native resources are never reattached here. */
    export type TrainerExternalStateCheckpointValidation = {
        kind: "spiraltorch.trainer_external_state_checkpoint";
        contract_version: "spiraltorch.trainer_external_state_checkpoint.v5";
        semantic_owner: "st-core::runtime::trainer_external";
        semantic_backend: "rust";
        execution_client: "wasm";
        required_components: string[];
        captured_components: string[];
        unresolved_components: string[];
        reattach_required_components: string[];
        reattached_components: string[];
        payload_complete: boolean;
        deterministic_resume_ready: boolean;
    };

    export type TrainerRuntimeCheckpointResumeScope =
        "module_trainer_optimizer_and_supported_external_runtime_state;parameter_values_external_and_fingerprint_guarded;concrete_resources_reattached_before_commit";

    /** Integrity-bound Rust envelope for optimizer and supported external state. */
    export type TrainerRuntimeCheckpointBundle = {
        kind: "spiraltorch.trainer_runtime_checkpoint_bundle";
        contract_version: "spiraltorch.trainer_runtime_checkpoint_bundle.v2";
        semantic_owner: "st-core::runtime::trainer_checkpoint";
        semantic_backend: "rust";
        resume_scope: TrainerRuntimeCheckpointResumeScope;
        optimizer_sha256: string;
        external_sha256: string;
        optimizer: TrainerOptimizerCheckpoint;
        external: TrainerExternalStateCheckpoint;
    };

    /** Browser preflight receipt; native restore and resource attachment happen elsewhere. */
    export type TrainerRuntimeCheckpointValidation = {
        kind: "spiraltorch.trainer_runtime_checkpoint_bundle";
        contract_version: "spiraltorch.trainer_runtime_checkpoint_bundle.v2";
        semantic_owner: "st-core::runtime::trainer_checkpoint";
        semantic_backend: "rust";
        execution_client: "wasm";
        resume_scope: TrainerRuntimeCheckpointResumeScope;
        optimizer_sha256: string;
        external_sha256: string;
        parameter_count: number;
        captures_inflight_accumulators: boolean;
        parameter_values_external: true;
        required_components: string[];
        captured_components: string[];
        unresolved_components: string[];
        reattach_required_components: string[];
        reattached_components: string[];
        payload_complete: boolean;
        deterministic_resume_ready: boolean;
    };

    export type RankPlanRequest = {
        kind: "topk" | "top_k" | "midk" | "mid_k" | "bottomk" | "bottom_k";
        rows: number;
        cols: number;
        k: number;
        backend?: "auto" | "wgpu" | "webgpu" | "mps" | "cuda" | "hip" | "rocm" | "cpu";
        lane_width?: number;
        subgroup?: boolean;
        max_workgroup?: number;
        shared_mem_per_workgroup?: number;
        strict_accelerator?: boolean;
        tensor_util_wgpu_min_values?: number;
        runtime_execution_plan?: RuntimeExecutionPlan;
    };

    export type RankPlanLatencyWindow = {
        target: number;
        lower: number;
        upper: number;
        min_lane: number;
        max_lane: number;
        slack: number;
        stride: number;
    };

    export type RankPlanContract = {
        kind: "spiraltorch.rank_plan";
        contract_version: "spiraltorch.rank_plan.v2";
        runtime_execution_plan_output_sha256?: string;
        semantic_owner: "st-core::ops::rank_entry";
        semantic_backend: "rust";
        execution_client: "wasm";
        requested_backend: "wgpu" | "mps" | "cuda" | "hip" | "cpu";
        effective_backend: "wgpu" | "mps" | "cuda" | "hip" | "cpu";
        rank_kind: "topk" | "midk" | "bottomk";
        rows: number;
        cols: number;
        k: number;
        input_elements: number;
        output_elements: number;
        device_caps: {
            backend: "wgpu" | "mps" | "cuda" | "hip" | "cpu";
            subgroup: boolean;
            lane_width: number;
            max_workgroup: number;
            shared_mem_per_workgroup: number | null;
        };
        choice: {
            use_two_stage: boolean;
            workgroup: number;
            lanes: number;
            channel_stride: number;
            merge_kind: number;
            merge_detail: number;
            tile: number;
            compaction_tile: number;
            subgroup: boolean;
            fft_tile: number;
            fft_radix: number;
            fft_segments: number;
            latency_window: RankPlanLatencyWindow | null;
        };
        execution: {
            accelerator_fallback: "allow" | "forbid";
            tensor_util_wgpu_min_values: number;
        };
    };

    export type RankAdaptationRequest = {
        rank_plan: RankPlanRequest;
        scripts: string[];
        policy?: "ucb" | "upper_confidence_bound" | "ts" | "thompson_sampling";
        /** Nonnegative JavaScript-safe integer. */
        seed?: number;
    };

    export type RankAdaptationBanditArm = {
        choice: string;
        posterior_mean: number;
        predictive_stddev: number;
        decision_score: number;
        selection_attempts: number;
        observations: number;
        quarantined: boolean;
        hinted: boolean;
    };

    export type RankAdaptationBanditDecision = {
        mode: string;
        chosen: string;
        decision_index: number;
        posterior_estimator: string;
        posterior_regularization: number;
        exploration_scale: number;
        forced_exploration: boolean;
        sampling_applied: boolean;
        rng_algorithm: string | null;
        /** Exact decimal u64 text; never rounded to a JavaScript number. */
        rng_stream_seed: string | null;
        arms: RankAdaptationBanditArm[];
    };

    export type RankAdaptationSelectionReceipt = {
        kind: "spiraltorch.rank_adaptation";
        contract_version: "spiraltorch.rank_adaptation.v1";
        semantic_owner: "st-core::runtime::rank_adaptation";
        semantic_backend: "rust";
        execution_client: "wasm";
        policy: "upper_confidence_bound" | "thompson_sampling";
        selection_id: number;
        candidate_index: number;
        spiralk_source_sha256: string;
        execution_signature: string;
        plan: RankPlanContract;
        decision: RankAdaptationBanditDecision;
    };

    export type RankAdaptationObservationReceipt = {
        kind: "spiraltorch.rank_adaptation";
        contract_version: "spiraltorch.rank_adaptation.v1";
        semantic_owner: "st-core::runtime::rank_adaptation";
        semantic_backend: "rust";
        execution_client: "wasm";
        selection_id: number;
        candidate_index: number;
        elapsed_ms: number;
        correctness_passed: boolean;
        credited: boolean;
        candidate_quarantined: boolean;
        reward: number | null;
        reward_formula: "1 / (1 + elapsed_ms)";
        observation_counts: Record<string, Record<string, number>>;
        quarantined_choices: Record<string, string[]>;
    };

    export type RankAdaptationAbandonmentReceipt = {
        kind: "spiraltorch.rank_adaptation";
        contract_version: "spiraltorch.rank_adaptation.v1";
        semantic_owner: "st-core::runtime::rank_adaptation";
        semantic_backend: "rust";
        execution_client: "wasm";
        selection_id: number;
        candidate_index: number;
        credited: false;
        observation_counts: Record<string, Record<string, number>>;
        quarantined_choices: Record<string, string[]>;
    };

    export type RankAdaptationSessionSnapshot = {
        kind: "spiraltorch.rank_adaptation";
        contract_version: "spiraltorch.rank_adaptation.v1";
        semantic_owner: "st-core::runtime::rank_adaptation";
        semantic_backend: "rust";
        execution_client: "wasm";
        policy: "upper_confidence_bound" | "thompson_sampling";
        seed: number;
        bandit_context: [number];
        reward_formula: "1 / (1 + elapsed_ms)";
        candidates: Array<{
            index: number;
            spiralk_source_sha256: string;
            execution_signature: string;
            plan: RankPlanContract;
        }>;
        choice_domains: Record<string, string[]>;
        observation_counts: Record<string, Record<string, number>>;
        quarantined_choices: Record<string, string[]>;
        pending_selection_id: number | null;
    };

    /**
     * Rust-owned SpiralK candidate planner plus Black Cat feedback state.
     * WGPU comparisons require strict_accelerator; declared_native signatures
     * validate static geometry, not device readiness. The caller must execute
     * without fallback and validate output before crediting an observation.
     */
    export class RankAdaptationSession {
        constructor(request: RankAdaptationRequest);
        free(): void;
        choose(): RankAdaptationSelectionReceipt;
        observe(
            selection_id: number,
            elapsed_ms: number,
            correctness_passed: boolean,
        ): RankAdaptationObservationReceipt;
        abandon(selection_id: number): RankAdaptationAbandonmentReceipt;
        snapshot(): RankAdaptationSessionSnapshot;
        pendingSelectionId(): number | undefined;
    }

    export type RouteSelectionProfile =
        | "balanced"
        | "quality"
        | "grounded"
        | "efficiency"
        | "latency";

    export type ToposRoutePolicyProfile = RouteSelectionProfile;

    export type ApiLlmRoutePolicyRowInput = {
        label: string;
        /** Positive observations make a route active; omitted or zero rows cannot win. */
        count?: number;
        runtime_ready_rate?: number | null;
        completion_rate?: number | null;
        incomplete_rate?: number | null;
        empty_text_rate?: number | null;
        refusal_rate?: number | null;
        total_tokens?: number | null;
        latency_ms_mean?: number | null;
        confidence_mean?: number | null;
        text_quality_score?: number | null;
        stability_mean?: number | null;
        frac_mean?: number | null;
        wasm_loss_mean?: number | null;
        wasm_stability_hint_mean?: number | null;
        wasm_webgpu_device_ready_rate?: number | null;
        topos_context_observed_rate?: number | null;
        topos_closure_pressure_mean?: number | null;
        topos_openness_mean?: number | null;
        topos_training_gradient_bias_scale_mean?: number | null;
        topos_optimizer_effective_gradient_bias_scale_mean?: number | null;
        topos_training_clip_scale_mean?: number | null;
        topos_training_plan_rate_scale_mean?: number | null;
        topos_optimizer_rate_scale_mean?: number | null;
        topos_optimizer_raw_rate_scale_mean?: number | null;
        topos_inference_context_weight_mean?: number | null;
        topos_inference_plan_context_weight_mean?: number | null;
        topos_inference_plan_temperature_mean?: number | null;
        topos_runtime_control_energy_mean?: number | null;
        topos_runtime_closure_risk_mean?: number | null;
        topos_runtime_exploration_budget_mean?: number | null;
        topos_runtime_route_score_mean?: number | null;
        topos_runtime_route_guard_score_mean?: number | null;
        topos_runtime_route_exploration_score_mean?: number | null;
        topos_runtime_route_context_score_mean?: number | null;
        /** Compatibility/output field. Rust ignores client-provided values. */
        quality_score?: number;
        /** Compatibility/output field. Rust ignores client-provided values. */
        latency_cost?: number;
        /** Compatibility/output field. Rust ignores client-provided values. */
        token_cost?: number;
        /** Compatibility/output field. Rust ignores client-provided values. */
        health_penalty?: number;
        /** Compatibility/output field. Rust ignores client-provided values. */
        efficiency_score?: number;
        /** Compatibility/output field. Rust ignores client-provided values. */
        route_score?: number;
        /** Compatibility/output field. Rust ignores client-provided values. */
        selection_scores?: Partial<Record<RouteSelectionProfile, number>>;
        /** Compatibility/output field. Rust ignores client-provided values. */
        selection_evidence?: Partial<
            Record<RouteSelectionProfile, ApiLlmRoutePolicyScoreEvidence>
        >;
    };

    export type ApiLlmRoutePolicyScoreEvidence = {
        profile: RouteSelectionProfile;
        formula_version: "spiraltorch.api_llm_route_policy.score.v1";
        raw_score: number;
        score: number;
        evidence_coverage: number;
        sample_count: number;
        sample_confidence: number;
        effective_confidence: number;
        observed_metrics: string[];
        partial_metrics: string[];
        missing_metrics: string[];
        metric_coverage: Record<string, number>;
    };

    export type ApiLlmRoutePolicyRow = ApiLlmRoutePolicyRowInput & {
        quality_score: number;
        latency_cost: number;
        token_cost: number;
        health_penalty: number;
        efficiency_score: number;
        route_score: number;
        selection_scores: Record<RouteSelectionProfile, number>;
        selection_evidence: Record<
            RouteSelectionProfile,
            ApiLlmRoutePolicyScoreEvidence
        >;
    };

    export type ApiLlmRoutePolicyEvaluationRequest = {
        rows: ApiLlmRoutePolicyRowInput[];
        near_best_tolerance?: number;
    };

    export type ApiLlmRoutePolicyWinner = {
        label: string | null;
        score: number;
        route_score: number;
        quality_score: number;
        text_quality_score: number | null;
        efficiency_score: number;
        latency_ms_mean: number | null;
        total_tokens: number | null;
        completion_rate: number | null;
        wasm_loss_mean: number | null;
        wasm_webgpu_device_ready_rate: number | null;
        score_evidence: ApiLlmRoutePolicyScoreEvidence | null;
    };

    export type ApiLlmRoutePolicyEvaluation = {
        kind: "spiraltorch.api_llm_route_policy";
        contract_version: "spiraltorch.api_llm_route_policy.v1";
        semantic_owner: "st-core::runtime::api_llm_route_policy";
        semantic_backend: "rust";
        execution_client: "wasm";
        row_count: number;
        active_row_count: number;
        inactive_row_count: number;
        near_best_tolerance: number;
        score_formula_version: "spiraltorch.api_llm_route_policy.score.v1";
        score_formula: string;
        score_prior_mean: number;
        score_prior_strength: number;
        rows: ApiLlmRoutePolicyRow[];
        ranked_labels: string[];
        near_best: Array<{
            label: string;
            route_score: number;
            route_score_delta: number;
        }>;
        profiles: Record<RouteSelectionProfile, ApiLlmRoutePolicyWinner>;
        winners: Record<string, string | null>;
    };

    export type ToposRoutePolicyScoreEvidence = {
        profile: ToposRoutePolicyProfile;
        formula_version: "spiraltorch.topos_route_policy.score.v2";
        raw_score: number;
        score: number;
        evidence_coverage: number;
        sample_count: number;
        sample_confidence: number;
        observed_metrics: string[];
        missing_metrics: string[];
    };

    export type ToposRoutePolicyRow = {
        label: string;
        /** Positive observations make a route active; omitted or zero rows are not rewarded. */
        count?: number;
        trace_route_score?: number | null;
        trace_quality_score?: number | null;
        trace_efficiency_score?: number | null;
        trace_text_quality_score?: number | null;
        response_text_quality_score?: number | null;
        response_prompt_coverage?: number | null;
        response_completion_rate?: number | null;
        response_incomplete_rate?: number | null;
        response_confidence?: number | null;
        latency_ms_mean?: number | null;
        total_tokens?: number | null;
        adapter_runtime_route_score?: number | null;
        adapter_guard_score?: number | null;
        adapter_exploration_score?: number | null;
        adapter_context_score?: number | null;
        closure_pressure?: number | null;
        openness?: number | null;
        context_weight?: number | null;
        request_temperature?: number | null;
        mode?: string | null;
        /** Compatibility/output field. Rust ignores client-provided values. */
        selection_scores?: Partial<Record<ToposRoutePolicyProfile, number>>;
        /** Compatibility/output field. Rust ignores client-provided values. */
        selection_evidence?: Partial<
            Record<ToposRoutePolicyProfile, ToposRoutePolicyScoreEvidence>
        >;
    };

    export type ToposRoutePolicyWinner = {
        label: string | null;
        score: number;
        trace_route_score: number;
        trace_quality_score: number;
        trace_efficiency_score: number;
        response_text_quality_score: number;
        response_prompt_coverage: number;
        response_completion_rate: number;
        latency_ms_mean: number | null;
        total_tokens: number | null;
        adapter_runtime_route_score: number;
        adapter_guard_score: number;
        adapter_context_score: number;
        closure_pressure: number | null;
        openness: number | null;
        context_weight: number | null;
        score_evidence: ToposRoutePolicyScoreEvidence | null;
    };

    export type ToposRoutePolicyEvaluationRequest = {
        rows: ToposRoutePolicyRow[];
    };

    export type ToposRoutePolicyEvaluation = {
        kind: "spiraltorch.topos_route_policy";
        contract_version: "spiraltorch.topos_route_policy.v2";
        semantic_owner: "st-core::runtime::topos_route_policy";
        semantic_backend: "rust";
        execution_client: "wasm";
        row_count: number;
        active_row_count: number;
        score_formula_version: "spiraltorch.topos_route_policy.score.v2";
        score_formula: string;
        score_prior_mean: number;
        score_prior_strength: number;
        rows: ToposRoutePolicyRow[];
        profiles: Record<ToposRoutePolicyProfile, ToposRoutePolicyWinner>;
    };

    export type ToposRouteRewardsRequest = {
        rows: ToposRoutePolicyRow[];
        profile?: ToposRoutePolicyProfile;
    };

    export type ToposRouteReward = {
        index: number;
        source_index: number;
        label: string;
        profile: ToposRoutePolicyProfile;
        reward: number;
        count: number;
        trace_route_score: number;
        response_text_quality_score: number;
        response_completion_rate: number;
        response_incomplete_rate: number;
        adapter_runtime_route_score: number;
        score_evidence: ToposRoutePolicyScoreEvidence;
        source_row: ToposRoutePolicyRow;
    };

    export type ToposRouteRewards = {
        kind: "spiraltorch.topos_route_rewards";
        contract_version: "spiraltorch.topos_route_policy.v2";
        semantic_owner: "st-core::runtime::topos_route_policy";
        semantic_backend: "rust";
        execution_client: "wasm";
        profile: ToposRoutePolicyProfile;
        input_row_count: number;
        active_row_count: number;
        inactive_row_count: number;
        reward_count: number;
        score_formula_version: "spiraltorch.topos_route_policy.score.v2";
        score_formula: string;
        score_prior_mean: number;
        score_prior_strength: number;
        rewards: ToposRouteReward[];
    };

    export type ToposRoutePolicyResolveRequest = {
        rewards: ToposRouteReward[];
        selected_label?: string | null;
        selected_index?: number;
    };

    export type ToposRoutePolicyResolution = {
        kind: "spiraltorch.topos_route_policy_resolution";
        contract_version: "spiraltorch.topos_route_policy.v2";
        semantic_owner: "st-core::runtime::topos_route_policy";
        semantic_backend: "rust";
        execution_client: "wasm";
        score_formula_version: "spiraltorch.topos_route_policy.score.v2";
        resolution: "label" | "index" | "none";
        selected_position: number | null;
        selected_label: string | null;
        selected_reward: number | null;
        route_reward: ToposRouteReward | null;
    };

    export type ToposControlSignalInput = {
        curvature?: number;
        tolerance?: number;
        saturation?: number;
        porosity?: number;
        max_depth?: number;
        max_volume?: number;
        observed_depth?: number;
        visited_volume?: number;
    };

    export type ToposTrainingHints = {
        learning_rate_scale: number;
        regularization_scale: number;
        step_damping: number;
        gradient_bias_scale: number;
        clip_scale: number;
        momentum_damping: number;
        vector: number[];
    };

    export type ToposTrainingPlan = ToposTrainingHints & {
        gain: number;
        raw_rate_scale: number;
        rate_scale: number;
        effective_gradient_bias_scale: number;
        effective_gradient_clip_scale: number;
        effective_momentum_damping: number;
    };

    export type ToposInferenceHints = {
        temperature_scale: number;
        top_p_scale: number;
        sampling_focus: number;
        frequency_penalty_bias: number;
        presence_penalty_bias: number;
        context_weight: number;
        vector: number[];
    };

    export type ToposInferencePlan = {
        gain: number;
        temperature: number;
        top_p: number;
        frequency_penalty: number;
        presence_penalty: number;
        context_weight: number;
        temperature_scale: number;
        top_p_scale: number;
        sampling_focus: number;
        vector: number[];
    };

    export type ToposControlSignal = Required<ToposControlSignalInput> & {
        kind: "spiraltorch.topos_control_signal";
        contract_version: "spiraltorch.topos_control_signal.v2";
        semantic_owner: "st-tensor::pure::topos";
        semantic_backend: "rust";
        execution_client: "wasm";
        remaining_volume: number;
        depth_pressure: number;
        volume_pressure: number;
        closure_pressure: number;
        openness: number;
        guard_strength: number;
        stability_hint: number;
        exploration_hint: number;
        learning_rate_scale: number;
        temperature_scale: number;
        regularization_scale: number;
        step_damping: number;
        sampling_focus: number;
        runtime_hints: number[];
        gradient: number[];
        training_hints: ToposTrainingHints;
        training_plan: ToposTrainingPlan;
        inference_hints: ToposInferenceHints;
        inference_plan: ToposInferencePlan;
        runtime_profile: ToposRuntimeProfile;
        runtime_route: ToposRuntimeRoute;
    };

    export type ToposInferencePlanOptions = {
        gain?: number;
        base_temperature?: number;
        base_top_p?: number;
        min_temperature?: number;
        max_temperature?: number;
        min_top_p?: number;
        max_top_p?: number;
        base_frequency_penalty?: number;
        base_presence_penalty?: number;
    };

    export type ToposControlPlanOptions = {
        training_gain?: number;
        inference?: ToposInferencePlanOptions;
    };

    export type ToposOptimizerSnapshotRequest = {
        signal: ToposControlSignalInput;
        sequence: number;
        hyper_learning_rate: number;
        real_learning_rate: number;
        options?: ToposControlPlanOptions;
        training_hints?: Partial<ToposTrainingHints>;
        inference_hints?: Partial<ToposInferenceHints>;
    };

    export type ToposOptimizerApplication = {
        scope: "learning_rate_and_gradient_state";
        control_path: "control.training_plan";
        input_hyper_learning_rate: number;
        input_real_learning_rate: number;
        rate_scale: number;
        hyper_learning_rate: number;
        real_learning_rate: number;
        gradient_bias_rule: "g_biased[i]=g[i]+rms(g)*bias_scale*basis[i%10]";
        gradient_bias_normalization: "raw_gradient_rms";
        effective_gradient_bias_scale: number;
        gradient_bias_basis_dim: 10;
        gradient_bias_basis: number[];
        gradient_clip_rule: "g_clipped[i]=clamp(g_biased[i],-rms(g_biased)/(1-clip_scale),rms(g_biased)/(1-clip_scale))";
        gradient_clip_normalization: "biased_gradient_rms";
        effective_gradient_clip_scale: number;
        momentum_rule: "m_t=damping*m_(t-1)+(1-damping)*g_clipped";
        effective_momentum_damping: number;
    };

    export type ToposOptimizerSnapshot = {
        kind: "spiraltorch.topos_optimizer_snapshot";
        contract_version: "spiraltorch.topos_optimizer_snapshot.v3";
        semantic_owner: "st-tensor::pure::topos";
        semantic_backend: "rust";
        execution_client: "wasm";
        sequence: number;
        control: Omit<ToposControlSignal, "execution_client">;
        optimizer_application: ToposOptimizerApplication;
    };

    export type ToposZSpaceProjection = {
        kind: "spiraltorch.topos_zspace_projection";
        contract_version: "spiraltorch.topos_zspace_projection.v2";
        semantic_owner: "st-tensor::pure::topos";
        semantic_backend: "rust";
        execution_client: "wasm";
        gradient_basis: "spiraltorch.topos.control_signal.axes.v1";
        gradient_formula: "gradient=resize([openness,guard_strength,stability_hint,exploration_hint,depth_pressure,volume_pressure],gradient_dim,0)";
        gradient_channels: [
            "openness",
            "guard_strength",
            "stability_hint",
            "exploration_hint",
            "depth_pressure",
            "volume_pressure",
        ];
        gradient_dim: number;
        base_gradient_dim: 6;
        speed: number;
        memory: number;
        stability: number;
        drs: number;
        frac: number;
        gradient: number[];
        vector: number[];
    };

    export type ZSpaceFusionStrategy =
        | "mean"
        | "last"
        | "max"
        | "min"
        | "median"
        | "sum";

    export type ZSpaceGradientAlignment = "strict" | "pad_zero";

    export type ZSpaceTelemetrySummary = {
        count: number;
        l1: number;
        l2: number;
        linf: number;
        mean: number;
        variance: number;
        energy: number;
        amplitude: number;
        positive: number;
        negative: number;
        balance: number;
        focus: number;
    };

    export type ZSpaceTelemetrySourceAudit = {
        index: number;
        flattened_count: number;
        ignored_value_count: number;
        conflict_count: number;
    };

    export type ZSpaceTelemetryFusion = {
        kind: "spiraltorch.zspace_telemetry_fusion";
        contract_version: "spiraltorch.zspace_telemetry_fusion.v1";
        semantic_owner: "st-core::telemetry::zspace_fusion";
        semantic_backend: "rust";
        execution_client: "wasm";
        payload: Record<string, number>;
        summary: ZSpaceTelemetrySummary;
        input_count: number;
        active_input_count: number;
        ignored_value_count: number;
        conflict_count: number;
        sources: ZSpaceTelemetrySourceAudit[];
    };

    export type ZSpacePartialInput = {
        metrics: Record<string, number | number[]>;
        weight?: number;
        origin?: string | null;
        gradient_basis?: string | null;
        telemetry?: Record<string, unknown> | null;
    };

    export type ZSpaceMetricGradientProjectionRequest = {
        metrics: Record<string, number>;
        dimension: number;
    };

    export type ZSpaceMetricGradientProjection = {
        kind: "spiraltorch.zspace_metric_gradient_projection";
        contract_version: "spiraltorch.zspace_metric_gradient_projection.v1";
        semantic_owner: "st-core::telemetry::zspace_fusion";
        semantic_backend: "rust";
        execution_client: "wasm";
        basis: "spiraltorch.zspace.canonical_metric_cycle.v1";
        formula: "g_i=m_(i mod 5),m=[speed,memory,stability,frac,drs]";
        dimension: number;
        base_dimension: 5;
        source_metrics: Record<string, number>;
        coordinate_channels: Array<"speed" | "memory" | "stability" | "frac" | "drs">;
        gradient: number[];
    };

    export type ZSpacePartialFusionRequest = {
        partials: Array<ZSpacePartialInput | null>;
        weights?: number[] | null;
        strategy?: ZSpaceFusionStrategy;
        gradient_alignment?: ZSpaceGradientAlignment;
        metric_gradient_dimension?: number | null;
        telemetry?: Array<Record<string, unknown>>;
    };

    export type ZSpacePartialSourceAudit = {
        index: number;
        origin: string | null;
        weight: number | null;
        status: "active" | "suppressed" | "null";
        metric_count: number;
        gradient_present: boolean;
        gradient_dim: number;
        gradient_basis?: string;
        gradient_replaced_by_metric_projection: boolean;
        gradient_padded: boolean;
        telemetry_entry_count: number;
    };

    export type ZSpacePartialFusion = {
        kind: "spiraltorch.zspace_partial_fusion";
        contract_version: "spiraltorch.zspace_partial_fusion.v3";
        semantic_owner: "st-core::telemetry::zspace_fusion";
        semantic_backend: "rust";
        execution_client: "wasm";
        strategy: ZSpaceFusionStrategy;
        gradient_alignment: ZSpaceGradientAlignment;
        gradient_source: "none" | "explicit" | "canonical_metrics";
        gradient_formula?: string;
        metrics: Record<string, number>;
        gradient?: number[];
        gradient_basis?: string;
        telemetry: ZSpaceTelemetryFusion;
        input_count: number;
        active_count: number;
        suppressed_count: number;
        null_count: number;
        gradient_input_count: number;
        gradient_dim: number;
        metric_gradient_projection_applied: boolean;
        gradient_replaced_source_count: number;
        gradient_padding_applied: boolean;
        gradient_padded_source_count: number;
        sources: ZSpacePartialSourceAudit[];
    };

    export type ZSpaceCoherenceDiagnosticsInput = {
        mean_coherence: number;
        coherence_entropy: number;
        energy_ratio: number;
        z_bias: number;
        fractional_order: number;
        normalized_weights?: number[];
        preserved_channels?: number | null;
        discarded_channels?: number | null;
        dominant_channel?: number | null;
    };

    export type ZSpaceCoherenceDistributionWitness = {
        kind: "spiraltorch.zspace_coherence_distribution_witness";
        contract_version: "spiraltorch.zspace_coherence_distribution_witness.v1";
        semantic_owner: "st-core::inference::zspace_coherence";
        semantic_backend: "rust";
        witness_formula: string;
        normalized_weights: number[];
    };

    export type ZSpaceCoherenceDistributionSummary = {
        channels: number;
        weight_mass: number;
        weight_entropy: number;
        normalized_entropy: number;
        concentration: number;
        effective_channels: number;
    };

    export type ZSpaceCoherenceContourInput = {
        coherence_strength: number;
        prosody_index: number;
        articulation_bias: number;
        timbre_spread?: number | null;
    };

    export type ChoiceOrbitRequest = {
        rows: number[][];
        orders?: number[][] | null;
        input?: "weights" | "logits";
        logits?: never;
        target?: never;
        alignment?: never;
        consistency?: never;
    };

    export type ChoiceOrbitReadout = {
        contract_version: "spiraltorch.choice_orbit.v1";
        semantic_owner: "st-core::inference::choice_orbit";
        input: "weights" | "logits";
        orders: number[][];
        balanced: boolean;
        probabilities: number[];
        selected: number | null;
        margin: number;
        arithmetic: number[];
        arithmetic_selected: number | null;
        point_mass_votes: number[] | null;
        orientation: {
            forward_selected: number | null;
            reverse_selected: number | null;
            stable_selected: number | null;
            within: number;
            between: number;
        } | null;
        dispersion: number;
        logit_gradient: number[][] | null;
        coherence: Omit<ZSpaceCoherenceProjection, "execution_client" | "partial"> & {
            partial: Partial<Record<string, number>>;
        };
    };

    export type ChoiceOrbitPenaltyRequest = {
        logits: number[][];
        rows?: never;
        input?: never;
        orders?: number[][] | null;
        target: number;
        consistency: number;
        alignment: number;
    };

    export type ChoiceOrbitPenalty = {
        contract_version: "spiraltorch.choice_orbit_penalty.v1";
        semantic_owner: "st-core::inference::choice_orbit";
        dispersion: number;
        target_hellinger: number;
        penalty: number;
        logit_gradient: number[][];
    };

    export type ZSpaceCoherenceProjectionConfig = {
        speed_gain?: number;
        stability_gain?: number;
        frac_gain?: number;
        drs_gain?: number;
    };

    export type ZSpaceCoherenceProjectionRequest = {
        diagnostics: ZSpaceCoherenceDiagnosticsInput;
        coherence?: number[];
        contour?: ZSpaceCoherenceContourInput | null;
        config?: ZSpaceCoherenceProjectionConfig;
        classification_policy?: ZSpaceCoherenceClassificationPolicy;
    };

    export type ZSpaceCoherenceProjectionDerived = {
        channels: number;
        distribution_source: "normalized_weights" | "diagnostic_entropy";
        weight_mass: number;
        weight_entropy: number;
        normalized_entropy: number;
        concentration: number;
        effective_channels: number;
        response_peak: number;
        response_mean: number;
    };

    export type ZSpaceCoherenceLabel =
        | "background"
        | "symmetric_pulse"
        | "cascade_imbalance"
        | "diffuse_drift";

    export type ZSpaceCoherenceClassificationPolicy = {
        background_energy_ratio_max: number;
        cascade_energy_ratio_min: number;
    };

    export type ZSpaceCoherenceClassification = {
        kind: "spiraltorch.zspace_coherence_classification";
        contract_version: "spiraltorch.zspace_coherence_classification.v1";
        semantic_owner: "st-core::inference::zspace_coherence";
        semantic_backend: "rust";
        classification_formula: string;
        label: ZSpaceCoherenceLabel;
        reason: string;
        energy_ratio: number;
        swap_invariant: boolean;
        policy: ZSpaceCoherenceClassificationPolicy;
    };

    export type ZSpaceCoherenceControl = {
        kind: "spiraltorch.zspace_coherence_control";
        contract_version: "spiraltorch.zspace_coherence_control.v1";
        semantic_owner: "st-core::inference::zspace_coherence";
        semantic_backend: "rust";
        control_formula: string;
        channels: number;
        raw_mean_coherence: number;
        raw_coherence_entropy: number;
        spectral_radius: number;
        spectral_entropy: number;
        spectral_pressure: number;
        effective_channels: number;
        energy_ratio: number;
    };

    export type ZSpaceCoherenceProjection = {
        kind: "spiraltorch.zspace_coherence_projection";
        contract_version: "spiraltorch.zspace_coherence_projection.v2";
        semantic_owner: "st-core::inference::zspace_coherence";
        semantic_backend: "rust";
        execution_client: "wasm";
        projection_formula: string;
        summary_formula: string;
        evidence_validation_formula: string;
        diagnostics: ZSpaceCoherenceDiagnosticsInput;
        coherence: number[];
        contour?: ZSpaceCoherenceContourInput;
        config: Required<ZSpaceCoherenceProjectionConfig>;
        derived: ZSpaceCoherenceProjectionDerived;
        classification?: ZSpaceCoherenceClassification;
        control?: ZSpaceCoherenceControl;
        partial: Record<string, number>;
    };

    export type ZSpacePosteriorDecodeRequest = {
        z_state: number[];
        alpha?: number;
    };

    export type ZSpacePosteriorDecode = {
        kind: "spiraltorch.zspace_posterior_decode";
        contract_version: "spiraltorch.zspace_posterior.v2";
        semantic_owner: "st-core::inference::zspace_posterior";
        semantic_backend: "rust";
        execution_client: "wasm";
        metric_formula: string;
        fractional_formula: string;
        spectral_formula: string;
        gradient_formula: string;
        gradient_basis: "spiraltorch.zspace.latent.central_difference.zero_boundary.v1";
        barycentric_formula: string;
        z_state: number[];
        alpha: number;
        metrics: Record<string, number>;
        gradient: number[];
        barycentric: [number, number, number];
        energy: number;
        spectral_energy: number;
        parseval_relative_error: number;
        frac_energy: number;
        fractional_energy_ratio: number;
        spectral_centroid: number;
        spectral_bins: number;
    };

    export type ZSpacePosteriorProjectionRequest = {
        z_state: number[];
        alpha?: number;
        partial?: Record<string, number | number[]>;
        gradient_basis?: string | null;
        smoothing?: number;
        telemetry?: Array<Record<string, unknown>>;
    };

    export type ZSpacePosteriorTelemetryAdjustment = {
        variance_reliability: number;
        focus_reliability: number;
        combined_reliability: number;
        residual_before: number;
        confidence_before: number;
    };

    export type ZSpacePosteriorControlGradient = {
        source: "partial";
        basis: string;
        values: number[];
        dimension: number;
        l2: number;
        linf: number;
    };

    export type ZSpacePosteriorProjection = {
        kind: "spiraltorch.zspace_posterior_projection";
        contract_version: "spiraltorch.zspace_posterior.v2";
        semantic_owner: "st-core::inference::zspace_posterior";
        semantic_backend: "rust";
        execution_client: "wasm";
        projection_formula: string;
        telemetry_formula: string;
        smoothing: number;
        metrics: Record<string, number>;
        gradient: number[];
        gradient_basis: "spiraltorch.zspace.latent.central_difference.zero_boundary.v1";
        gradient_source: "latent_state";
        control_gradient?: ZSpacePosteriorControlGradient;
        barycentric: [number, number, number];
        residual: number;
        residual_metric_count: number;
        confidence: number;
        telemetry_reliability: number;
        applied: Record<string, number | number[]>;
        prior: ZSpacePosteriorDecode;
        telemetry?: ZSpaceTelemetryFusion;
        telemetry_adjustment?: ZSpacePosteriorTelemetryAdjustment;
    };

    export type FreeEnergyBandInput = {
        above: number;
        here: number;
        beneath: number;
    };

    export type FreeEnergyBandPriorInput = Partial<FreeEnergyBandInput>;

    export type FreeEnergyConfigInput = {
        loss_scale?: number;
        step_time_scale_ms?: number;
        memory_scale_mb?: number;
        retry_scale?: number;
        observation_entropy_scale?: number;
        loss_weight?: number;
        speed_weight?: number;
        memory_weight?: number;
        retry_weight?: number;
        uncertainty_weight?: number;
        external_penalty_weight?: number;
        temperature?: number;
        prior?: FreeEnergyBandPriorInput;
        band_potentials?: Partial<FreeEnergyBandInput>;
    };

    export type FreeEnergyObservationInput = {
        reference_loss?: number;
        candidate_loss?: number;
        step_time_ms?: number;
        memory_mb?: number;
        retry_rate?: number;
        observation_entropy?: number;
        external_penalty?: number;
        band?: FreeEnergyBandInput;
    };

    export type FreeEnergyRequest = {
        observation?: FreeEnergyObservationInput;
        config?: FreeEnergyConfigInput;
    };

    export type FreeEnergyReport = {
        kind: "spiraltorch.variational_free_energy";
        contract_version: "spiraltorch.variational_free_energy.v1";
        semantic_owner: "st-core::heur::free_energy";
        semantic_backend: "rust";
        execution_client: "wasm";
        formula: "F(q)=E_observed+(E_q[V]-E_prior[V])+temperature*KL(q||prior)";
        acceptance_rule: "P(accept)=1/(1+exp(F_candidate-F_neutral)),F_neutral=0";
        config: Required<Omit<FreeEnergyConfigInput, "prior" | "band_potentials">> & {
            prior: FreeEnergyBandInput;
            band_potentials: FreeEnergyBandInput;
        };
        observation: Required<Omit<FreeEnergyObservationInput, "band">> & {
            band: FreeEnergyBandInput;
        };
        normalized: {
            loss_delta: number;
            step_time: number;
            memory: number;
            retry: number;
            observation_entropy: number;
            external_penalty: number;
        };
        distribution: {
            status: "normalized" | "prior_zero_mass";
            raw_total: number;
            zero_mass_threshold: number;
            above: number;
            here: number;
            beneath: number;
            prior_above: number;
            prior_here: number;
            prior_beneath: number;
            entropy: number;
            normalized_entropy: number;
            cross_entropy: number;
            kl_divergence: number;
            variational_identity_residual: number;
            dominant_band: "above" | "here" | "beneath";
        };
        components: {
            loss: number;
            speed: number;
            memory: number;
            retry: number;
            uncertainty: number;
            external_penalty: number;
            observed_energy: number;
            band_potential_expectation: number;
            prior_band_potential: number;
            band_potential: number;
            relative_entropy: number;
        };
        free_energy: number;
        utility: number;
        acceptance_probability: number;
        component_sum_residual: number;
    };

    export type ZSpaceMetaOptimizerGradientProjection =
        | "tile_or_truncate"
        | "exact";

    export type ZSpaceMetaOptimizerWeights = {
        speed?: number;
        memory?: number;
        stability?: number;
        fractional?: number;
        drift_response?: number;
    };

    export type ZSpaceMetaOptimizerConfigInput = {
        dimension?: number;
        fractional_order?: number;
        weights?: ZSpaceMetaOptimizerWeights;
        learning_rate?: number;
        first_moment_decay?: number;
        second_moment_decay?: number;
        epsilon?: number;
        topos_control_gain?: number;
        gradient_projection?: ZSpaceMetaOptimizerGradientProjection;
    };

    export type ZSpaceMetaOptimizerConfig = Required<
        Omit<ZSpaceMetaOptimizerConfigInput, "weights">
    > & {
        weights: Required<ZSpaceMetaOptimizerWeights>;
    };

    export type ZSpaceMetaOptimizerState = {
        z: number[];
        first_moment: number[];
        second_moment: number[];
        step: number;
    };

    export type ZSpaceMetaOptimizerObservation = {
        speed?: number;
        memory?: number;
        stability?: number;
        drift_response?: number;
        gradient?: number[];
        telemetry?: Record<string, number>;
    };

    export type ZSpaceMetaOptimizerRestoreRequest = {
        config: ZSpaceMetaOptimizerConfigInput;
        state: ZSpaceMetaOptimizerState;
        strict?: boolean;
    };

    export type ZSpaceMetaOptimizerStepRequest = {
        config: ZSpaceMetaOptimizerConfigInput;
        state: ZSpaceMetaOptimizerState;
        observation: ZSpaceMetaOptimizerObservation;
    };

    export type ZSpaceMetaOptimizerCheckpoint = {
        contract_version: "spiraltorch.zspace_meta_optimizer.v2";
        kind: "spiraltorch.zspace_meta_optimizer";
        semantic_owner: "st-core::runtime::zspace_optimizer";
        semantic_backend: "rust";
        execution_client: "wasm";
        config: ZSpaceMetaOptimizerConfig;
        state: ZSpaceMetaOptimizerState;
    };

    export type ZSpaceMetaOptimizerStepReport = {
        contract_version: "spiraltorch.zspace_meta_optimizer.v2";
        kind: "spiraltorch.zspace_meta_optimizer";
        semantic_owner: "st-core::runtime::zspace_optimizer";
        semantic_backend: "rust";
        execution_client: "wasm";
        objective_formula: "J_obs=sum_i(lambda_i*tanh(metric_i))+lambda_topos*tanh(topos_pressure)+lambda_frac_eff*R_alpha(z)";
        transition_validated: true;
        config: ZSpaceMetaOptimizerConfig;
        observation: Required<ZSpaceMetaOptimizerObservation>;
        objective: {
            normalized_speed: number;
            normalized_memory: number;
            normalized_stability: number;
            normalized_drift_response: number;
            speed_term: number;
            memory_term: number;
            stability_term: number;
            drift_response_term: number;
            topos_term: number;
            fractional_term: number;
            observed_resource_penalty: number;
            objective_before: number;
        };
        fractional_regularizer: {
            formula: string;
            order: number;
            signal_length: number;
            spectral_bins: number;
            energy: number;
            raw_gradient: number[];
            gradient_normalization_scale: number;
            normalized_gradient: number[];
        };
        topos_control: {
            present: boolean;
            active: boolean;
            closure_pressure: number;
            depth_pressure: number;
            volume_pressure: number;
            guard_strength: number;
            step_damping: number;
            sampling_focus: number;
            openness: number;
            exploration_hint: number;
            pressure: number;
            learning_rate_hint: number;
            learning_rate_scale: number;
            effective_learning_rate: number;
            clip_hint: number;
            clip_scale: number;
            gradient_clip_rule: string;
            gradient_clip_normalization: "biased_gradient_rms";
            biased_gradient_rms: number;
            gradient_clip_threshold: number | null;
            regularization_hint: number;
            regularization_scale: number;
            effective_fractional_weight: number;
            gradient_bias_rule: string;
            gradient_bias_normalization: "raw_gradient_rms";
            gradient_bias_scale: number;
            gradient_bias_basis: number[];
            raw_gradient_rms: number;
            gradient_bias_amplitude: number;
            gradient_bias: number[];
        };
        gradient: {
            rule: string;
            source_dimension: number;
            target_dimension: number;
            projection: ZSpaceMetaOptimizerGradientProjection;
            observed: number[];
            projected_normalized: number[];
            before_clip: number[];
            applied: number[];
            clipped_values: number;
        };
        adam: {
            rule: string;
            step: number;
            first_moment_bias_correction: number;
            second_moment_bias_correction: number;
            effective_learning_rate: number;
            parameter_delta: number[];
        };
        state_before: ZSpaceMetaOptimizerState;
        state_after: ZSpaceMetaOptimizerState;
    };

    export type ZSpaceParameterControl = {
        contract_version: "spiraltorch.zspace_parameter_control.v2";
        kind: "spiraltorch.zspace_parameter_control";
        semantic_owner: "st-core::runtime::zspace_optimizer";
        semantic_backend: "rust";
        source_contract_version: "spiraltorch.zspace_meta_optimizer.v2";
        source_semantic_owner: "st-core::runtime::zspace_optimizer";
        source_step: number;
        absolute_learning_rate_scale: number;
        source_learning_rate: number;
        source_effective_learning_rate: number;
        execution_client: "wasm";
    };

    export type ZSpaceParameterTrajectoryRequest = {
        raw_learning_rate_scales: number[];
        nominal_learning_rates: number[][];
    };

    export type ZSpaceParameterTrajectoryStep = {
        index: number;
        nominal_learning_rates: number[];
        nominal_weight: number;
        raw_learning_rate_scale: number;
        dose_matched_constant_scale: number;
        dose_normalized_scale: number;
        raw_weighted_dose: number;
        dose_matched_constant_weighted_dose: number;
        dose_normalized_weighted_dose: number;
        dose_normalized_saturated_min: boolean;
        dose_normalized_saturated_max: boolean;
    };

    export type ZSpaceParameterTrajectoryReport = {
        contract_version: "spiraltorch.zspace_parameter_trajectory.v1";
        kind: "spiraltorch.zspace_parameter_trajectory";
        semantic_owner: "st-core::runtime::zspace_optimizer";
        semantic_backend: "rust";
        execution_client: "wasm";
        trajectory_validated: true;
        trajectory_id: string;
        normalization_rule: string;
        constant_rule: string;
        minimum_learning_rate_scale: number;
        maximum_learning_rate_scale: number;
        request: ZSpaceParameterTrajectoryRequest;
        step_count: number;
        parameter_group_count: number;
        identity_relative_tolerance: number;
        identity_absolute_tolerance: number;
        raw_non_identity_update_count: number;
        dose_matched_constant_non_identity_update_count: number;
        dose_normalized_non_identity_update_count: number;
        nominal_dose: number;
        raw_dose: number;
        raw_dose_ratio: number;
        dose_matched_constant_scale: number;
        dose_matched_constant_dose: number;
        dose_normalization_factor: number;
        dose_normalized_dose: number;
        dose_normalized_dose_ratio: number;
        dose_normalized_residual: number;
        dose_invariant_tolerance: number;
        dose_normalized_saturated_min_count: number;
        dose_normalized_saturated_max_count: number;
        steps: ZSpaceParameterTrajectoryStep[];
    };

    export type ZSpaceParameterTrajectoryPolicy =
        "dose_preserving_complement";

    export type ZSpaceParameterTrajectoryPolicyStep = {
        index: number;
        nominal_learning_rates: number[];
        nominal_weight: number;
        raw_learning_rate_scale: number;
        centered_raw_residual: number;
        planned_learning_rate_scale: number;
        planned_weighted_dose: number;
        planned_saturated_min: boolean;
        planned_saturated_max: boolean;
    };

    export type ZSpaceParameterTrajectoryPolicyReport = {
        contract_version: "spiraltorch.zspace_parameter_trajectory_policy.v1";
        kind: "spiraltorch.zspace_parameter_trajectory_policy";
        semantic_owner: "st-core::runtime::zspace_optimizer";
        semantic_backend: "rust";
        execution_client: "wasm";
        policy_validated: true;
        policy_id: string;
        request: {
            source_trajectory_id: string;
            source_request: ZSpaceParameterTrajectoryRequest;
            policy: ZSpaceParameterTrajectoryPolicy;
        };
        source_trajectory_contract_version: "spiraltorch.zspace_parameter_trajectory.v1";
        source_trajectory_id: string;
        policy: ZSpaceParameterTrajectoryPolicy;
        policy_rule: string;
        minimum_learning_rate_scale: number;
        maximum_learning_rate_scale: number;
        step_count: number;
        parameter_group_count: number;
        identity_relative_tolerance: number;
        identity_absolute_tolerance: number;
        weighted_raw_center: number;
        polarity_gain: number;
        nominal_dose: number;
        planned_dose: number;
        planned_dose_ratio: number;
        planned_dose_residual: number;
        dose_invariant_tolerance: number;
        planned_non_identity_update_count: number;
        planned_saturated_min_count: number;
        planned_saturated_max_count: number;
        steps: ZSpaceParameterTrajectoryPolicyStep[];
    };

    export type ZSpacePolarityEvidenceRow = {
        corpus_id: string;
        seed: number;
        dose_normalized_shape_effect: number;
        complement_shape_effect: number;
        polarity_effect: number;
    };

    export type ZSpacePolarityEvidenceRequest = {
        protocol_id: string;
        runtime_identity_id: string;
        trajectory_id: string;
        trajectory_policy_id: string;
        control_sequence_id: string;
        nominal_schedule_sequence_id: string;
        rows: ZSpacePolarityEvidenceRow[];
    };

    export type ZSpacePolarityEvidenceDirection =
        | "left_arm_better"
        | "right_arm_better"
        | "no_observed_difference"
        | "mixed";

    export type ZSpacePolaritySeedContrast = {
        seed: number;
        value: number;
    };

    export type ZSpacePolarityCorpusContrastSummary = {
        corpus_id: string;
        seed_count: number;
        mean: number;
        left_arm_win_count: number;
        right_arm_win_count: number;
        tie_count: number;
        values: ZSpacePolaritySeedContrast[];
    };

    export type ZSpacePolarityContrastSummary = {
        left_arm: string;
        right_arm: string;
        lower_is_better: true;
        observation_count: number;
        corpus_count: number;
        seed_count_per_corpus: number;
        pooled_seed_mean: number;
        corpus_equal_weight_mean: number;
        corpus_mean_minimum: number;
        corpus_mean_maximum: number;
        corpus_mean_population_standard_deviation: number;
        seed_left_arm_win_count: number;
        seed_right_arm_win_count: number;
        seed_tie_count: number;
        corpus_left_arm_win_count: number;
        corpus_right_arm_win_count: number;
        corpus_tie_count: number;
        bounded_trend_ready: boolean;
        bounded_trend_direction: ZSpacePolarityEvidenceDirection;
        corpora: ZSpacePolarityCorpusContrastSummary[];
    };

    export type ZSpacePolarityEvidenceReport = {
        contract_version: "spiraltorch.zspace_polarity_evidence.v1";
        kind: "spiraltorch.zspace_polarity_evidence";
        semantic_owner: "st-core::runtime::zspace_evidence";
        semantic_backend: "rust";
        execution_client: "wasm";
        evidence_validated: true;
        evidence_id: string;
        status: "ready";
        request: ZSpacePolarityEvidenceRequest;
        aggregation_rule: string;
        contrast_rule: string;
        corpus_count: number;
        seed_count_per_corpus: number;
        observation_count: number;
        corpus_ids: string[];
        seeds: number[];
        evidence_scope: string;
        contrasts: Record<
            | "dose_normalized_shape_effect"
            | "complement_shape_effect"
            | "polarity_effect",
            ZSpacePolarityContrastSummary
        >;
        bounded_polarity_improvement_observed: boolean;
        bounded_baseline_improvement_observed: boolean;
        efficacy_claim_ready: false;
        evidence_boundary: string;
        efficacy_claim_requirements: string;
    };

    export type ZSpaceOptimizerFeedbackConfigInput = {
        /** Equal-weight observations per comparison window; omitted means one. */
        loss_window_observations?: number;
        loss_ema_alpha?: number;
        relative_delta_ema_alpha?: number;
        loss_floor?: number;
        regression_threshold?: number;
        halt_threshold?: number;
        recovery_threshold?: number;
        attenuation_rate?: number;
        recovery_rate?: number;
        halt_regression_streak?: number;
        resume_improvement_streak?: number;
        warmup_observations?: number;
        max_stale_updates?: number;
        maximum_gate?: number;
    };

    export type ZSpaceOptimizerFeedbackConfig =
        Required<Omit<ZSpaceOptimizerFeedbackConfigInput, "loss_window_observations">> & {
            loss_window_observations?: number;
        };

    export type ZSpaceOptimizerFeedbackLossWindow = {
        observations_per_window: number;
        observations: number;
        completed_windows: number;
        mean: number | null;
        previous_mean: number | null;
    };

    export type ZSpaceOptimizerFeedbackState = {
        control_step: number;
        observation_count: number;
        last_observation_step: number | null;
        last_loss: number | null;
        loss_ema: number | null;
        relative_loss_delta_ema: number | null;
        gate: number;
        regression_streak: number;
        improvement_streak: number;
        halted: boolean;
        loss_window?: ZSpaceOptimizerFeedbackLossWindow;
    };

    export type ZSpaceOptimizerFeedbackObservation = {
        step: number;
        max_steps?: number | null;
        epoch?: number | null;
        loss: number;
        grad_norm?: number | null;
        learning_rate?: number | null;
    };

    export type ZSpaceOptimizerFeedbackRestoreRequest = {
        config: ZSpaceOptimizerFeedbackConfigInput;
        state: ZSpaceOptimizerFeedbackState;
    };

    export type ZSpaceOptimizerFeedbackObserveRequest =
        ZSpaceOptimizerFeedbackRestoreRequest & {
            observation: ZSpaceOptimizerFeedbackObservation;
        };

    export type ZSpaceOptimizerFeedbackControlRequest =
        ZSpaceOptimizerFeedbackRestoreRequest & {
            target_step: number;
            proposed_learning_rate_scale: number;
        };

    export type TrainingTelemetryProjection = {
        kind: "spiraltorch.training_telemetry_projection";
        contract_version: "spiraltorch.training_telemetry_projection.v1";
        semantic_owner: "st-core::telemetry::training_projection";
        semantic_backend: "rust";
        signal_source: "trainer_log_proxy";
        signal_semantics: "surrogate";
        step: number | null;
        max_steps: number | null;
        epoch: number | null;
        progress: number | null;
        loss: number | null;
        previous_loss: number | null;
        loss_delta: number | null;
        loss_improvement: number | null;
        grad_norm: number | null;
        learning_rate: number | null;
        desire: {
            gain: number;
            pressure: number | null;
            stability: number | null;
            saturation: number | null;
            improvement_pressure: number | null;
        };
        psi: {
            gain: number;
            total: number | null;
            loss_component: number | null;
            gradient_component: number | null;
            learning_rate_component: number | null;
        };
        telemetry: Record<string, number>;
        observation_count: number;
        psi_component_count: number;
    };

    export type ZSpaceOptimizerFeedbackCheckpoint = {
        contract_version: "spiraltorch.zspace_optimizer_feedback.v1";
        kind: "spiraltorch.zspace_optimizer_feedback";
        semantic_owner: "st-core::runtime::zspace_optimizer_feedback";
        semantic_backend: "rust";
        execution_client: "wasm";
        config: ZSpaceOptimizerFeedbackConfig;
        state: ZSpaceOptimizerFeedbackState;
    };

    export type ZSpaceOptimizerFeedbackObservationReport = {
        contract_version: "spiraltorch.zspace_optimizer_feedback.v1";
        kind: "spiraltorch.zspace_optimizer_feedback";
        semantic_owner: "st-core::runtime::zspace_optimizer_feedback";
        semantic_backend: "rust";
        execution_client: "wasm";
        transition_validated: true;
        config: ZSpaceOptimizerFeedbackConfig;
        observation: ZSpaceOptimizerFeedbackObservation;
        projection: TrainingTelemetryProjection;
        relative_loss_delta: number | null;
        relative_loss_delta_ema: number | null;
        action:
            | "initialize"
            | "await_window"
            | "warmup"
            | "hold"
            | "recover"
            | "attenuate"
            | "halt"
            | "hold_halted";
        gate_before: number;
        gate_after: number;
        state_before: ZSpaceOptimizerFeedbackState;
        state_after: ZSpaceOptimizerFeedbackState;
    };

    export type ZSpaceOptimizerFeedbackControlReport = {
        contract_version: "spiraltorch.zspace_optimizer_feedback.v1";
        kind: "spiraltorch.zspace_optimizer_feedback";
        semantic_owner: "st-core::runtime::zspace_optimizer_feedback";
        semantic_backend: "rust";
        execution_client: "wasm";
        control_rule: "applied_scale=1+effective_gate*(proposed_scale-1)";
        transition_validated: true;
        config: ZSpaceOptimizerFeedbackConfig;
        target_step: number;
        proposed_learning_rate_scale: number;
        proposed_deviation_from_identity: number;
        feedback_observation_age_updates: number | null;
        feedback_gate: number;
        effective_feedback_gate: number;
        applied_learning_rate_scale: number;
        applied_deviation_from_identity: number;
        identity_applied: boolean;
        disposition:
            | "no_feedback"
            | "warmup"
            | "halted"
            | "stale"
            | "identity_gate"
            | "active";
        state_before: ZSpaceOptimizerFeedbackState;
        state_after: ZSpaceOptimizerFeedbackState;
    };

    export type WasmReportRuntimeAudit = {
        status: "webgpu_ready" | "webgpu_available" | "wasm_only" | "missing_runtime";
        score: number;
        wasm: boolean;
        webgpu_available: boolean;
        webgpu_device_ready: boolean;
        webgpu_component_ready_count: number;
        webgpu_init_failed: boolean;
    };

    export type WasmReportLearningAudit = {
        source: "trace" | "loss_stats" | "missing";
        loss: number | null;
        first_loss: number | null;
        last_loss: number | null;
        absolute_improvement: number | null;
        relative_improvement: number | null;
        improved: boolean | null;
        progress_score: number;
    };

    export type WasmReportAudit = {
        kind: "spiraltorch.wasm_report_audit";
        schema: string;
        report_kind: string;
        family: "mellin" | "canvas" | "unknown";
        artifact_path: string | null;
        status: WasmReportAuditStatus;
        readiness_score: number;
        runtime: WasmReportRuntimeAudit;
        learning: WasmReportLearningAudit;
        loss_score: number;
        stability_score: number;
        risk_flags: string[];
        recommendations: string[];
    };

    export type WasmReportComparisonRow = {
        label: string;
        schema: string;
        kind: string;
        family: "mellin" | "canvas" | "unknown";
        loss: number | null;
        stability: number | null;
        readiness_score: number | null;
        audit_status: WasmReportAuditStatus;
        risk_flags: string[];
        audit: WasmReportAudit;
    };

    export type WasmReportComparison = {
        kind: "spiraltorch.wasm_report_comparison";
        count: number;
        families: Record<string, number>;
        best_loss: WasmReportComparisonRow | null;
        best_stability: WasmReportComparisonRow | null;
        best_readiness: WasmReportComparisonRow | null;
        reports: WasmReportComparisonRow[];
    };

    export type ScaleStackProbeMode = "scalar" | "semantic::euclidean" | "semantic::cosine";

    export type ScaleStackProbeSample = {
        scale: number;
        gate_mean: number;
    };

    export type ScaleStackPersistenceBin = {
        scale_low: number;
        scale_high: number;
        mass: number;
    };

    export type ScaleStackCoherenceBreak = {
        level: number;
        scale: number | null;
    };

    export type ScaleStackProbe = {
        kind: "spiraltorch.wasm_scale_stack_probe";
        source_crate: "st-frac::scale_stack";
        mode: ScaleStackProbeMode;
        threshold: number;
        sample_count: number;
        samples: ScaleStackProbeSample[];
        persistence: ScaleStackPersistenceBin[];
        interface_density: number | null;
        moment_0: number;
        moment_1: number;
        moment_2: number;
        boundary_dimension: number | null;
        coherence_profile: ScaleStackCoherenceBreak[];
    };

    export type FractalFieldGeneratorConfig = {
        octaves: number;
        lacunarity: number;
        gain: number;
        iterations: number;
    };

    export type FractalFieldLogLattice = {
        log_start: number;
        log_step: number;
        len: number;
        support: [number, number];
    };

    export type FractalFieldProbeSample = {
        index: number;
        log: number;
        re: number;
        im: number;
        abs: number;
        phase: number;
    };

    export type FractalFieldProbe = {
        kind: "spiraltorch.wasm_fractal_field_probe";
        source_crate: "st-frac::fractal_field";
        mode: "branching_field";
        generator: FractalFieldGeneratorConfig;
        log_lattice: FractalFieldLogLattice;
        sample_count: number;
        preview_count: number;
        energy: number;
        mean_abs: number;
        max_abs: number;
        mean_real: number;
        mean_imag: number;
        phase_drift: number;
        total_variation: number;
        coherence_score: number;
        samples: FractalFieldProbeSample[];
    };

    export type LogZSeriesWindow = "rectangular" | "hann";
    export type LogZSeriesNormalisation = "none" | "l1" | "l2";

    export type LogZSeriesLattice = {
        log_start: number;
        log_step: number;
        len: number;
        support: [number, number];
    };

    export type LogZSeriesScalarStats = {
        count: number;
        mean: number;
        min: number;
        max: number;
        energy: number;
    };

    export type LogZSeriesProjectionPreview = {
        index: number;
        re: number;
        im: number;
        abs: number;
        phase: number;
    };

    export type LogZSeriesProjectionStats = {
        count: number;
        mean_abs: number;
        max_abs: number;
        energy: number;
        phase_drift: number;
        stability_score: number;
        preview_count: number;
        preview: LogZSeriesProjectionPreview[];
    };

    export type LogZSeriesProbe = {
        kind: "spiraltorch.wasm_log_z_series_probe";
        source_crate: "st-frac::cosmology";
        mode: "log_z_series";
        log_lattice: LogZSeriesLattice;
        options: {
            window: LogZSeriesWindow;
            normalisation: LogZSeriesNormalisation;
        };
        sample_count: number;
        sample_stats: LogZSeriesScalarStats;
        weight_stats: LogZSeriesScalarStats;
        z_count: number;
        projection: LogZSeriesProjectionStats;
    };

    /** Labels emitted by {@link CanvasDesireControl.eventLabels}. */
    export type DesireControlEventLabel =
        | "lr_increase"
        | "lr_decrease"
        | "lr_clipped"
        | "temperature_suppress"
        | "quality_weight"
        | "quality_suppress"
        | "z_suppress"
        | "lr_slew_limit";

    export class CanvasFftLayout {
        private constructor();
        readonly fieldBytes: number;
        readonly fieldStride: number;
        readonly spectrumBytes: number;
        readonly spectrumStride: number;
        readonly uniformBytes: number;
    }

    export class CanvasGradientSummary {
        private constructor();
        readonly hypergradL1: number;
        readonly hypergradL2: number;
        readonly hypergradLInf: number;
        readonly hypergradMeanAbs: number;
        readonly hypergradRms: number;
        readonly hypergradCount: number;
        readonly realgradL1: number;
        readonly realgradL2: number;
        readonly realgradLInf: number;
        readonly realgradMeanAbs: number;
        readonly realgradRms: number;
        readonly realgradCount: number;
    }

    export class CanvasDesireInterpretation {
        private constructor();
        readonly hyperPressure: number;
        readonly realPressure: number;
        readonly balance: number;
        readonly stability: number;
        readonly saturation: number;
        readonly penaltyGain: number;
        readonly biasMix: number;
        readonly observationGain: number;
    }

    export class CanvasDesireControl {
        private constructor();
        readonly penaltyGain: number;
        readonly biasMix: number;
        readonly observationGain: number;
        readonly damping: number;
        readonly hyperLearningRateScale: number;
        readonly realLearningRateScale: number;
        readonly operatorMix: number;
        readonly operatorGain: number;
        readonly tuningGain: number;
        readonly targetEntropy: number;
        readonly learningRateEta: number;
        readonly learningRateMin: number;
        readonly learningRateMax: number;
        readonly learningRateSlew: number;
        readonly clipNorm: number;
        readonly clipFloor: number;
        readonly clipCeiling: number;
        readonly clipEma: number;
        readonly temperatureKappa: number;
        readonly temperatureSlew: number;
        readonly qualityGain: number;
        readonly qualityBias: number;
        eventsMask(): number;
        eventLabels(): DesireControlEventLabel[];
    }

    export class CanvasFramePacket {
        private constructor();
        readonly width: number;
        readonly height: number;
        readonly pixels: Uint8Array;
        readonly relation: Float32Array;
        readonly field: Float32Array;
        readonly trail: Float32Array;
        readonly hypergradRms: number;
        readonly realgradRms: number;
        readonly hypergradCount: number;
        readonly realgradCount: number;
        readonly balance: number;
        readonly stability: number;
        readonly saturation: number;
        readonly hyperLearningRateScale: number;
        readonly realLearningRateScale: number;
        readonly operatorMix: number;
        readonly operatorGain: number;
        readonly eventsMask: number;
    }

    export class FractalCanvas {
        constructor(capacity: number, width: number, height: number);
        readonly width: number;
        readonly height: number;
        framePacket(curvature: number): CanvasFramePacket;
        push_patch(
            relation: Float32Array,
            coherence: number,
            tension: number,
            depth: number,
        ): void;
        render_to_canvas(canvas: HTMLCanvasElement): void;
        pixels(): Uint8Array;
        vector_field(): Float32Array;
        vectorFieldFft(inverse: boolean): Float32Array;
        emitWasmTrail(curvature: number): Float32Array;
        relation(): Float32Array;
        hypergradWave(curvature: number): Float32Array;
        hypergradWaveCurrent(curvature: number): Float32Array;
        realgradWave(): Float32Array;
        realgradWaveCurrent(): Float32Array;
        gradientSummary(curvature: number): CanvasGradientSummary;
        desireInterpretation(curvature: number): CanvasDesireInterpretation;
        desireControl(curvature: number): CanvasDesireControl;
        desireControlUniform(curvature: number): Uint32Array;
        vectorFieldFftKernel(subgroup: boolean): string;
        vectorFieldFftUniform(inverse: boolean): Uint32Array;
        vectorFieldFftDispatch(subgroup: boolean): Uint32Array;
        hypergradOperatorKernel(subgroup: boolean): string;
        hypergradOperatorUniform(mix: number, gain: number): Float32Array;
        hypergradOperatorUniformFromControl(control: CanvasDesireControl): Float32Array;
        hypergradOperatorUniformAuto(curvature: number): Float32Array;
        hypergradOperatorDispatch(subgroup: boolean): Uint32Array;
        vectorFieldFftLayout(): CanvasFftLayout;
        reset_normalizer(): void;
        set_palette(name: CanvasPaletteName): void;
        palette(): CanvasPaletteCanonicalName;
    }

    export function available_palettes(): CanvasPaletteCanonicalName[];

    export function auditWasmReportJson(reportJson: string): string;
    export function auditWasmReportObject(report: unknown): WasmReportAudit;
    export function compareWasmReportsJson(reportsJson: string): string;
    export function compareWasmReportsObject(reports: unknown): WasmReportComparison;
    export function toposRuntimeRouteJson(profileJson: string): string;
    export function toposRuntimeRouteObject(
        profile: ToposRuntimeProfileInput,
    ): ToposRuntimeRoute;
    export function runtimeDeviceProbeJson(requestJson: string): string;
    export function runtimeDeviceProbeObject(
        request: RuntimeDeviceProbeRequest,
    ): RuntimeDeviceProbe;
    export function runtimeDeviceProbeObserveJson(requestJson: string): string;
    export function runtimeDeviceProbeObserveObject(
        request: RuntimeDeviceProbeObservationRequest,
    ): RuntimeDeviceProbe;
    export function runtimeDeviceProbeValidateJson(payloadJson: string): string;
    export function runtimeDeviceProbeValidateObject(
        payload: RuntimeDeviceProbe,
    ): RuntimeDeviceProbe;
    export function runtimeDeviceProbeValidateAgainstJson(
        payloadJson: string,
        requestJson: string,
    ): string;
    export function runtimeDeviceProbeValidateAgainstObject(
        payload: RuntimeDeviceProbe,
        request: RuntimeDeviceProbeRequest,
    ): RuntimeDeviceProbe;
    export function runtimeDeviceRouteJson(requestJson: string): string;
    export function runtimeDeviceRouteObject(
        request: RuntimeDeviceRouteRequest,
    ): RuntimeDeviceRoute;
    export function runtimeDeviceRouteFromProbesJson(requestJson: string): string;
    export function runtimeDeviceRouteFromProbesObject(
        request: RuntimeDeviceRouteProbeRequest,
    ): RuntimeDeviceRoute;
    export function runtimeDeviceRouteValidateJson(payloadJson: string): string;
    export function runtimeDeviceRouteValidateObject(
        payload: RuntimeDeviceRoute,
    ): RuntimeDeviceRoute;
    export function runtimeDeviceRouteValidateAgainstJson(
        payloadJson: string,
        requestJson: string,
    ): string;
    export function runtimeDeviceRouteValidateAgainstObject(
        payload: RuntimeDeviceRoute,
        request: RuntimeDeviceRouteRequest,
    ): RuntimeDeviceRoute;
    export function runtimeExecutionPlanJson(requestJson: string): string;
    export function runtimeExecutionPlanObject(
        request: RuntimeExecutionPlanRequestInput,
    ): RuntimeExecutionPlan;
    export function runtimeExecutionPlanObserveCapabilitiesJson(requestJson: string): string;
    export function runtimeExecutionPlanObserveCapabilitiesObject(
        request: RuntimeExecutionPlanRequestInput,
    ): RuntimeExecutionPlanRequest;
    export function runtimeExecutionPlanValidateJson(payloadJson: string): string;
    export function runtimeExecutionPlanValidateObject(
        payload: RuntimeExecutionPlan,
    ): RuntimeExecutionPlan;
    export function runtimeExecutionPlanValidateAgainstJson(
        payloadJson: string,
        requestJson: string,
    ): string;
    export function runtimeExecutionPlanValidateAgainstObject(
        payload: RuntimeExecutionPlan,
        request: RuntimeExecutionPlanRequestInput,
    ): RuntimeExecutionPlan;
    export function tensorExecutionReceiptValidateJson(receiptJson: string): string;
    export function tensorExecutionReceiptValidateObject(
        receipt: TensorExecutionReceipt,
    ): TensorExecutionReceipt;
    export function tensorExecutionReceiptValidateAgainstRuntimePlanJson(
        receiptJson: string,
        runtimePlanJson: string,
    ): string;
    export function tensorExecutionReceiptValidateAgainstRuntimePlanObject(
        receipt: TensorExecutionReceipt,
        runtimePlan: RuntimeExecutionPlan,
    ): TensorExecutionReceipt;
    export function trainerOptimizerConfigJson(configJson: string): string;
    export function trainerOptimizerConfigObject(
        config: TrainerOptimizerConfig,
    ): TrainerOptimizerConfigContract;
    export function trainerOptimizerCheckpointJson(checkpointJson: string): string;
    export function trainerOptimizerCheckpointObject(
        checkpoint: TrainerOptimizerCheckpoint,
    ): TrainerOptimizerCheckpointValidation;
    export function trainerExternalStateCheckpointJson(checkpointJson: string): string;
    export function trainerExternalStateCheckpointObject(
        checkpoint: TrainerExternalStateCheckpoint,
    ): TrainerExternalStateCheckpointValidation;
    export function trainerRuntimeCheckpointBundleJson(bundleJson: string): string;
    export function trainerRuntimeCheckpointBundleObject(
        bundle: TrainerRuntimeCheckpointBundle,
    ): TrainerRuntimeCheckpointValidation;
    export function rankPlanJson(requestJson: string): string;
    export function rankPlanObject(request: RankPlanRequest): RankPlanContract;
    export function apiLlmRoutePolicyEvaluateJson(requestJson: string): string;
    export function apiLlmRoutePolicyEvaluateObject(
        request: ApiLlmRoutePolicyEvaluationRequest,
    ): ApiLlmRoutePolicyEvaluation;
    export function toposRoutePolicyEvaluateJson(requestJson: string): string;
    export function toposRoutePolicyEvaluateObject(
        request: ToposRoutePolicyEvaluationRequest,
    ): ToposRoutePolicyEvaluation;
    export function toposRoutePolicyRewardsJson(requestJson: string): string;
    export function toposRoutePolicyRewardsObject(
        request: ToposRouteRewardsRequest,
    ): ToposRouteRewards;
    export function toposRoutePolicyResolveJson(requestJson: string): string;
    export function toposRoutePolicyResolveObject(
        request: ToposRoutePolicyResolveRequest,
    ): ToposRoutePolicyResolution;
    export function toposControlSignalJson(inputJson: string): string;
    export function toposControlSignalObject(
        input: ToposControlSignalInput,
    ): ToposControlSignal;
    export function toposOptimizerSnapshotJson(inputJson: string): string;
    export function toposOptimizerSnapshotObject(
        input: ToposOptimizerSnapshotRequest,
    ): ToposOptimizerSnapshot;
    export function toposZSpaceProjectionJson(
        inputJson: string,
        gradientDim: number,
    ): string;
    export function toposZSpaceProjectionObject(
        input: ToposControlSignalInput,
        gradientDim: number,
    ): ToposZSpaceProjection;
    export function zspaceTelemetryFusionJson(payloadsJson: string): string;
    export function zspaceTelemetryFusionObject(
        payloads: Array<Record<string, unknown>>,
    ): ZSpaceTelemetryFusion;
    export function zspacePartialFusionJson(requestJson: string): string;
    export function zspacePartialFusionObject(
        request: ZSpacePartialFusionRequest,
    ): ZSpacePartialFusion;
    export function zspaceMetricGradientProjectionJson(requestJson: string): string;
    export function zspaceMetricGradientProjectionObject(
        request: ZSpaceMetricGradientProjectionRequest,
    ): ZSpaceMetricGradientProjection;
    export function choiceOrbitOrders(size: number): number[][];
    export function dihedralChoiceOrbitOrders(size: number): number[][];
    export function zspaceChoiceOrbitJson(requestJson: string): string;
    export function zspaceChoiceOrbitObject(request: ChoiceOrbitRequest): ChoiceOrbitReadout;
    export function choiceOrbitPenaltyJson(requestJson: string): string;
    export function choiceOrbitPenaltyObject(request: ChoiceOrbitPenaltyRequest): ChoiceOrbitPenalty;
    export function zspaceCoherenceProjectJson(requestJson: string): string;
    export function zspaceCoherenceProjectObject(
        request: ZSpaceCoherenceProjectionRequest,
    ): ZSpaceCoherenceProjection;
    export function zspaceCoherenceDistributionWitnessJson(
        normalizedWeightsJson: string,
    ): string;
    export function zspaceCoherenceDistributionWitnessObject(
        normalizedWeights: number[],
    ): ZSpaceCoherenceDistributionWitness;
    export function zspaceCoherenceDistributionValidateJson(
        witnessJson: string,
    ): string;
    export function zspaceCoherenceDistributionValidateObject(
        witness: ZSpaceCoherenceDistributionWitness,
    ): ZSpaceCoherenceDistributionSummary;
    export function zspacePosteriorDecodeJson(requestJson: string): string;
    export function zspacePosteriorDecodeObject(
        request: ZSpacePosteriorDecodeRequest,
    ): ZSpacePosteriorDecode;
    export function zspacePosteriorProjectJson(requestJson: string): string;
    export function zspacePosteriorProjectObject(
        request: ZSpacePosteriorProjectionRequest,
    ): ZSpacePosteriorProjection;
    export function zspaceFreeEnergyJson(requestJson: string): string;
    export function zspaceFreeEnergyObject(
        request: FreeEnergyRequest,
    ): FreeEnergyReport;
    export function zspaceMetaOptimizerInitJson(configJson: string): string;
    export function zspaceMetaOptimizerInitObject(
        config: ZSpaceMetaOptimizerConfigInput,
    ): ZSpaceMetaOptimizerCheckpoint;
    export function zspaceMetaOptimizerRestoreJson(requestJson: string): string;
    export function zspaceMetaOptimizerRestoreObject(
        request: ZSpaceMetaOptimizerRestoreRequest,
    ): ZSpaceMetaOptimizerCheckpoint;
    export function zspaceMetaOptimizerStepJson(requestJson: string): string;
    export function zspaceMetaOptimizerStepObject(
        request: ZSpaceMetaOptimizerStepRequest,
    ): ZSpaceMetaOptimizerStepReport;
    export function zspaceMetaOptimizerParameterControlJson(
        reportJson: string,
    ): string;
    export function zspaceMetaOptimizerParameterControlObject(
        report: ZSpaceMetaOptimizerStepReport,
    ): ZSpaceParameterControl;
    export function zspaceParameterTrajectoryJson(requestJson: string): string;
    export function zspaceParameterTrajectoryObject(
        request: ZSpaceParameterTrajectoryRequest,
    ): ZSpaceParameterTrajectoryReport;
    export function zspaceParameterTrajectoryValidateJson(reportJson: string): string;
    export function zspaceParameterTrajectoryValidateObject(
        report: ZSpaceParameterTrajectoryReport,
    ): ZSpaceParameterTrajectoryReport;
    export function zspaceParameterTrajectoryPolicyJson(
        sourceReportJson: string,
        policy: ZSpaceParameterTrajectoryPolicy,
    ): string;
    export function zspaceParameterTrajectoryPolicyObject(
        sourceReport: ZSpaceParameterTrajectoryReport,
        policy: ZSpaceParameterTrajectoryPolicy,
    ): ZSpaceParameterTrajectoryPolicyReport;
    export function zspaceParameterTrajectoryPolicyValidateJson(
        reportJson: string,
    ): string;
    export function zspaceParameterTrajectoryPolicyValidateObject(
        report: ZSpaceParameterTrajectoryPolicyReport,
    ): ZSpaceParameterTrajectoryPolicyReport;
    export function zspacePolarityEvidenceJson(requestJson: string): string;
    export function zspacePolarityEvidenceObject(
        request: ZSpacePolarityEvidenceRequest,
    ): ZSpacePolarityEvidenceReport;
    export function zspacePolarityEvidenceValidateJson(reportJson: string): string;
    export function zspacePolarityEvidenceValidateObject(
        report: ZSpacePolarityEvidenceReport,
    ): ZSpacePolarityEvidenceReport;
    export function zspaceOptimizerFeedbackInitJson(configJson: string): string;
    export function zspaceOptimizerFeedbackInitObject(
        config: ZSpaceOptimizerFeedbackConfigInput,
    ): ZSpaceOptimizerFeedbackCheckpoint;
    export function zspaceOptimizerFeedbackRestoreJson(requestJson: string): string;
    export function zspaceOptimizerFeedbackRestoreObject(
        request: ZSpaceOptimizerFeedbackRestoreRequest,
    ): ZSpaceOptimizerFeedbackCheckpoint;
    export function zspaceOptimizerFeedbackObserveJson(requestJson: string): string;
    export function zspaceOptimizerFeedbackObserveObject(
        request: ZSpaceOptimizerFeedbackObserveRequest,
    ): ZSpaceOptimizerFeedbackObservationReport;
    export function zspaceOptimizerFeedbackControlJson(requestJson: string): string;
    export function zspaceOptimizerFeedbackControlObject(
        request: ZSpaceOptimizerFeedbackControlRequest,
    ): ZSpaceOptimizerFeedbackControlReport;

    export function scalarScaleStackProbeJson(
        field: Float32Array,
        shape: Uint32Array,
        scales: Float32Array,
        threshold: number,
        ambientDim: number,
        dimensionWindow: number,
        levels: Float32Array,
    ): string;

    export function scalarScaleStackProbeObject(
        field: Float32Array,
        shape: Uint32Array,
        scales: Float32Array,
        threshold: number,
        ambientDim: number,
        dimensionWindow: number,
        levels: Float32Array,
    ): ScaleStackProbe;

    export function semanticScaleStackProbeJson(
        embeddings: Float32Array,
        rows: number,
        dims: number,
        scales: Float32Array,
        threshold: number,
        metric: "euclidean" | "cosine",
        ambientDim: number,
        dimensionWindow: number,
        levels: Float32Array,
    ): string;

    export function semanticScaleStackProbeObject(
        embeddings: Float32Array,
        rows: number,
        dims: number,
        scales: Float32Array,
        threshold: number,
        metric: "euclidean" | "cosine",
        ambientDim: number,
        dimensionWindow: number,
        levels: Float32Array,
    ): ScaleStackProbe;

    export type WasmFftPlanObject = {
        radix: number;
        tile_cols: number;
        segments: number;
        subgroup: boolean;
    };

    export type WasmFftDispatch = {
        stage_index: number;
        kind: "bit_reverse" | "butterfly";
        entry_point: "fft_bit_reverse" | "fft_stage";
        radix: number;
        span: number;
        workgroups: [number, number, number];
        source: "primary" | "scratch";
        destination: "primary" | "scratch";
    };

    export type WasmFftDispatchManifest = {
        kind: "spiraltorch.fft_plan";
        contract_version: "spiraltorch.fft_plan.v1";
        semantic_owner: "st-core::backend::spiralk_fft";
        semantic_backend: "rust";
        radix: number;
        tile_cols: number;
        segments: number;
        subgroup: boolean;
        workgroup_size: number;
        dispatches: WasmFftDispatch[];
        output_buffer: "primary" | "scratch";
    };

    export class WasmFftPlan {
        constructor(radix: number, tileCols: number, segments: number, subgroup: boolean);
        readonly radix: number;
        readonly tileCols: number;
        readonly segments: number;
        readonly subgroup: boolean;
        workgroupSize(): number;
        wgsl(): string;
        spiralkHint(): string;
        dispatchManifestJson(): string;
        dispatchManifestObject(): WasmFftDispatchManifest;
        toJson(): string;
        toObject(): WasmFftPlanObject;
        static fromJson(json: string): WasmFftPlan;
        static fromObject(value: unknown): WasmFftPlan;
    }

    export function auto_plan_fft(
        rows: number,
        cols: number,
        k: number,
        subgroup: boolean,
    ): WasmFftPlan | undefined;

    export function auto_fft_wgsl(
        rows: number,
        cols: number,
        k: number,
        subgroup: boolean,
    ): string | undefined;

    export function auto_fft_spiralk(
        rows: number,
        cols: number,
        k: number,
        subgroup: boolean,
    ): string | undefined;

    export function auto_fft_plan_json(
        rows: number,
        cols: number,
        k: number,
        subgroup: boolean,
    ): string | undefined;

    export function auto_fft_plan_object(
        rows: number,
        cols: number,
        k: number,
        subgroup: boolean,
    ): WasmFftPlanObject | undefined;

    export function fft_forward(buffer: Float32Array): Float32Array;
    export function fft_inverse(buffer: Float32Array): Float32Array;
    export function fft_forward_in_place(buffer: Float32Array): void;
    export function fft_inverse_in_place(buffer: Float32Array): void;

    export type LogLatticeWindow =
        | "rect"
        | "rectangular"
        | "none"
        | "hann"
        | "tukey"
        | "blackman";

    export type ComplexArrayPair = [Float32Array, Float32Array];

    export class WasmMellinEvalPlan {
        private constructor();
        static many(
            log_start: number,
            log_step: number,
            sValues: Float32Array,
        ): WasmMellinEvalPlan;
        static verticalLine(
            log_start: number,
            log_step: number,
            real: number,
            imagValues: Float32Array,
        ): WasmMellinEvalPlan;
        static mesh(
            log_start: number,
            log_step: number,
            realValues: Float32Array,
            imagValues: Float32Array,
        ): WasmMellinEvalPlan;
        readonly logStart: number;
        readonly logStep: number;
        len(): number;
        shape(): Uint32Array;
    }

    export class WasmMellinLogGrid {
        constructor(log_start: number, log_step: number, samples: Float32Array);
        static newWithWindow(
            log_start: number,
            log_step: number,
            samples: Float32Array,
            window: LogLatticeWindow,
            preserve_sum: boolean,
        ): WasmMellinLogGrid;
        static expDecay(
            log_start: number,
            log_step: number,
            len: number,
            window: LogLatticeWindow,
            preserve_sum: boolean,
        ): WasmMellinLogGrid;
        static expDecayScaled(
            log_start: number,
            log_step: number,
            len: number,
            rate: number,
            window: LogLatticeWindow,
            preserve_sum: boolean,
        ): WasmMellinLogGrid;
        readonly logStart: number;
        readonly logStep: number;
        len(): number;
        isEmpty(): boolean;
        samples(): Float32Array;
        weights(): Float32Array;
        support(): Float32Array;
        weightedSeries(): Float32Array;
        planMany(sValues: Float32Array): WasmMellinEvalPlan;
        planVerticalLine(real: number, imagValues: Float32Array): WasmMellinEvalPlan;
        planMesh(realValues: Float32Array, imagValues: Float32Array): WasmMellinEvalPlan;
        evaluatePlan(plan: WasmMellinEvalPlan): Float32Array;
        evaluatePlanStable(plan: WasmMellinEvalPlan): Float32Array;
        evaluatePlanWithDerivative(plan: WasmMellinEvalPlan): ComplexArrayPair;
        evaluatePlanWithDerivativeStable(plan: WasmMellinEvalPlan): ComplexArrayPair;
        evaluatePlanMagnitude(plan: WasmMellinEvalPlan): Float32Array;
        evaluatePlanLogMagnitude(plan: WasmMellinEvalPlan, epsilon: number): Float32Array;
        trainStepMatchGridPlan(
            plan: WasmMellinEvalPlan,
            target: WasmMellinLogGrid,
            lr: number,
        ): number;
        evaluate(s: Float32Array): Float32Array;
        evaluateStable(s: Float32Array): Float32Array;
        evaluateWithDerivative(s: Float32Array): ComplexArrayPair;
        evaluateWithDerivativeStable(s: Float32Array): ComplexArrayPair;
        evaluateMany(sValues: Float32Array): Float32Array;
        evaluateManyStable(sValues: Float32Array): Float32Array;
        evaluateManyWithDerivative(sValues: Float32Array): ComplexArrayPair;
        evaluateManyWithDerivativeStable(sValues: Float32Array): ComplexArrayPair;
        evaluateVerticalLine(real: number, imagValues: Float32Array): Float32Array;
        evaluateMesh(realValues: Float32Array, imagValues: Float32Array): Float32Array;
        evaluateMeshMagnitude(realValues: Float32Array, imagValues: Float32Array): Float32Array;
        evaluateMeshLogMagnitude(
            realValues: Float32Array,
            imagValues: Float32Array,
            epsilon: number,
        ): Float32Array;
        hilbertInnerProduct(other: WasmMellinLogGrid): Float32Array;
        hilbertNorm(): number;
    }

    export function mellin_exp_decay_samples(
        log_start: number,
        log_step: number,
        len: number,
    ): Float32Array;

    export function mellin_exp_decay_samples_scaled(
        log_start: number,
        log_step: number,
        len: number,
        rate: number,
    ): Float32Array;

    export class WasmFractalFieldGenerator {
        constructor(octaves: number, lacunarity: number, gain: number, iterations: number);
        readonly octaves: number;
        readonly lacunarity: number;
        readonly gain: number;
        readonly iterations: number;
        branchingField(logStart: number, logStep: number, len: number): Float32Array;
        probeObject(
            logStart: number,
            logStep: number,
            len: number,
            previewLen: number,
        ): FractalFieldProbe;
        probeJson(logStart: number, logStep: number, len: number, previewLen: number): string;
    }

    export function fractalFieldProbeObject(
        octaves: number,
        lacunarity: number,
        gain: number,
        iterations: number,
        logStart: number,
        logStep: number,
        len: number,
        previewLen: number,
    ): FractalFieldProbe;

    export function fractalFieldProbeJson(
        octaves: number,
        lacunarity: number,
        gain: number,
        iterations: number,
        logStart: number,
        logStep: number,
        len: number,
        previewLen: number,
    ): string;

    export class WasmLogZSeries {
        constructor(
            logStart: number,
            logStep: number,
            samples: Float32Array,
            window: LogZSeriesWindow,
            normalisation: LogZSeriesNormalisation,
        );
        len(): number;
        isEmpty(): boolean;
        readonly logStart: number;
        readonly logStep: number;
        readonly window: LogZSeriesWindow;
        readonly normalisation: LogZSeriesNormalisation;
        samples(): Float32Array;
        weights(): Float32Array;
        evaluateZ(z: Float32Array): Float32Array;
        evaluateManyZ(zValues: Float32Array): Float32Array;
        probeObject(zValues: Float32Array, previewLen: number): LogZSeriesProbe;
        probeJson(zValues: Float32Array, previewLen: number): string;
    }

    export function logZSeriesProbeObject(
        logStart: number,
        logStep: number,
        samples: Float32Array,
        window: LogZSeriesWindow,
        normalisation: LogZSeriesNormalisation,
        zValues: Float32Array,
        previewLen: number,
    ): LogZSeriesProbe;

    export function logZSeriesProbeJson(
        logStart: number,
        logStep: number,
        samples: Float32Array,
        window: LogZSeriesWindow,
        normalisation: LogZSeriesNormalisation,
        zValues: Float32Array,
        previewLen: number,
    ): string;

    export class WasmScaleStack {
        private constructor();
        static scalar(
            field: Float32Array,
            shape: Uint32Array,
            scales: Float32Array,
            threshold: number,
        ): WasmScaleStack;
        static semantic(
            embeddings: Float32Array,
            rows: number,
            dims: number,
            scales: Float32Array,
            threshold: number,
            metric: "euclidean" | "cosine",
        ): WasmScaleStack;
        readonly threshold: number;
        readonly mode: ScaleStackProbeMode;
        readonly sampleCount: number;
        samples(): Float32Array;
        persistence(): Float32Array;
        interfaceDensity(): number | undefined;
        moment(order: number): number;
        boundaryDimension(ambientDim: number, window: number): number | undefined;
        coherenceBreakScale(level: number): number | undefined;
        coherenceProfile(levels: Float32Array): Float32Array;
        toObject(ambientDim: number, dimensionWindow: number, levels: Float32Array): ScaleStackProbe;
        toJson(ambientDim: number, dimensionWindow: number, levels: Float32Array): string;
    }

    export interface WasmTunerRecord {
        rows_min?: number | null;
        rows_max?: number | null;
        cols_min?: number;
        cols_max?: number;
        k_min?: number;
        k_max?: number;
        subgroup?: boolean | null;
        algo_topk?: number;
        ctile?: number;
        rank_tile?: number | null;
        wg?: number;
        kl?: number;
        ch?: number;
        mode_midk?: number;
        mode_bottomk?: number;
        tile_cols?: number;
        radix?: number;
        segments?: number;
        use_2ce?: boolean;
    }

    export interface WasmTunerChoice {
        use_2ce: boolean;
        wg: number;
        kl: number;
        ch: number;
        algo_topk: number;
        ctile: number;
        rank_tile?: number | null;
        mode_midk: number;
        mode_bottomk: number;
        tile_cols: number;
        radix: number;
        segments: number;
    }

    export type ResolvedFftPlanReport = {
        plan: WasmFftPlanObject;
        overrideApplied: boolean;
        heuristicUsed: boolean;
        source: "override" | "heuristic" | "fallback";
    };

    export class WasmTuner {
        constructor(json?: string | null);
        static fromObject(value: unknown): WasmTuner;
        loadJson(json: string): void;
        loadObject(value: unknown): void;
        mergeJson(json: string): void;
        mergeObject(value: unknown): void;
        len(): number;
        recordAt(index: number): WasmTunerRecord | undefined;
        findRecord(
            rows: number,
            cols: number,
            k: number,
            subgroup: boolean,
        ): WasmTunerRecord | undefined;
        isEmpty(): boolean;
        clear(): void;
        push(record: WasmTunerRecord): void;
        replaceIndex(index: number, record: WasmTunerRecord): boolean;
        removeIndex(index: number): WasmTunerRecord | undefined;
        removeRecord(
            rows: number,
            cols: number,
            k: number,
            subgroup: boolean,
        ): WasmTunerRecord | undefined;
        toJson(): string;
        records(): WasmTunerRecord[];
        toObject(): WasmTunerRecord[];
        choose(
            rows: number,
            cols: number,
            k: number,
            subgroup: boolean,
        ): WasmTunerChoice | undefined;
        planFft(
            rows: number,
            cols: number,
            k: number,
            subgroup: boolean,
        ): WasmFftPlan | undefined;
        planFftJson(
            rows: number,
            cols: number,
            k: number,
            subgroup: boolean,
        ): string | undefined;
        planFftObject(
            rows: number,
            cols: number,
            k: number,
            subgroup: boolean,
        ): WasmFftPlanObject | undefined;
        planFftWithFallback(
            rows: number,
            cols: number,
            k: number,
            subgroup: boolean,
        ): WasmFftPlan;
        planFftWithFallbackJson(
            rows: number,
            cols: number,
            k: number,
            subgroup: boolean,
        ): string;
        planFftWithFallbackObject(
            rows: number,
            cols: number,
            k: number,
            subgroup: boolean,
        ): WasmFftPlanObject;
        planFftResolution(
            rows: number,
            cols: number,
            k: number,
            subgroup: boolean,
        ): ResolvedWasmFftPlan;
        planFftResolutionJson(
            rows: number,
            cols: number,
            k: number,
            subgroup: boolean,
        ): string;
        planFftResolutionObject(
            rows: number,
            cols: number,
            k: number,
            subgroup: boolean,
        ): ResolvedFftPlanReport;
        planFftReport(
            rows: number,
            cols: number,
            k: number,
            subgroup: boolean,
        ): ResolvedFftPlanReport;
    }

    export enum WasmFftPlanSource {
        Override = 0,
        Heuristic = 1,
        Fallback = 2,
    }

    export class ResolvedWasmFftPlan {
        private constructor();
        readonly plan: WasmFftPlan;
        readonly overrideApplied: boolean;
        readonly heuristicUsed: boolean;
        readonly source: WasmFftPlanSource;
        toJson(): string;
        toObject(): ResolvedFftPlanReport;
        static fromJson(json: string): ResolvedWasmFftPlan;
        static fromObject(value: unknown): ResolvedWasmFftPlan;
    }

    export function baseChoice(
        rows: number,
        cols: number,
        k: number,
        subgroup: boolean,
    ): WasmTunerChoice;

    export type CobolInitiatorType = "human" | "model" | "automation";

    export interface CobolInitiator {
        type: CobolInitiatorType;
        name: string;
        persona?: string;
        revision?: string;
        contact?: string;
        notes?: string[];
    }

    export interface CobolMqRoute {
        manager: string;
        queue: string;
        commit?: string;
    }

    export interface CobolCicsRoute {
        transaction: string;
        program?: string;
        channel?: string;
    }

    export interface CobolNarratorPayload {
        curvature: number;
        temperature: number;
        encoder: string;
        locale?: string;
        coefficients?: number[];
    }

    export interface CobolMetadata {
        tags?: string[];
        annotations?: string[];
        extra?: unknown;
    }

    export interface CobolDatasetRoute {
        dataset: string;
        member?: string;
        disposition?: string;
        volume?: string;
        record_format?: string;
        record_length?: number;
        block_size?: number;
        data_class?: string;
        management_class?: string;
        storage_class?: string;
        space_primary?: number;
        space_secondary?: number;
        space_unit?: string;
        directory_blocks?: number;
        dataset_type?: string;
        like_dataset?: string;
        organization?: string;
        key_length?: number;
        key_offset?: number;
        control_interval_size?: number;
        share_options_cross_region?: number;
        share_options_cross_system?: number;
        reuse?: boolean;
        log?: boolean;
        unit?: string;
        unit_count?: number;
        average_record_unit?: string;
        catalog_behavior?: string;
        retention_period?: number;
        release_space?: boolean;
        erase_on_delete?: boolean;
        expiration_date?: string;
    }

    export interface CobolRoutePlan {
        mq?: CobolMqRoute;
        cics?: CobolCicsRoute;
        dataset?: string | CobolDatasetRoute;
    }

    export interface CobolDispatchEnvelope {
        job_id: string;
        release_channel: string;
        created_at: string;
        initiators: CobolInitiator[];
        route: CobolRoutePlan;
        payload: CobolNarratorPayload;
        metadata: CobolMetadata;
    }

    export interface CobolPreviewDataset {
        dataset: string;
        member?: string;
        disposition?: string;
        volume?: string;
        record_format?: string;
        record_length?: number;
        block_size?: number;
        data_class?: string;
        management_class?: string;
        storage_class?: string;
        space_primary?: number;
        space_secondary?: number;
        space_unit?: string;
        directory_blocks?: number;
        dataset_type?: string;
        like_dataset?: string;
        organization?: string;
        key_length?: number;
        key_offset?: number;
        control_interval_size?: number;
        share_options_cross_region?: number;
        share_options_cross_system?: number;
        reuse?: boolean;
        log?: boolean;
        unit?: string;
        unit_count?: number;
        average_record_unit?: string;
        catalog_behavior?: string;
        retention_period?: number;
        release_space?: boolean;
        erase_on_delete?: boolean;
        expiration_date?: string;
    }

    export interface CobolPreviewEnvelope {
        job_id: string;
        curvature: number;
        temperature: number;
        coefficient_count: number;
        release_channel: string;
        dataset?: CobolPreviewDataset;
    }

    export class CobolDispatchPlanner {
        constructor(jobId: string, releaseChannel?: string | null);
        static fromJson(json: string): CobolDispatchPlanner;
        static fromObject(envelope: CobolDispatchEnvelope): CobolDispatchPlanner;
        setReleaseChannel(channel: string): void;
        setCreatedAt(timestamp: string): void;
        resetCreatedAt(): void;
        setNarratorConfig(
            curvature: number,
            temperature: number,
            encoder: string,
            locale?: string | null,
        ): void;
        setCoefficients(coefficients: Float32Array): void;
        addHumanInitiator(
            name: string,
            persona?: string | null,
            contact?: string | null,
            note?: string | null,
        ): void;
        addModelInitiator(
            name: string,
            revision?: string | null,
            persona?: string | null,
            note?: string | null,
        ): void;
        addAutomationInitiator(
            name: string,
            persona?: string | null,
            note?: string | null,
        ): void;
        clearInitiators(): void;
        setMqRoute(manager: string, queue: string, commitMode?: string | null): void;
        clearMqRoute(): void;
        setCicsRoute(
            transaction: string,
            program?: string | null,
            channel?: string | null,
        ): void;
        clearCicsRoute(): void;
        setDataset(dataset?: string | null): void;
        setDatasetMember(member?: string | null): void;
        setDatasetDisposition(disposition?: string | null): void;
        setDatasetVolume(volume?: string | null): void;
        setDatasetRecordFormat(recordFormat?: string | null): void;
        setDatasetRecordLength(recordLength?: number | null): void;
        setDatasetBlockSize(blockSize?: number | null): void;
        setDatasetDataClass(dataClass?: string | null): void;
        setDatasetManagementClass(managementClass?: string | null): void;
        setDatasetStorageClass(storageClass?: string | null): void;
        setDatasetSpacePrimary(spacePrimary?: number | null): void;
        setDatasetSpaceSecondary(spaceSecondary?: number | null): void;
        setDatasetSpaceUnit(spaceUnit?: string | null): void;
        setDatasetDirectoryBlocks(directoryBlocks?: number | null): void;
        setDatasetType(datasetType?: string | null): void;
        setDatasetLike(likeDataset?: string | null): void;
        setDatasetOrganization(organization?: string | null): void;
        setDatasetKeyLength(keyLength?: number | null): void;
        setDatasetKeyOffset(keyOffset?: number | null): void;
        setDatasetControlIntervalSize(controlIntervalSize?: number | null): void;
        setDatasetShareOptionsCrossRegion(shareOptionsCrossRegion?: number | null): void;
        setDatasetShareOptionsCrossSystem(shareOptionsCrossSystem?: number | null): void;
        setDatasetReuse(reuse?: boolean | null): void;
        setDatasetLog(log?: boolean | null): void;
        setDatasetUnit(unit?: string | null): void;
        setDatasetUnitCount(unitCount?: number | null): void;
        setDatasetAverageRecordUnit(averageRecordUnit?: string | null): void;
        setDatasetCatalogBehavior(catalogBehavior?: string | null): void;
        setDatasetRetentionPeriod(retentionPeriod?: number | null): void;
        setDatasetReleaseSpace(releaseSpace?: boolean | null): void;
        setDatasetEraseOnDelete(eraseOnDelete?: boolean | null): void;
        setDatasetExpirationDate(expirationDate?: string | null): void;
        clearDataset(): void;
        clearRoute(): void;
        addTag(tag: string): void;
        addAnnotation(annotation: string): void;
        mergeMetadata(metadata: unknown): void;
        clearMetadata(): void;
        isValid(): boolean;
        validationIssues(): string[];
        loadJson(json: string): void;
        loadObject(envelope: CobolDispatchEnvelope): void;
        toObject(): CobolDispatchEnvelope;
        toJson(): string;
        toUint8Array(): Uint8Array;
        coefficientsAsBytes(): Uint8Array;
        readonly createdAt: string;
        mqRoute(): CobolMqRoute | undefined;
        cicsRoute(): CobolCicsRoute | undefined;
        toCobolPreview(): CobolPreviewEnvelope;
    }
}
