import { useQuery } from '@tanstack/react-query';

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') ?? '/api';

async function apiGet<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { Accept: 'application/json' },
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => '');
    throw new Error(`API ${res.status} on ${path}${detail ? `: ${detail.slice(0, 140)}` : ''}`);
  }
  return (await res.json()) as T;
}

async function apiPost<TReq, TRes>(path: string, body: TReq): Promise<TRes> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => '');
    throw new Error(`API ${res.status} on ${path}${detail ? `: ${detail.slice(0, 140)}` : ''}`);
  }
  return (await res.json()) as TRes;
}

/* ============================================================================
 * TYPED API SCHEMAS (1:1 with FastAPI /artifacts endpoints)
 * ========================================================================== */

export interface HealthResponse {
  status: string;
  demo_pack_mode: boolean;
  live_inference_runs: string[];
  artifacts_size_mb: number;
  num_featured_runs: number;
}

export interface SymbolPaletteItem {
  symbol_id: number;
  glyph: string;
  name: string;
  is_eos: boolean;
  oklch_hue: number;
  oklch_light: string;
  oklch_dark: string;
}

export interface OverviewResponse {
  headline: string;
  subheadline: string;
  stats: {
    num_games: number;
    num_methods: number;
    num_sanity_baselines: number;
    primary_seeds_tier_a: number;
    primary_seeds_tier_b: number;
    optuna_trials_run: number;
    total_trained_runs: number;
    best_tier_a_heldout_acc: number;
    winner_tier_a_heldout_acc: number;
    best_tier_a_topsim: number;
    best_tier_a_bosdis: number;
    best_community_crossplay: number;
    best_tier_b_unseen_species_acc: number;
    tier_b_continuous_upper_bound: number;
    best_game2_success: number;
    best_game2_topsim: number;
  };
  headline_finding: {
    verdict: string;
    winner_method: string;
    bullets: string[];
  };
  default_featured_run_id: string;
  symbol_palette: SymbolPaletteItem[];
}

export interface RunSummaryMetrics {
  train_acc: number;
  val_acc: number;
  test_acc: number;
  topsim: number;
  embedding_topsim: number | null;
  posdis: number;
  bosdis: number;
  composite_structure: number;
  message_entropy_bits: number;
  vocab_usage: number;
  distinct_messages: number;
  homonymy: number;
  mean_length: number;
  zeroed_acc?: number;
  shuffled_acc?: number;
  comm_gain?: number;
}

export interface RunListItem {
  run_id: string;
  title: string;
  game: 'referential' | 'navigation';
  tier: 'tier_a' | 'tier_b' | 'gridworld';
  method: string;
  vocab_size: number;
  max_len: number;
  num_candidates: number;
  has_live_weights: boolean;
  num_checkpoints: number;
  summary: RunSummaryMetrics;
}

export interface PaginatedRunsResponse {
  total: number;
  offset: number;
  limit: number;
  items: RunListItem[];
}

export interface SymbolLegendEntry {
  symbol_id: number;
  glyph: string;
  name: string;
  is_eos: boolean;
  oklch_hue: number;
  oklch_light: string;
  oklch_dark: string;
  utterance_frequency: number;
  total_count: number;
  position_distribution?: number[];
  dominant_position: number | null;
  top_attribute: string | null;
  top_value: string | null;
  mi_bits: number;
  all_attribute_mi_bits?: Record<string, number>;
  precision?: number;
  lift?: number;
  summary: string;
}

export interface CheckpointMeta {
  checkpoint_id: string;
  step_index: number;
  step_label: string;
  metrics: {
    val_acc: number;
    topsim: number;
    posdis: number;
    bosdis: number;
    composite_structure: number;
    vocab_usage: number;
    distinct_messages: number;
    homonymy: number;
  };
}

export interface RunDetailResponse {
  run_id: string;
  title: string;
  game: 'referential' | 'navigation';
  tier: 'tier_a' | 'tier_b' | 'gridworld';
  method: string;
  vocab_size: number;
  max_len: number;
  num_candidates: number;
  use_eos: boolean;
  has_live_weights: boolean;
  summary: RunSummaryMetrics;
  checkpoints: CheckpointMeta[];
  symbol_legend: SymbolLegendEntry[];
}

export interface LanguageObjectRow {
  item_id: number;
  label: string;
  attributes: Record<string, string>;
  factors: number[];
  message: number[];
}

export interface LanguageCheckpointResponse {
  run_id: string;
  checkpoint_id: string;
  step_index: number;
  step_label: string;
  vocab_size: number;
  max_len: number;
  metrics: CheckpointMeta['metrics'];
  mi_matrix: number[][];
  attribute_names: string[];
  message_meaning_matrix: {
    row_labels: string[];
    dominant_symbol_grid: number[][];
    dominant_prob_grid: number[][];
    prob_tensor: number[][][];
  };
  objects: LanguageObjectRow[];
  symbol_legend: SymbolLegendEntry[];
}

export interface EpisodeCandidateCard {
  slot: number;
  item_id: number;
  label: string;
  attributes: Record<string, string>;
  factors: number[];
  confidence: number;
  is_target?: boolean;
}

export interface GridworldLandmark {
  landmark_id: number;
  color: string;
  shape: string;
  pos: [number, number];
}

export interface GridworldWalkerState {
  walker_id: number;
  pos: [number, number];
  goal_landmark_id: number;
  done: boolean;
  success: boolean;
}

export interface GridworldFrame {
  grid_size: number;
  step: number;
  walls: [number, number][];
  landmarks: GridworldLandmark[];
  walkers: GridworldWalkerState[];
  message: number[];
  actions: string[];
  attention?: number[][];
}

export interface EpisodeItem {
  episode_id: number;
  game: 'referential' | 'navigation';
  split: string;
  correct: boolean;
  message: number[];
  effective_length: number;
  target_slot?: number;
  listener_choice?: number;
  candidates?: EpisodeCandidateCard[];
  num_walkers?: number;
  comm_mode?: string;
  walker_success?: boolean[];
  total_steps?: number;
  frames?: GridworldFrame[];
  reward_breakdown: {
    task_reward: number;
    length_penalty: number;
    entropy_bonus: number;
    total_reward: number;
  };
}

export interface PaginatedEpisodesResponse {
  run_id: string;
  game: 'referential' | 'navigation';
  total: number;
  offset: number;
  limit: number;
  items: EpisodeItem[];
}

export interface RewardPoint {
  step: number;
  generation?: number;
  train_acc: number;
  val_acc: number | null;
  task_reward: number;
  length_penalty: number;
  entropy_bonus: number;
  speaker_entropy: number;
  listener_entropy: number;
  mean_length: number;
  loss: number;
}

export interface PhaseMarker {
  step: number;
  kind: string;
  label: string;
}

export interface RewardTimelineResponse {
  run_id: string;
  title: string;
  game: string;
  method: string;
  curve: RewardPoint[];
  phase_markers: PhaseMarker[];
}

export interface LeaderboardEntry {
  benchmark: 'TierA_Symbolic' | 'TierB_CUB200' | 'Game2_Gridworld';
  method: string;
  num_seeds: number;
  test_acc_mean: number;
  test_acc_iqm: number;
  test_acc_ci_low: number;
  test_acc_ci_high: number;
  topsim_mean: number;
  topsim_ci_low: number;
  topsim_ci_high: number;
  posdis_mean: number;
  bosdis_mean: number;
  composite_structure_mean: number;
  cross_play_mean: number;
}

export interface PairedTestEntry {
  benchmark: string;
  reference_method: string;
  compared_method: string;
  mean_diff_ref_minus_comp: number;
  wilcoxon_statistic: number;
  p_value_raw: number;
  p_value_holm: number;
  significant_at_0_05: boolean;
}

export interface BaselineEntry {
  setting: string;
  baseline: string;
  train_acc?: number;
  val_acc?: number;
  test_acc: number;
  mean_return?: number;
  notes?: string;
}

export interface LeaderboardResponse {
  entries: LeaderboardEntry[];
  paired_tests: PairedTestEntry[];
  baselines: BaselineEntry[];
  selection: Record<string, unknown>;
  interpretability: Record<string, unknown>;
}

export interface AblationPoint {
  param_label: string;
  param_value: number;
  num_seeds: number;
  test_acc_mean: number;
  test_acc_std: number;
  topsim_mean: number;
  topsim_std: number;
  posdis_mean: number;
  bosdis_mean: number;
  vocab_usage_mean: number;
  cross_play_mean: number | null;
}

export interface AblationsResponse {
  sweeps: Record<string, AblationPoint[]>;
  available_sweeps: string[];
}

export interface CrossPlayMatrixBundle {
  title: string;
  description: string;
  matrix: number[][];
  self_play_mean: number;
  cross_play_mean: number;
  interoperability_ratio?: number;
  speaker_clarity?: number[];
  listener_flexibility?: number[];
}

export interface CrossPlayResponse {
  matrices: Record<string, CrossPlayMatrixBundle>;
  available_matrices: string[];
}

export interface PopulationSummaryItem {
  num_seeds: number;
  test_acc_mean: number;
  intra_pop_cross_play_mean: number;
  inter_seed_cross_play_mean: number;
  topsim_mean: number;
  posdis_mean: number;
  bosdis_mean: number;
}

export interface DialectPoint {
  condition: string;
  community_seed: number;
  speaker_index: number;
  agent_label: string;
  x: number;
  y: number;
}

export interface IteratedGenerationPoint {
  generation: number;
  test_acc_mean: number;
  topsim_mean: number;
  posdis_mean: number;
  bosdis_mean: number;
  inter_gen_acc_mean: number | null;
}

export interface PopulationsResponse {
  population_summary: Record<string, PopulationSummaryItem>;
  dialect_map: DialectPoint[];
  iterated_summary: Record<string, unknown>;
  iterated_timeline: Record<string, IteratedGenerationPoint[]>;
}

export interface PlaygroundCandidate {
  slot: number;
  item_id: number;
  label: string;
  attributes: Record<string, string>;
  factors: number[];
  confidence?: number;
}

export interface EnrichedMessageSymbol {
  position: number;
  symbol_id: number;
  glyph: string;
  is_eos: boolean;
  oklch_light: string;
  oklch_dark: string;
  top_attribute: string | null;
  top_value: string | null;
  summary: string;
}

export interface PlaygroundNextResponse {
  challenge_token: string;
  run_id: string;
  tier: string;
  live_inference: boolean;
  message: number[];
  symbols: EnrichedMessageSymbol[];
  candidates: PlaygroundCandidate[];
}

export interface PlaygroundAnswerResponse {
  correct: boolean;
  target_slot: number;
  chosen_slot: number;
  agent_choice: number;
  agent_correct: boolean;
  agent_confidences: number[];
  explanation: string;
}

export interface PlaygroundComposeResponse {
  run_id: string;
  live_inference: boolean;
  message: number[];
  symbols: EnrichedMessageSymbol[];
  picked_slot: number;
  candidates: PlaygroundCandidate[];
}

export interface MetricInfoEntry {
  id: string;
  name: string;
  short_name: string;
  range: string;
  higher_is_better: boolean;
  summary: string;
  pitfall: string;
  citation: string;
}

/* ============================================================================
 * TANSTACK QUERY HOOKS & IMPERATIVE CALLS
 * ========================================================================== */

export function useHealth() {
  return useQuery({
    queryKey: ['health'],
    queryFn: () => apiGet<HealthResponse>('/health'),
  });
}

export function useOverview() {
  return useQuery({
    queryKey: ['overview'],
    queryFn: () => apiGet<OverviewResponse>('/overview'),
  });
}

export function useRuns() {
  return useQuery({
    queryKey: ['runs'],
    queryFn: () => apiGet<PaginatedRunsResponse>('/runs?limit=50'),
  });
}

export function useRunDetail(runId: string) {
  return useQuery({
    queryKey: ['run-detail', runId],
    queryFn: () => apiGet<RunDetailResponse>(`/runs/${encodeURIComponent(runId)}`),
    enabled: Boolean(runId),
  });
}

export function useRunLanguage(runId: string, checkpointId: string | null) {
  const qs = checkpointId ? `?checkpoint=${encodeURIComponent(checkpointId)}` : '';
  return useQuery({
    queryKey: ['run-language', runId, checkpointId ?? 'latest'],
    queryFn: () =>
      apiGet<LanguageCheckpointResponse>(`/runs/${encodeURIComponent(runId)}/language${qs}`),
    enabled: Boolean(runId),
  });
}

export function useRunEpisodes(runId: string, split: string | null = null) {
  const qs = split && split !== 'all' ? `?limit=32&split=${encodeURIComponent(split)}` : '?limit=32';
  return useQuery({
    queryKey: ['run-episodes', runId, split ?? 'all'],
    queryFn: () =>
      apiGet<PaginatedEpisodesResponse>(`/runs/${encodeURIComponent(runId)}/episodes${qs}`),
    enabled: Boolean(runId),
  });
}

export function useRunReward(runId: string) {
  return useQuery({
    queryKey: ['run-reward', runId],
    queryFn: () => apiGet<RewardTimelineResponse>(`/runs/${encodeURIComponent(runId)}/reward`),
    enabled: Boolean(runId),
  });
}

export function useLeaderboard(benchmark?: string) {
  const qs = benchmark && benchmark !== 'all' ? `?benchmark=${encodeURIComponent(benchmark)}` : '';
  return useQuery({
    queryKey: ['leaderboard', benchmark ?? 'all'],
    queryFn: () => apiGet<LeaderboardResponse>(`/leaderboard${qs}`),
  });
}

export function useAblations() {
  return useQuery({
    queryKey: ['ablations'],
    queryFn: () => apiGet<AblationsResponse>('/ablations'),
  });
}

export function useCrossPlay() {
  return useQuery({
    queryKey: ['crossplay'],
    queryFn: () => apiGet<CrossPlayResponse>('/crossplay'),
  });
}

export function usePopulations() {
  return useQuery({
    queryKey: ['populations'],
    queryFn: () => apiGet<PopulationsResponse>('/populations'),
  });
}

export function useMetricsInfo() {
  return useQuery({
    queryKey: ['metrics-info'],
    queryFn: () => apiGet<{ metrics: MetricInfoEntry[] }>('/metrics-info'),
  });
}

export function fetchNextPlaygroundTask(runId: string, numCandidates = 4, seed?: number) {
  const params = new URLSearchParams({
    run_id: runId,
    num_candidates: String(numCandidates),
  });
  if (seed !== undefined) params.set('seed', String(seed));
  return apiGet<PlaygroundNextResponse>(`/playground/next?${params.toString()}`);
}

export function submitPlaygroundAnswer(challengeToken: string, chosenSlot: number) {
  return apiPost<{ challenge_token: string; chosen_slot: number }, PlaygroundAnswerResponse>(
    '/playground/answer',
    { challenge_token: challengeToken, chosen_slot: chosenSlot },
  );
}

export function composePlaygroundMessage(
  runId: string,
  message: number[],
  seed = 42,
  candidateIds?: number[],
) {
  return apiPost<
    { run_id: string; message: number[]; seed: number; candidate_ids?: number[] },
    PlaygroundComposeResponse
  >('/playground/message', {
    run_id: runId,
    message,
    seed,
    candidate_ids: candidateIds,
  });
}

/* ============================================================================
 * FORMATTING HELPERS (Tabular numbers)
 * ========================================================================== */

export function fmtPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return `${(val * 100).toFixed(digits)}%`;
}

export function fmtDec(val: number | null | undefined, digits = 3): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return val.toFixed(digits);
}

export function formatMethodName(raw: string): string {
  const map: Record<string, string> = {
    reinforce: 'M1 REINFORCE + Baseline',
    M1_REINFORCE: 'M1 REINFORCE + Baseline',
    gumbel: 'M2 Gumbel-Softmax ST',
    M2_Gumbel: 'M2 Gumbel-Softmax ST',
    M5_Pop_N4_Reset: 'M5 Population (N=4 + Resets)',
    M6_IteratedLearning: 'M6 Iterated Learning (B=320)',
    M6_IL_REINFORCE_B192: 'M6 Iterated REINFORCE (B=192)',
    M6_Iterated_B280: 'M6 Iterated Learning (B=280)',
    M3_IPPO_1W: 'M3 IPPO (1 Walker)',
    M3_MAPPO_1W: 'M3 MAPPO (1 Walker)',
    M3_MAPPO_1W_InitialComm: 'M3 MAPPO (Initial Comm)',
    M3_MAPPO_1W_ShapedAblation: 'M3 MAPPO (Shaped Ablation)',
    MAPPO_2W_Untargeted: 'M3 MAPPO (2W Untargeted)',
    M4_TarMAC_2W: 'M4 TarMAC Attention (2 Walkers)',
    M4_TarMAC_3W: 'M4 TarMAC Attention (3 Walkers)',
  };
  return map[raw] ?? raw.replace(/_/g, ' ');
}
