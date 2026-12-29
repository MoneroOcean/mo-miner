export {};

// Closed key sets keep optional properties exact without admitting arbitrary keys.
type OptionalFields<Keys extends string, Value> = Partial<Record<Keys, Value>>;
type NumericTuning = "cache_block" | "compact_workgroup" | "dag_chunk" | "dag_workgroup" | "intensity" |
  "k" | "m" | "n" | "prehash_workgroup" | "rank" | "scatter_workgroup" | "seed_blocks" | "seed_workgroup" |
  "slots" | "table_chunk" | "workgroup";

declare global {
  type UnknownRecord = Record<string, unknown>;

  interface GpuTuning extends OptionalFields<NumericTuning, number> {
    layout?: "auto" | "compact" | "full";
    search_mode?: "auto" | "cooperative" | "scalar";
    tile?: "auto" | "1x1" | "2x2" | "2x4" | "4x2" | "4x4" | "8x2";
  }

  interface DeviceEntry {
    device: string;
    processes: number;
    tuning: GpuTuning;
  }

  interface AlgoParam {
    backend: string;
    dev: string;
    perf: number | null;
    tuning: GpuTuning;
  }

  interface MsrSetting {
    mask: string;
    value: string;
  }

  interface PoolSocket extends NodeJS.EventEmitter {
    destroyed?: boolean;
    destroy(): unknown;
    write(data: string): unknown;
    getPeerCertificate?(): {fingerprint256?: string};
  }

  interface PoolMessage extends OptionalFields<
    "algo" | "body" | "clean_jobs" | "code" | "description" | "difficulty" | "error" | "id" | "input" |
    "jsonrpc" | "method" | "nonceprefix" | "params" | "result" | "__kaspa_timestamp" | "__kaspa_words", unknown> {}

  type PoolControl = {kind: "target" | "difficulty" | "extranonce", params: unknown[]};
  type ArrayPoolMessage = PoolMessage & {params: unknown[]};
  type BodyPoolMessage = PoolMessage & {body: UnknownRecord};
  type ObjectParamsPoolMessage = PoolMessage & {params: UnknownRecord};
  type ResultArrayPoolMessage = PoolMessage & {result: unknown[]};

  interface MiningJob extends
    OptionalFields<"backend" | "backend_request" | "blob" | "blob_hex" | "extra_nonce" | "extranonce2" |
      "header_hash" | "id" | "job_token" | "nicehash_mask" | "ntime" | "pearlhash_base_target" | "pre_pow" |
      "seed_hex" | "seed_hash" | "solution" | "submit_mode" | "target" | "xn", string>,
    OptionalFields<"batch_offset" | "batch_stride" | "difficulty" | "extra_nonce2_size" | "height" | "intensity" |
      "nonce1_len" | "noncebytes" | "nonceoffset" | "pearlhash_k" | "pearlhash_n" | "pearlhash_rank" |
      "proofsize" | "thread_id" | "thread_num", number>,
    OptionalFields<"job_id" | "nonce" | "nonce_slot" | "nonce_stride" | "pool_id" | "worker_id", string | number> {
    algo: string;
    dev: string;
    pearlhash_cert_version?: 3 | 4;
  }

  type PoolJob = Omit<Partial<MiningJob>, "algo" | "submit_mode"> & {
    algo?: string | null;
    /** Earlier jobs were invalidated or the clean flag was malformed. */
    clean_jobs?: boolean;
    nbits?: string;
    /** A V4 job's compact network target, validated but not mined against. */
    pearlhash_network_bits?: string;
    pearlhash_proof_encodings?: Array<"none" | "gzip">;
    retention_group?: string;
    submit_mode?: string | null;
    submit_result?: boolean;
    protocol?: string;
  };

  /** Job controls are scoped to the current connection and negotiated algorithm. */
  interface PoolJobState extends
    OptionalFields<"beam_difficulty" | "eth_difficulty" | "kaspa_difficulty" | "nexa_difficulty" |
      "pearlhash_difficulty" | "verthash_difficulty" | "extra_nonce2_size", number>,
    OptionalFields<"beam_nonceprefix" | "session_nonce" | "eth_target" | "extra_nonce" | "ironfish_target" |
      "ironfish_xn" | "kaspa_target" | "nexa_target" | "raven_target" | "stratum_target" |
      "xelis_extra_nonce" | "xelis_public_key" | "zelhash_target", string> {
    /** Epic waits for the next progpow job while a different algorithm owns the current block. */
    epic_off_turn?: string;
    pending_job?: PoolMessage;
    xelis_difficulty?: number | string;
  }

  interface PoolConfig extends
    Record<"is_keepalive" | "is_nicehash" | "is_tls" | "logged_in" | "pending_subscribe" |
      "pending_authorize" | "tls_verify" | "use_subscribe", boolean>,
    Record<"login" | "pass" | "tls_fingerprint" | "url" | "worker", string>,
    Record<"bad_shares" | "good_shares" | "last_connect_time" | "pending_submit_count" | "port", number>,
    OptionalFields<"first_job_timer" | "idle_timer" | "response_timer", NodeJS.Timeout>,
    OptionalFields<"extensions" | "requested_extensions" | "requested_algos", string[]>,
    OptionalFields<"pending_beam_login" | "pending_cortex_login" | "pending_cortex_work" |
      "negotiated_keepalive" | "negotiated_nicehash", boolean> {
    algo_params?: Record<string, AlgoParam>;
    donation_until?: number;
    job_algo?: string;
    job_state: PoolJobState;
    pending_controls?: Array<PoolControl & {algo: string}>;
    pending_beam_submit_ids?: Map<string, number>;
    pending_cortex_submit_ids?: Set<number>;
    pending_ironfish_submit_count?: number;
    inferred_protocol?: string;
    keepalive: NodeJS.Timeout | null;
    last_job: PoolJob | null;
    pearlhash_target_format: "base" | "jackpot";
    protocol: string | null;
    pending_retained_share?: {id: number, mode: string};
    /** Recent jobs eligible for an earlier-job submit, newest first. */
    retained_jobs?: PoolJob[];
    /** The connection rejected a share while an earlier-job share was pending. */
    retention_disabled?: boolean;
    socket: PoolSocket | null;
    worker_id?: string | number;
  }

  interface JobOptions extends Required<Pick<MiningJob, "backend" | "blob_hex" | "dev" | "height" | "seed_hex">>,
    Pick<MiningJob, "pearlhash_cert_version" | "nicehash_mask" | "nonce" | "noncebytes" | "nonceoffset" |
      "proofsize" | "target"> {
    algo: string | null;
    dev_request?: string;
  }

  interface PoolTimes extends Record<"close_wait" | "connect_throttle" | "donate_interval" | "donate_length" |
    "first_job_wait" | "keepalive" | "primary_reconnect" | "stats", number> {}

  interface MinerOptions {
    algo_params: Record<string, AlgoParam>;
    bench_algo_params: number;
    default_msrs: Record<string, MsrSetting>;
    gpu_tune: number;
    job: JobOptions;
    log_level: number;
    pool_ids: {active: number; donate: number | null; primary: number | null};
    pool_time: PoolTimes;
    pools: PoolConfig[];
    save_config: string;
  }

  interface ComputeCore {
    emit_to(type: string, value?: object): void;
    from: import("node:events").EventEmitter;
  }

  interface NativeCoreWorker {
    sendToCpp(name: string, payload: Record<string, string>): void;
  }

  interface NativeCoreModule {
    AsyncWorker: new(
      message: (name: string, value: unknown) => void,
      close: () => void,
      error: (error: Error) => void,
    ) => object;
    exitNow?(code: number): void;
    nvidiaComputeCapabilities?(): number[];
    displayAdapters?(): Array<{vendor: number, device: number, bus: number}>;
  }

  type NativeJob = MiningJob & {blob_hex: string};
  type LiveNativeJob = NativeJob & Required<Pick<MiningJob, "job_id" | "pool_id" | "target" | "worker_id" | "job_token">>;
  type WorkerJobCommand =
    | {job: LiveNativeJob; type: "job"}
    | {job: NativeJob; type: "bench" | "test"};
  type WorkerCommand = WorkerJobCommand | {type: "close" | "pause"};

  interface WorkerEvent {
    thread_id: number;
    type: string;
    value: UnknownRecord;
  }

  type WorkerMessageHandler = (message: WorkerEvent) => void;

  interface MinerTestState {
    result: string;
    result_hash_hex: string | null;
    thread_tested: number;
  }

  interface ShareResult {
    job_id: string | number;
    nonce: string;
  }

  interface WorkerResult extends ShareResult,
    OptionalFields<"commitment" | "edges" | "hash" | "header_hash" | "jackpot" | "mix_hash" | "plain_proof" |
      "adjustment_factor" | "solution", string> {
    job_token: string;
    pool_id: string;
    worker_id: string;
  }

  interface SubmitParams extends Pick<WorkerResult, "commitment" | "header_hash" | "job_id"> {
    id?: string | number;
    mixhash?: string;
    nonce: string | number;
    pow?: number[];
    result?: string;
  }

  var opt: MinerOptions;
}
