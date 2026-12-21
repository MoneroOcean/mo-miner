export {};

declare global {
  type UnknownRecord = Record<string, unknown>;

  interface GpuTuning {
    cache_block?: number;
    compact_workgroup?: number;
    dag_chunk?: number;
    dag_workgroup?: number;
    intensity?: number;
    k?: number;
    layout?: "auto" | "compact" | "full";
    m?: number;
    n?: number;
    prehash_workgroup?: number;
    rank?: number;
    scatter_workgroup?: number;
    search_mode?: "auto" | "cooperative" | "scalar";
    seed_blocks?: number;
    seed_workgroup?: number;
    slots?: number;
    table_chunk?: number;
    tile?: "auto" | "1x1" | "2x2" | "2x4" | "4x2" | "4x4" | "8x2";
    workgroup?: number;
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

  interface PoolMessage {
    algo?: unknown;
    body?: unknown;
    clean_jobs?: unknown;
    code?: unknown;
    description?: unknown;
    difficulty?: unknown;
    error?: unknown;
    id?: unknown;
    input?: unknown;
    jsonrpc?: unknown;
    method?: unknown;
    nonceprefix?: unknown;
    params?: unknown;
    result?: unknown;
    __kaspa_timestamp?: unknown;
    __kaspa_words?: unknown;
  }

  type PoolControl = {kind: "target" | "difficulty" | "extranonce", params: unknown[]};
  type ArrayPoolMessage = PoolMessage & {params: unknown[]};
  type BodyPoolMessage = PoolMessage & {body: UnknownRecord};
  type ObjectParamsPoolMessage = PoolMessage & {params: UnknownRecord};
  type ResultArrayPoolMessage = PoolMessage & {result: unknown[]};

  interface MiningJob {
    algo: string;
    backend?: string;
    backend_request?: string;
    blob?: string;
    blob_hex?: string;
    dev: string;
    difficulty?: number;
    extra_nonce?: string;
    extra_nonce2_size?: number;
    extranonce2?: string;
    header_hash?: string;
    id?: string;
    height?: number;
    intensity?: number;
    job_token?: string;
    job_id?: string | number;
    nicehash_mask?: string;
    nonce?: number | string;
    nonce_slot?: number | string;
    nonce_stride?: number | string;
    nonce1_len?: number;
    noncebytes?: number;
    nonceoffset?: number;
    ntime?: string;
    pearlhash_base_target?: string;
    pearlhash_cert_version?: 3 | 4;
    pearlhash_k?: number;
    pearlhash_n?: number;
    pearlhash_rank?: number;
    pre_pow?: string;
    pool_id?: number | string;
    proofsize?: number;
    seed_hex?: string;
    seed_hash?: string;
    solution?: string;
    submit_mode?: string;
    target?: string;
    thread_id?: number;
    thread_num?: number;
    worker_id?: string | number;
    xn?: string;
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
  interface PoolJobState {
    beam_difficulty?: number;
    beam_nonceprefix?: string;
    cortex_nonce?: string;
    eth_difficulty?: number;
    eth_target?: string;
    extra_nonce?: string;
    extra_nonce2_size?: number;
    pending_job?: PoolMessage;
    ironfish_target?: string;
    ironfish_xn?: string;
    kaspa_difficulty?: number;
    kaspa_target?: string;
    nexa_difficulty?: number;
    nexa_target?: string;
    pearlhash_difficulty?: number;
    raven_target?: string;
    stratum_target?: string;
    verthash_difficulty?: number;
    xelis_difficulty?: number | string;
    xelis_extra_nonce?: string;
    xelis_public_key?: string;
    zelhash_target?: string;
  }

  interface PoolConfig {
    algo_params?: Record<string, AlgoParam>;
    bad_shares: number;
    donation_until?: number;
    good_shares: number;
    extensions?: string[];
    requested_extensions?: string[];
    requested_algos?: string[];
    job_algo?: string;
    job_state: PoolJobState;
    pending_controls?: Array<PoolControl & {algo: string}>;
    pending_beam_login?: boolean;
    pending_beam_submit_ids?: Map<string, number>;
    pending_cortex_login?: boolean;
    pending_cortex_submit_ids?: Set<number>;
    pending_cortex_work?: boolean;
    pending_ironfish_submit_count?: number;
    first_job_timer?: NodeJS.Timeout;
    idle_timer?: NodeJS.Timeout;
    inferred_protocol?: string;
    is_keepalive: boolean;
    is_nicehash: boolean;
    is_tls: boolean;
    keepalive: NodeJS.Timeout | null;
    last_connect_time: number;
    last_job: PoolJob | null;
    logged_in: boolean;
    login: string;
    negotiated_keepalive?: boolean;
    negotiated_nicehash?: boolean;
    pass: string;
    pearlhash_target_format: "base" | "jackpot";
    pending_subscribe: boolean;
    pending_authorize: boolean;
    pending_submit_count: number;
    port: number;
    protocol: string | null;
    response_timer?: NodeJS.Timeout;
    pending_retained_share?: {id: number, mode: string};
    /** Recent jobs eligible for an earlier-job submit, newest first. */
    retained_jobs?: PoolJob[];
    /** The connection rejected a share while an earlier-job share was pending. */
    retention_disabled?: boolean;
    socket: PoolSocket | null;
    tls_verify: boolean;
    tls_fingerprint: string;
    url: string;
    use_subscribe: boolean;
    worker: string;
    worker_id?: string | number;
  }

  interface JobOptions {
    algo: string | null;
    backend: string;
    blob_hex: string;
    dev: string;
    dev_request?: string;
    height: number;
    pearlhash_cert_version?: 3 | 4;
    nicehash_mask?: string;
    nonce?: number | string;
    noncebytes?: number;
    nonceoffset?: number;
    proofsize?: number;
    seed_hex: string;
    target?: string;
  }

  interface PoolTimes {
    close_wait: number;
    connect_throttle: number;
    donate_interval: number;
    donate_length: number;
    first_job_wait: number;
    keepalive: number;
    primary_reconnect: number;
    stats: number;
  }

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
  type LiveNativeJob = NativeJob & {
    job_id: string | number;
    pool_id: string | number;
    target: string;
    worker_id: string | number;
    job_token: string;
  };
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

  interface WorkerResult {
    commitment?: string;
    edges?: string;
    hash?: string;
    header_hash?: string;
    jackpot?: string;
    job_token: string;
    job_id: string | number;
    mix_hash?: string;
    nonce: string;
    plain_proof?: string;
    adjustment_factor?: string;
    pool_id: string;
    solution?: string;
    worker_id: string;
  }

  interface SubmitParams {
    commitment?: string;
    header_hash?: string;
    id?: string | number;
    job_id: string | number;
    mixhash?: string;
    nonce: string | number;
    pow?: number[];
    result?: string;
  }

  var opt: MinerOptions;
}
