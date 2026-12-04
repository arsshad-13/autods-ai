export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  environment: string;
  database: string;
}

export interface Dataset {
  id: number;
  uuid: string;
  original_filename: string;
  file_size: number;
  mime_type: string;
  extension: string;
  status: string; // 'uploaded', 'pending', 'profiling', 'completed', 'failed'
  error_message?: string | null;
  created_at: string;
  updated_at: string;

}

export interface DatasetListResponse {
  total: number;
  page: number;
  page_size: number;
  items: Dataset[];
}

export interface ColumnProfile {
  name: string;
  type: 'numeric' | 'categorical' | 'boolean' | 'datetime';
  missing_count: number;
  missing_percentage: number;
  cardinality: number;
  statistics: {
    mean?: number;
    median?: number;
    mode?: any;
    std?: number;
    var?: number;
    min?: number;
    max?: number;
    q1?: number;
    q3?: number;
    unique_values?: string[];
    most_frequent?: any;
  };
}

export interface DataQuality {
  score: number;
  level: 'Excellent' | 'Good' | 'Fair' | 'Poor';
  penalties: {
    missing_values: {
      penalty: number;
      percentage: number;
      count: number;
    };
    duplicate_rows: {
      penalty: number;
      percentage: number;
      count: number;
    };
    columns: {
      empty: { count: number; penalty: number };
      constant: { count: number; penalty: number };
      high_cardinality: { count: number; penalty: number };
    };
  };
}

export interface MlRecommendation {
  recommended_task: 'Classification' | 'Regression' | 'Clustering' | 'Time Series';
  recommended_target: string | null;
  confidence: number;
  explanation: {
    inferred_target: string | null;
    confidence: number;
    recommended_task: string;
    reasons: string[];
  };
}

export interface DatasetProfile {
  id: number;
  uuid: string;
  dataset_id: number;
  quality_score: number;
  quality_level: 'Excellent' | 'Good' | 'Fair' | 'Poor';
  recommended_task: 'Classification' | 'Regression' | 'Clustering' | 'Time Series';
  recommended_target: string | null;
  row_count: number;
  column_count: number;
  profile_data: {
    general: {
      row_count: number;
      column_count: number;
      memory_usage: number;
      column_types: {
        numeric: string[];
        categorical: string[];
        boolean: string[];
        datetime: string[];
      };
    };
    missing_values: {
      columns: Record<string, { count: number; percentage: number }>;
      total_missing_count: number;
      total_missing_percentage: number;
    };
    duplicates: {
      count: number;
      percentage: number;
    };
    columns: Record<string, ColumnProfile>;
    quality: DataQuality;
    ml_recommendation: MlRecommendation;
    preview: Record<string, any>[];
  };
  created_at: string;
  updated_at: string;
}

export interface RecommendationSchema {
  id: string;
  action: string;
  recommendation: string;
  reason: string;
  affected_columns: string[];
  estimated_impact: string;
}

export interface DatasetPreprocessingResponse {
  uuid: string;
  dataset_id: number;
  recommendations?: RecommendationSchema[];
  actions_applied?: RecommendationSchema[];
  processing_summary?: {
    messages?: string[];
    quality_before?: number;
    quality_after?: number;
  };
  clean_dataset_path?: string;
  quality_before?: number | Record<string, any>;
  quality_after?: number | Record<string, any>;
  processing_time?: number;
  status: 'NOT_GENERATED' | 'PLAN_GENERATED' | 'APPLYING' | 'COMPLETED' | 'FAILED';
  error_message?: string;
  created_at: string;
  updated_at: string;
}

export interface TuningTrialResult {
  trial_number: number;
  score: number | null;
  params: Record<string, any>;
  state: 'COMPLETE' | 'PRUNED' | 'FAIL' | string;
}

export interface TuningProgressResponse {
  model_uuid: string;
  dataset_uuid: string;
  algorithm: string;
  tuning_status: 'NOT_STARTED' | 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'FAILED' | string;
  completed_trials: number;
  total_trials: number;
  current_trial?: number | null;
  current_trial_score?: number | null;
  current_trial_state?: string | null;
  best_trial?: number | null;
  best_score?: number | null;
  best_params?: Record<string, any> | null;
  elapsed_seconds?: number | null;
  estimated_remaining_seconds?: number | null;
  progress_pct: number;
  trial_counts: {
    complete: number;
    pruned: number;
    fail: number;
  };
  tuning_metric?: string | null;
  tuning_improved?: boolean | null;
  tuning_error?: string | null;
}

export interface TrainedModelMetadata {
  dataset_uuid?: string;
  train_rows?: number;
  test_rows?: number;
  cv_score?: number | null;
  cv_score_std?: number | null;
  cv_method?: string;
  generalization_status?: string;
  overfitting_detected?: boolean;
  confusion_matrix?: number[][];
  dataset_size_warning?: string | null;
  leakage_checks?: {
    checks_passed?: boolean;
    warnings?: string[];
  };
  evaluation_method?: {
    split?: string;
    cv?: string;
    primary_metric?: string;
  };
  tuning_status?: 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'FAILED' | string;
  tuning_n_trials?: number;
  tuning_completed_trials?: number;
  tuning_total_trials?: number;
  tuning_current_trial?: number | null;
  tuning_current_trial_score?: number | null;
  tuning_current_trial_state?: string | null;
  tuning_best_trial?: number | null;
  tuning_best_score?: number | null;
  tuning_best_params?: Record<string, any> | null;
  tuning_metric?: string | null;
  tuning_duration?: number | null;
  tuning_elapsed_seconds?: number | null;
  tuning_estimated_remaining_seconds?: number | null;
  tuning_progress_pct?: number | null;
  tuning_trial_counts?: {
    complete: number;
    pruned: number;
    fail: number;
  } | null;
  tuning_improved?: boolean | null;
  tuning_baseline_score?: number | null;
  tuning_tuned_score?: number | null;
  tuning_all_trials?: TuningTrialResult[] | null;
  tuning_error?: string | null;
  mlflow_tracking_status?: string | null;
  mlflow_experiment_id?: string | null;
  mlflow_experiment_name?: string | null;
  mlflow_run_id?: string | null;
  mlflow_tuning_run_id?: string | null;
  mlflow_registered_model_name?: string | null;
  mlflow_model_version?: string | null;
  mlflow_model_uri?: string | null;
  mlflow_artifact_uri?: string | null;
  mlflow_aliases?: Record<string, string> | null;
  mlflow_tuning_status?: string | null;
  mlflow_last_error?: string | null;
  [key: string]: any;
}

export interface TrainedModel {
  id: number;
  uuid: string;
  dataset_id: number;
  name: string;
  algorithm: string;
  task_type: string;
  target_column: string;
  status: 'PENDING' | 'RUNNING' | 'COMPLETED' | 'FAILED';
  metrics?: Record<string, number>;
  hyperparameters?: Record<string, any>;
  metadata_info?: TrainedModelMetadata;
  training_duration?: number;
  is_best: boolean;
  error_message?: string;
  created_at: string;
  updated_at: string;
}

export interface ModelTrainingStartResponse {
  message: string;
  trained_models: TrainedModel[];
}

export interface ModelTrainingStatusResponse {
  message: string;
  /** NOT_STARTED | RUNNING | COMPLETED | FAILED */
  status: string;
  dataset_uuid: string;
  trained_models: TrainedModel[];
  error_message?: string | null;
}

// Phase 8 — MLflow Experiment Tracking & Model Registry
export interface ExperimentSummary {
  experiment_id: string;
  name: string;
  lifecycle_stage: string;
  run_count: number;
  latest_run_time?: string | null;
  model_types: string[];
  dataset_uuids: string[];
  best_metric_name?: string | null;
  best_metric_value?: number | null;
  latest_status?: string | null;
  tags: Record<string, string>;
}

export interface ExperimentListResponse {
  mlflow_enabled: boolean;
  mlflow_available: boolean;
  tracking_uri_configured: boolean;
  message?: string | null;
  experiments: ExperimentSummary[];
}

export interface ExperimentRunSummary {
  run_id: string;
  experiment_id: string;
  run_name?: string | null;
  run_kind: string;
  status: string;
  algorithm?: string | null;
  task_type?: string | null;
  target_column?: string | null;
  dataset_uuid?: string | null;
  model_uuid?: string | null;
  parent_run_id?: string | null;
  primary_metric_name?: string | null;
  primary_metric_value?: number | null;
  metrics: Record<string, number>;
  duration_seconds?: number | null;
  start_time?: string | null;
  end_time?: string | null;
  artifact_uri?: string | null;
}

export interface ExperimentRunListResponse {
  experiment_id: string;
  experiment_name: string;
  total: number;
  page: number;
  page_size: number;
  runs: ExperimentRunSummary[];
}

export interface TrialRunSummary {
  run_id: string;
  trial_number?: number | null;
  state: string;
  objective_score?: number | null;
  duration_seconds?: number | null;
  params: Record<string, string>;
}

export interface ExperimentRunDetail extends ExperimentRunSummary {
  params: Record<string, string>;
  tags: Record<string, string>;
  artifacts: string[];
  registered_model_name?: string | null;
  registered_model_version?: string | null;
  tuning_summary?: Record<string, any> | null;
  child_trials: TrialRunSummary[];
}

export interface PromotionEvent {
  alias: string;
  version: string;
  previous_champion_version?: string | null;
  action: string;
  acted_by_user_uuid?: string | null;
  acted_at: string;
}

export interface ModelVersionInfo {
  name: string;
  version: string;
  status: string;
  run_id?: string | null;
  source?: string | null;
  model_uri: string;
  description?: string | null;
  aliases: string[];
  tags: Record<string, string>;
  metrics: Record<string, number>;
  algorithm?: string | null;
  task_type?: string | null;
  dataset_uuid?: string | null;
  model_uuid?: string | null;
  creation_timestamp?: string | null;
  last_updated_timestamp?: string | null;
}

export interface RegisteredModelSummary {
  name: string;
  description?: string | null;
  algorithm?: string | null;
  task_type?: string | null;
  dataset_uuid?: string | null;
  model_uuid?: string | null;
  latest_version?: string | null;
  champion_version?: string | null;
  aliases: Record<string, string>;
  version_count: number;
  metrics: Record<string, number>;
  creation_timestamp?: string | null;
  last_updated_timestamp?: string | null;
}

export interface RegisteredModelListResponse {
  mlflow_enabled: boolean;
  mlflow_available: boolean;
  message?: string | null;
  models: RegisteredModelSummary[];
}

export interface RegisteredModelDetail {
  name: string;
  description?: string | null;
  algorithm?: string | null;
  task_type?: string | null;
  dataset_uuid?: string | null;
  model_uuid?: string | null;
  champion_version?: string | null;
  aliases: Record<string, string>;
  tags: Record<string, string>;
  creation_timestamp?: string | null;
  last_updated_timestamp?: string | null;
  versions: ModelVersionInfo[];
  promotion_history: PromotionEvent[];
}

export interface ModelVersionListResponse {
  model_name: string;
  champion_version?: string | null;
  versions: ModelVersionInfo[];
}

export interface AliasActionResponse {
  model_name: string;
  version: string;
  alias: string;
  action: string;
  previous_champion_version?: string | null;
  aliases: Record<string, string>;
  message: string;
}
