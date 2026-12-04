'use client';

import { useCallback, useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import {
  listExperiments,
  listExperimentRuns,
  getExperimentRunDetail,
} from '@/lib/api';
import {
  ExperimentRunDetail,
  ExperimentRunSummary,
  ExperimentSummary,
} from '@/types/api';
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  FlaskConical,
  FolderOpen,
  Layers,
  Loader2,
  RefreshCw,
  Search,
  Sparkles,
  XCircle,
} from 'lucide-react';
import { toast } from 'sonner';

function formatTimestamp(value?: string | null): string {
  if (!value) return '-';
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return value;
  return d.toLocaleString();
}

function formatDuration(seconds?: number | null): string {
  if (seconds === undefined || seconds === null || Number.isNaN(seconds)) {
    return '-';
  }
  const s = Math.max(0, Number(seconds));
  if (s < 60) return `${s.toFixed(2)}s`;
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${mins}m ${rem.toFixed(0)}s`;
}

function formatMetric(value?: number | null): string {
  if (value === undefined || value === null || Number.isNaN(value)) {
    return '-';
  }
  return Number(value).toFixed(4);
}

function RunStatusBadge({ status }: { status?: string | null }) {
  const norm = (status || 'UNKNOWN').toUpperCase();
  if (norm === 'FINISHED' || norm === 'COMPLETE' || norm === 'COMPLETED') {
    return (
      <Badge className="bg-emerald-600 text-white gap-1">
        <CheckCircle2 className="h-3 w-3" />
        {norm}
      </Badge>
    );
  }
  if (norm === 'RUNNING' || norm === 'SCHEDULED') {
    return (
      <Badge className="bg-blue-600 text-white gap-1">
        <Loader2 className="h-3 w-3 animate-spin" />
        {norm}
      </Badge>
    );
  }
  if (norm === 'FAILED' || norm === 'KILLED') {
    return (
      <Badge className="bg-rose-600 text-white gap-1">
        <XCircle className="h-3 w-3" />
        {norm}
      </Badge>
    );
  }
  if (norm === 'PRUNED') {
    return (
      <Badge variant="outline" className="border-amber-300 text-amber-700 bg-amber-50">
        PRUNED
      </Badge>
    );
  }
  return <Badge variant="secondary">{norm}</Badge>;
}

function RunKindBadge({ kind }: { kind?: string | null }) {
  if (kind === 'optuna_tuning') {
    return (
      <Badge
        variant="outline"
        className="border-violet-300 text-violet-700 bg-violet-50 gap-1"
      >
        <Sparkles className="h-3 w-3" />
        Optuna Study
      </Badge>
    );
  }
  if (kind === 'optuna_trial') {
    return (
      <Badge variant="outline" className="border-slate-300 text-slate-700">
        Optuna Trial
      </Badge>
    );
  }
  return (
    <Badge
      variant="outline"
      className="border-indigo-300 text-indigo-700 bg-indigo-50"
    >
      Baseline
    </Badge>
  );
}

export default function ExperimentsPage() {
  const [loading, setLoading] = useState(true);
  const [mlflowEnabled, setMlflowEnabled] = useState(true);
  const [mlflowAvailable, setMlflowAvailable] = useState(true);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [selectedExpId, setSelectedExpId] = useState<string | null>(null);
  const [searchTerm, setSearchTerm] = useState('');

  const [runsLoading, setRunsLoading] = useState(false);
  const [runs, setRuns] = useState<ExperimentRunSummary[]>([]);
  const [runsTotal, setRunsTotal] = useState(0);
  const [page, setPage] = useState(1);
  const pageSize = 20;
  const [includeTrials, setIncludeTrials] = useState(false);
  const [algorithmFilter, setAlgorithmFilter] = useState('');

  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [runDetailLoading, setRunDetailLoading] = useState(false);
  const [runDetail, setRunDetail] = useState<ExperimentRunDetail | null>(null);

  const fetchExperiments = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await listExperiments();
      setMlflowEnabled(res.mlflow_enabled);
      setMlflowAvailable(res.mlflow_available);
      setStatusMessage(res.message ?? null);
      setExperiments(res.experiments || []);

      if (res.experiments && res.experiments.length > 0) {
        setSelectedExpId((prev) =>
          prev && res.experiments.some((e) => e.experiment_id === prev)
            ? prev
            : res.experiments[0].experiment_id,
        );
      } else {
        setSelectedExpId(null);
        setRuns([]);
        setRunDetail(null);
      }
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : 'Failed to load experiments';
      setErrorMsg(msg);
      toast.error(msg);
    } finally {
      setLoading(false);
    }
  }, []);

  const fetchRuns = useCallback(
    async (
      expId: string,
      targetPage: number,
      showTrials: boolean,
      algo: string,
    ) => {
      setRunsLoading(true);
      try {
        const res = await listExperimentRuns(expId, {
          page: targetPage,
          page_size: pageSize,
          include_trials: showTrials,
          algorithm: algo.trim() || undefined,
        });
        setRuns(res.runs || []);
        setRunsTotal(res.total || 0);
      } catch (err) {
        const msg =
          err instanceof Error ? err.message : 'Failed to load experiment runs';
        toast.error(msg);
      } finally {
        setRunsLoading(false);
      }
    },
    [],
  );

  const fetchRunDetail = useCallback(async (runId: string) => {
    setSelectedRunId(runId);
    setRunDetailLoading(true);
    try {
      const detail = await getExperimentRunDetail(runId);
      setRunDetail(detail);
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : 'Failed to load run details';
      toast.error(msg);
    } finally {
      setRunDetailLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchExperiments();
  }, [fetchExperiments]);

  useEffect(() => {
    if (!selectedExpId) return;
    void fetchRuns(selectedExpId, page, includeTrials, algorithmFilter);
  }, [selectedExpId, page, includeTrials, algorithmFilter, fetchRuns]);

  const filteredExperiments = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    if (!q) return experiments;
    return experiments.filter(
      (exp) =>
        exp.name.toLowerCase().includes(q) ||
        exp.model_types.some((m) => m.toLowerCase().includes(q)) ||
        exp.dataset_uuids.some((d) => d.toLowerCase().includes(q)),
    );
  }, [experiments, searchTerm]);

  const selectedExperiment = useMemo(
    () =>
      experiments.find((e) => e.experiment_id === selectedExpId) || null,
    [experiments, selectedExpId],
  );

  const totalPages = Math.max(1, Math.ceil(runsTotal / pageSize));

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold tracking-tight text-gray-900 flex items-center gap-2.5">
            <FlaskConical className="h-7 w-7 text-indigo-600" />
            Experiments & Tracking
          </h1>
          <p className="text-muted-foreground mt-1 text-sm">
            Inspect MLflow experiments, baseline training runs, Optuna study
            trials, hyperparameters, metrics, and artifacts.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Link href="/models">
            <Button variant="outline" size="sm">
              Open Model Registry
            </Button>
          </Link>
          <Button
            variant="outline"
            size="sm"
            onClick={() => void fetchExperiments()}
            disabled={loading}
            className="gap-1.5"
          >
            <RefreshCw
              className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`}
            />
            Refresh
          </Button>
        </div>
      </div>

      {/* Status / Availability Banner */}
      {(!mlflowEnabled || !mlflowAvailable || statusMessage) && !loading && (
        <Card
          className={
            !mlflowEnabled || !mlflowAvailable
              ? 'border-amber-200 bg-amber-50/60'
              : 'border-indigo-100 bg-indigo-50/30'
          }
        >
          <CardContent className="py-3.5 flex items-start gap-3 text-sm">
            <AlertTriangle
              className={`h-5 w-5 shrink-0 mt-0.5 ${
                !mlflowEnabled || !mlflowAvailable
                  ? 'text-amber-600'
                  : 'text-indigo-600'
              }`}
            />
            <div>
              <div className="font-semibold text-gray-900">
                {!mlflowEnabled
                  ? 'MLflow Experiment Tracking is currently disabled'
                  : !mlflowAvailable
                  ? 'MLflow Tracking Server is unreachable'
                  : 'MLflow Tracking Status'}
              </div>
              <p className="text-muted-foreground text-xs mt-0.5">
                {statusMessage ||
                  'Set MLFLOW_ENABLED=true and start the MLflow tracking server to inspect live experiment runs.'}
              </p>
            </div>
          </CardContent>
        </Card>
      )}

      {errorMsg && (
        <Card className="border-rose-200 bg-rose-50/60">
          <CardContent className="py-3.5 text-sm text-rose-800">
            {errorMsg}
          </CardContent>
        </Card>
      )}

      {/* Main Content */}
      {loading ? (
        <Card>
          <CardContent className="py-12 flex flex-col items-center justify-center gap-2 text-muted-foreground">
            <Loader2 className="h-6 w-6 animate-spin text-indigo-600" />
            <span className="text-sm">Loading MLflow experiments...</span>
          </CardContent>
        </Card>
      ) : experiments.length === 0 ? (
        <Card>
          <CardContent className="py-14 text-center space-y-3">
            <FlaskConical className="h-10 w-10 text-muted-foreground mx-auto opacity-50" />
            <div className="font-semibold text-gray-800">
              No tracked experiments yet
            </div>
            <p className="text-sm text-muted-foreground max-w-md mx-auto">
              Train a baseline model or run Optuna tuning on one of your
              datasets while MLflow tracking is enabled to view runs here.
            </p>
            <Link href="/datasets">
              <Button size="sm" className="mt-2">
                Go to Datasets
              </Button>
            </Link>
          </CardContent>
        </Card>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left Panel: Experiments List */}
          <Card className="lg:col-span-4 h-fit">
            <CardHeader className="pb-3">
              <CardTitle className="text-base">
                Experiments ({filteredExperiments.length})
              </CardTitle>
              <CardDescription className="text-xs">
                Filter by name, algorithm, or dataset UUID.
              </CardDescription>
              <div className="relative mt-2">
                <Search className="h-3.5 w-3.5 text-muted-foreground absolute left-2.5 top-2.5" />
                <Input
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  placeholder="Filter experiments..."
                  className="pl-8 h-8 text-xs"
                />
              </div>
            </CardHeader>
            <CardContent className="space-y-2 max-h-[540px] overflow-y-auto">
              {filteredExperiments.map((exp) => {
                const isSelected = exp.experiment_id === selectedExpId;
                return (
                  <button
                    key={exp.experiment_id}
                    type="button"
                    onClick={() => {
                      setSelectedExpId(exp.experiment_id);
                      setPage(1);
                      setSelectedRunId(null);
                      setRunDetail(null);
                    }}
                    className={`w-full text-left p-3 rounded-lg border transition-colors ${
                      isSelected
                        ? 'border-indigo-500 bg-indigo-50/60'
                        : 'border-gray-200 hover:bg-gray-50'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="font-medium text-sm text-gray-900 break-all">
                        {exp.name}
                      </span>
                      <Badge variant="secondary" className="shrink-0 text-xs">
                        {exp.run_count} runs
                      </Badge>
                    </div>
                    <div className="mt-2 flex flex-wrap gap-1.5 text-xs text-muted-foreground">
                      {exp.best_metric_name &&
                        exp.best_metric_value !== null &&
                        exp.best_metric_value !== undefined && (
                          <span className="font-mono text-indigo-700 font-medium">
                            Best {exp.best_metric_name}:{' '}
                            {formatMetric(exp.best_metric_value)}
                          </span>
                        )}
                    </div>
                    <div className="mt-1.5 flex items-center justify-between text-[11px] text-muted-foreground">
                      <span>{exp.model_types.slice(0, 2).join(', ') || 'Models'}</span>
                      <span>{formatTimestamp(exp.latest_run_time)}</span>
                    </div>
                  </button>
                );
              })}
            </CardContent>
          </Card>

          {/* Right Panel: Runs Table & Selected Run Detail */}
          <div className="lg:col-span-8 space-y-6">
            <Card>
              <CardHeader className="pb-3 border-b">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <CardTitle className="text-base">
                      {selectedExperiment?.name || 'Experiment Runs'}
                    </CardTitle>
                    <CardDescription className="text-xs">
                      {runsTotal} total run(s)
                      {selectedExperiment?.dataset_uuids?.[0] && (
                        <>
                          {' '}
                          • Dataset{' '}
                          <Link
                            href={`/datasets/${selectedExperiment.dataset_uuids[0]}/profile`}
                            className="text-indigo-600 hover:underline font-mono"
                          >
                            {selectedExperiment.dataset_uuids[0].slice(0, 8)}...
                          </Link>
                        </>
                      )}
                    </CardDescription>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <Input
                      value={algorithmFilter}
                      onChange={(e) => {
                        setAlgorithmFilter(e.target.value);
                        setPage(1);
                      }}
                      placeholder="Filter algorithm..."
                      className="h-8 w-40 text-xs"
                    />
                    <Button
                      variant={includeTrials ? 'default' : 'outline'}
                      size="sm"
                      className="h-8 text-xs"
                      onClick={() => {
                        setIncludeTrials((v) => !v);
                        setPage(1);
                      }}
                    >
                      {includeTrials ? 'Showing Child Trials' : 'Show Child Trials'}
                    </Button>
                  </div>
                </div>
              </CardHeader>
              <CardContent className="pt-4">
                {runsLoading ? (
                  <div className="py-10 flex items-center justify-center gap-2 text-sm text-muted-foreground">
                    <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
                    Loading runs...
                  </div>
                ) : runs.length === 0 ? (
                  <div className="py-10 text-center text-sm text-muted-foreground">
                    No matching runs found in this experiment.
                  </div>
                ) : (
                  <>
                    <div className="rounded-md border overflow-x-auto">
                      <Table>
                        <TableHeader>
                          <TableRow>
                            <TableHead>Run</TableHead>
                            <TableHead>Kind</TableHead>
                            <TableHead>Algorithm</TableHead>
                            <TableHead>Primary Metric</TableHead>
                            <TableHead>Status</TableHead>
                            <TableHead>Duration</TableHead>
                          </TableRow>
                        </TableHeader>
                        <TableBody>
                          {runs.map((run) => {
                            const active = run.run_id === selectedRunId;
                            return (
                              <TableRow
                                key={run.run_id}
                                onClick={() => void fetchRunDetail(run.run_id)}
                                className={`cursor-pointer ${
                                  active ? 'bg-indigo-50/70' : 'hover:bg-gray-50'
                                }`}
                              >
                                <TableCell>
                                  <div className="font-medium text-sm text-gray-900">
                                    {run.run_name || run.run_id.slice(0, 10)}
                                  </div>
                                  <div className="text-[11px] font-mono text-muted-foreground">
                                    {run.run_id.slice(0, 12)}
                                  </div>
                                </TableCell>
                                <TableCell>
                                  <RunKindBadge kind={run.run_kind} />
                                </TableCell>
                                <TableCell className="text-xs">
                                  <div className="font-medium">
                                    {run.algorithm || '-'}
                                  </div>
                                  <div className="text-muted-foreground">
                                    {run.task_type || ''}
                                  </div>
                                </TableCell>
                                <TableCell className="font-mono text-xs">
                                  {run.primary_metric_name ? (
                                    <div>
                                      <span className="text-muted-foreground mr-1">
                                        {run.primary_metric_name}:
                                      </span>
                                      <span className="font-semibold text-indigo-700">
                                        {formatMetric(run.primary_metric_value)}
                                      </span>
                                    </div>
                                  ) : (
                                    '-'
                                  )}
                                </TableCell>
                                <TableCell>
                                  <RunStatusBadge status={run.status} />
                                </TableCell>
                                <TableCell className="text-xs font-mono text-muted-foreground">
                                  {formatDuration(run.duration_seconds)}
                                </TableCell>
                              </TableRow>
                            );
                          })}
                        </TableBody>
                      </Table>
                    </div>

                    {/* Pagination */}
                    {totalPages > 1 && (
                      <div className="flex items-center justify-between pt-3 text-xs text-muted-foreground">
                        <span>
                          Page {page} of {totalPages} ({runsTotal} runs)
                        </span>
                        <div className="flex gap-2">
                          <Button
                            variant="outline"
                            size="sm"
                            disabled={page <= 1}
                            onClick={() => setPage((p) => Math.max(1, p - 1))}
                          >
                            Previous
                          </Button>
                          <Button
                            variant="outline"
                            size="sm"
                            disabled={page >= totalPages}
                            onClick={() =>
                              setPage((p) => Math.min(totalPages, p + 1))
                            }
                          >
                            Next
                          </Button>
                        </div>
                      </div>
                    )}
                  </>
                )}
              </CardContent>
            </Card>

            {/* Run Detail Inspector */}
            {selectedRunId && (
              <Card className="border-indigo-200">
                <CardHeader className="pb-3 border-b bg-gray-50/50">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <CardTitle className="text-base flex items-center gap-2">
                        <Activity className="h-4 w-4 text-indigo-600" />
                        {runDetail?.run_name || selectedRunId.slice(0, 12)}
                        {runDetail && <RunKindBadge kind={runDetail.run_kind} />}
                      </CardTitle>
                      <CardDescription className="text-xs font-mono mt-0.5">
                        Run ID: {selectedRunId}
                      </CardDescription>
                    </div>
                    {runDetail?.registered_model_name && (
                      <Link href="/models">
                        <Badge className="bg-indigo-600 text-white hover:bg-indigo-700 cursor-pointer">
                          Registry: {runDetail.registered_model_name} v
                          {runDetail.registered_model_version}
                        </Badge>
                      </Link>
                    )}
                  </div>
                </CardHeader>
                <CardContent className="pt-4">
                  {runDetailLoading || !runDetail ? (
                    <div className="py-8 flex items-center justify-center gap-2 text-sm text-muted-foreground">
                      <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
                      Loading run details...
                    </div>
                  ) : (
                    <Tabs defaultValue="metrics">
                      <TabsList className="mb-4">
                        <TabsTrigger value="metrics">
                          Metrics & Summary
                        </TabsTrigger>
                        <TabsTrigger value="params">
                          Parameters ({Object.keys(runDetail.params).length})
                        </TabsTrigger>
                        {runDetail.child_trials.length > 0 && (
                          <TabsTrigger value="trials">
                            Optuna Trials ({runDetail.child_trials.length})
                          </TabsTrigger>
                        )}
                        <TabsTrigger value="artifacts">
                          Artifacts & Tags
                        </TabsTrigger>
                      </TabsList>

                      <TabsContent value="metrics" className="space-y-4">
                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                          {Object.entries(runDetail.metrics).map(([k, v]) => (
                            <div
                              key={k}
                              className="p-3 rounded-md border bg-white"
                            >
                              <div className="text-[11px] text-muted-foreground uppercase font-medium truncate">
                                {k}
                              </div>
                              <div className="text-lg font-bold font-mono text-gray-900 mt-0.5">
                                {formatMetric(v)}
                              </div>
                            </div>
                          ))}
                        </div>

                        {runDetail.tuning_summary && (
                          <div className="p-3.5 rounded-md border bg-violet-50/40 text-xs space-y-1">
                            <div className="font-semibold text-violet-900 flex items-center gap-1.5">
                              <Sparkles className="h-3.5 w-3.5" />
                              Optuna Study Summary
                            </div>
                            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1">
                              <div>
                                Metric:{' '}
                                <span className="font-mono font-semibold">
                                  {String(
                                    runDetail.tuning_summary.metric ?? '-',
                                  )}
                                </span>
                              </div>
                              <div>
                                Improved:{' '}
                                <span className="font-semibold">
                                  {runDetail.tuning_summary.improved
                                    ? 'Yes'
                                    : 'No (Baseline Retained)'}
                                </span>
                              </div>
                              <div>
                                Complete:{' '}
                                <span className="font-mono">
                                  {String(
                                    runDetail.tuning_summary.completed_trials ??
                                      '-',
                                  )}
                                </span>
                              </div>
                              <div>
                                Best Trial:{' '}
                                <span className="font-mono">
                                  #{String(runDetail.tuning_summary.best_trial ?? '-')}
                                </span>
                              </div>
                            </div>
                          </div>
                        )}
                      </TabsContent>

                      <TabsContent value="params">
                        {Object.keys(runDetail.params).length === 0 ? (
                          <div className="text-sm text-muted-foreground py-4">
                            No parameters recorded on this run.
                          </div>
                        ) : (
                          <div className="rounded-md border max-h-72 overflow-y-auto">
                            <Table>
                              <TableHeader>
                                <TableRow>
                                  <TableHead>Parameter</TableHead>
                                  <TableHead>Value</TableHead>
                                </TableRow>
                              </TableHeader>
                              <TableBody>
                                {Object.entries(runDetail.params).map(
                                  ([key, val]) => (
                                    <TableRow key={key}>
                                      <TableCell className="font-mono text-xs font-medium">
                                        {key}
                                      </TableCell>
                                      <TableCell className="font-mono text-xs text-muted-foreground break-all">
                                        {val}
                                      </TableCell>
                                    </TableRow>
                                  ),
                                )}
                              </TableBody>
                            </Table>
                          </div>
                        )}
                      </TabsContent>

                      {runDetail.child_trials.length > 0 && (
                        <TabsContent value="trials">
                          <div className="rounded-md border max-h-80 overflow-y-auto">
                            <Table>
                              <TableHeader>
                                <TableRow>
                                  <TableHead>Trial</TableHead>
                                  <TableHead>State</TableHead>
                                  <TableHead>Objective Score</TableHead>
                                  <TableHead>Duration</TableHead>
                                  <TableHead>Sampled Params</TableHead>
                                </TableRow>
                              </TableHeader>
                              <TableBody>
                                {runDetail.child_trials.map((trial) => (
                                  <TableRow key={trial.run_id}>
                                    <TableCell className="font-mono text-xs font-semibold">
                                      #
                                      {trial.trial_number !== null &&
                                      trial.trial_number !== undefined
                                        ? trial.trial_number
                                        : '-'}
                                    </TableCell>
                                    <TableCell>
                                      <RunStatusBadge status={trial.state} />
                                    </TableCell>
                                    <TableCell className="font-mono text-xs">
                                      {formatMetric(trial.objective_score)}
                                    </TableCell>
                                    <TableCell className="font-mono text-xs text-muted-foreground">
                                      {formatDuration(trial.duration_seconds)}
                                    </TableCell>
                                    <TableCell className="font-mono text-[11px] text-muted-foreground max-w-xs truncate">
                                      {JSON.stringify(trial.params)}
                                    </TableCell>
                                  </TableRow>
                                ))}
                              </TableBody>
                            </Table>
                          </div>
                        </TabsContent>
                      )}

                      <TabsContent value="artifacts" className="space-y-4">
                        <div>
                          <h4 className="text-xs font-semibold uppercase text-muted-foreground mb-2 flex items-center gap-1.5">
                            <FolderOpen className="h-3.5 w-3.5" />
                            Logged Artifacts ({runDetail.artifacts.length})
                          </h4>
                          {runDetail.artifacts.length === 0 ? (
                            <div className="text-xs text-muted-foreground">
                              No artifacts listed for this run.
                            </div>
                          ) : (
                            <div className="flex flex-wrap gap-2">
                              {runDetail.artifacts.map((art) => (
                                <Badge
                                  key={art}
                                  variant="outline"
                                  className="font-mono text-xs"
                                >
                                  {art}
                                </Badge>
                              ))}
                            </div>
                          )}
                        </div>

                        <div>
                          <h4 className="text-xs font-semibold uppercase text-muted-foreground mb-2 flex items-center gap-1.5">
                            <Layers className="h-3.5 w-3.5" />
                            Lineage Tags
                          </h4>
                          <div className="p-3 rounded-md border bg-gray-50 font-mono text-xs max-h-48 overflow-y-auto space-y-1">
                            {Object.entries(runDetail.tags).map(([k, v]) => (
                              <div key={k} className="flex gap-2">
                                <span className="font-semibold text-gray-700">
                                  {k}:
                                </span>
                                <span className="text-muted-foreground break-all">
                                  {v}
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>

                        <div className="flex items-center gap-4 text-xs text-muted-foreground pt-1">
                          <span className="flex items-center gap-1">
                            <Clock className="h-3.5 w-3.5" />
                            Start: {formatTimestamp(runDetail.start_time)}
                          </span>
                          <span>
                            End: {formatTimestamp(runDetail.end_time)}
                          </span>
                        </div>
                      </TabsContent>
                    </Tabs>
                  )}
                </CardContent>
              </Card>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
