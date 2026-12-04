'use client';

import { useCallback, useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import {
  assignModelAlias,
  deleteModelAlias,
  getRegisteredModelDetail,
  listRegisteredModels,
} from '@/lib/api';
import {
  RegisteredModelDetail,
  RegisteredModelSummary,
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
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog';
import {
  AlertTriangle,
  Award,
  CheckCircle2,
  Cpu,
  History,
  Loader2,
  RefreshCw,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { toast } from 'sonner';

function formatTimestamp(value?: string | null): string {
  if (!value) return '-';
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return value;
  return d.toLocaleString();
}

function AliasBadge({ alias }: { alias: string }) {
  const norm = alias.toLowerCase();
  if (norm === 'champion') {
    return (
      <Badge className="bg-emerald-600 text-white gap-1">
        <Award className="h-3 w-3" />
        champion
      </Badge>
    );
  }
  if (norm === 'candidate') {
    return (
      <Badge className="bg-indigo-600 text-white gap-1">
        <Sparkles className="h-3 w-3" />
        candidate
      </Badge>
    );
  }
  if (norm === 'archived') {
    return (
      <Badge variant="outline" className="text-gray-600 border-gray-300">
        archived
      </Badge>
    );
  }
  return <Badge variant="secondary">{alias}</Badge>;
}

export default function ModelsRegistryPage() {
  const [loading, setLoading] = useState(true);
  const [mlflowEnabled, setMlflowEnabled] = useState(true);
  const [mlflowAvailable, setMlflowAvailable] = useState(true);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [models, setModels] = useState<RegisteredModelSummary[]>([]);
  const [searchTerm, setSearchTerm] = useState('');
  const [selectedModelName, setSelectedModelName] = useState<string | null>(
    null,
  );

  const [detailLoading, setDetailLoading] = useState(false);
  const [modelDetail, setModelDetail] =
    useState<RegisteredModelDetail | null>(null);
  const [actingKey, setActingKey] = useState<string | null>(null);

  const [championConfirmTarget, setChampionConfirmTarget] = useState<{
    modelName: string;
    version: string;
    currentChampion?: string | null;
  } | null>(null);

  const fetchModels = useCallback(async (keepSelectedName?: string | null) => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await listRegisteredModels();
      setMlflowEnabled(res.mlflow_enabled);
      setMlflowAvailable(res.mlflow_available);
      setStatusMessage(res.message ?? null);
      const list = res.models || [];
      setModels(list);

      if (list.length > 0) {
        const preferred =
          keepSelectedName && list.some((m) => m.name === keepSelectedName)
            ? keepSelectedName
            : list[0].name;
        setSelectedModelName(preferred);
      } else {
        setSelectedModelName(null);
        setModelDetail(null);
      }
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : 'Failed to load registered models';
      setErrorMsg(msg);
      toast.error(msg);
    } finally {
      setLoading(false);
    }
  }, []);

  const fetchModelDetail = useCallback(async (name: string) => {
    setDetailLoading(true);
    try {
      const detail = await getRegisteredModelDetail(name);
      setModelDetail(detail);
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : 'Failed to load model version history';
      toast.error(msg);
    } finally {
      setDetailLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchModels();
  }, [fetchModels]);

  useEffect(() => {
    if (!selectedModelName) return;
    void fetchModelDetail(selectedModelName);
  }, [selectedModelName, fetchModelDetail]);

  const handleAssignAlias = async (
    modelName: string,
    version: string,
    alias: string,
  ) => {
    const key = `${version}:${alias}`;
    setActingKey(key);
    try {
      const res = await assignModelAlias(modelName, version, alias);
      toast.success(res.message);
      await Promise.all([
        fetchModels(modelName),
        fetchModelDetail(modelName),
      ]);
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : 'Failed to assign model alias';
      toast.error(msg);
    } finally {
      setActingKey(null);
    }
  };

  const handleRemoveAlias = async (
    modelName: string,
    version: string,
    alias: string,
  ) => {
    const key = `remove:${version}:${alias}`;
    setActingKey(key);
    try {
      const res = await deleteModelAlias(modelName, version, alias);
      toast.success(res.message);
      await Promise.all([
        fetchModels(modelName),
        fetchModelDetail(modelName),
      ]);
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : 'Failed to remove model alias';
      toast.error(msg);
    } finally {
      setActingKey(null);
    }
  };

  const filteredModels = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    if (!q) return models;
    return models.filter(
      (m) =>
        m.name.toLowerCase().includes(q) ||
        (m.algorithm || '').toLowerCase().includes(q) ||
        (m.dataset_uuid || '').toLowerCase().includes(q),
    );
  }, [models, searchTerm]);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold tracking-tight text-gray-900 flex items-center gap-2.5">
            <Cpu className="h-7 w-7 text-indigo-600" />
            Model Registry
          </h1>
          <p className="text-muted-foreground mt-1 text-sm">
            Govern registered MLflow models, compare version lineage, and manage
            champion / candidate deployment aliases.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Link href="/experiments">
            <Button variant="outline" size="sm">
              View Experiments
            </Button>
          </Link>
          <Button
            variant="outline"
            size="sm"
            onClick={() => void fetchModels(selectedModelName)}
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

      {/* Availability Banner */}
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
                  ? 'MLflow Model Registry is currently disabled'
                  : !mlflowAvailable
                  ? 'MLflow Tracking Server is unreachable'
                  : 'Model Registry Status'}
              </div>
              <p className="text-muted-foreground text-xs mt-0.5">
                {statusMessage ||
                  'Enable MLflow and start the tracking server to manage registered models and aliases.'}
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
            <span className="text-sm">Loading registered models...</span>
          </CardContent>
        </Card>
      ) : models.length === 0 ? (
        <Card>
          <CardContent className="py-14 text-center space-y-3">
            <Cpu className="h-10 w-10 text-muted-foreground mx-auto opacity-50" />
            <div className="font-semibold text-gray-800">
              No registered models yet
            </div>
            <p className="text-sm text-muted-foreground max-w-md mx-auto">
              Train and finalize models on your datasets with MLflow enabled to
              register model versions and promote champions here.
            </p>
            <Link href="/datasets">
              <Button size="sm" className="mt-2">
                Go to Datasets
              </Button>
            </Link>
          </CardContent>
        </Card>
      ) : (
        <div className="space-y-6">
          {/* Registered Models Summary Table */}
          <Card>
            <CardHeader className="pb-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <CardTitle className="text-base">
                    Registered Models ({filteredModels.length})
                  </CardTitle>
                  <CardDescription className="text-xs">
                    Select a registered model below to inspect versions and
                    assign aliases.
                  </CardDescription>
                </div>
                <div className="relative w-64">
                  <Search className="h-3.5 w-3.5 text-muted-foreground absolute left-2.5 top-2.5" />
                  <Input
                    value={searchTerm}
                    onChange={(e) => setSearchTerm(e.target.value)}
                    placeholder="Filter models..."
                    className="pl-8 h-8 text-xs"
                  />
                </div>
              </div>
            </CardHeader>
            <CardContent>
              <div className="rounded-md border overflow-x-auto">
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Model Name</TableHead>
                      <TableHead>Algorithm</TableHead>
                      <TableHead>Latest Version</TableHead>
                      <TableHead>Champion</TableHead>
                      <TableHead>Aliases</TableHead>
                      <TableHead>Versions</TableHead>
                      <TableHead>Updated</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {filteredModels.map((model) => {
                      const active = model.name === selectedModelName;
                      return (
                        <TableRow
                          key={model.name}
                          onClick={() => setSelectedModelName(model.name)}
                          className={`cursor-pointer ${
                            active ? 'bg-indigo-50/70' : 'hover:bg-gray-50'
                          }`}
                        >
                          <TableCell className="font-mono text-xs font-semibold text-gray-900">
                            {model.name}
                          </TableCell>
                          <TableCell className="text-xs">
                            <div className="font-medium">
                              {model.algorithm || '-'}
                            </div>
                            <div className="text-muted-foreground">
                              {model.task_type || ''}
                            </div>
                          </TableCell>
                          <TableCell className="font-mono text-xs">
                            {model.latest_version
                              ? `v${model.latest_version}`
                              : '-'}
                          </TableCell>
                          <TableCell>
                            {model.champion_version ? (
                              <Badge className="bg-emerald-600 text-white font-mono">
                                v{model.champion_version}
                              </Badge>
                            ) : (
                              <span className="text-xs text-muted-foreground">
                                None
                              </span>
                            )}
                          </TableCell>
                          <TableCell>
                            <div className="flex flex-wrap gap-1">
                              {Object.entries(model.aliases || {}).map(
                                ([alias, ver]) => (
                                  <Badge
                                    key={alias}
                                    variant="outline"
                                    className="text-[11px] font-mono"
                                  >
                                    @{alias} → v{ver}
                                  </Badge>
                                ),
                              )}
                            </div>
                          </TableCell>
                          <TableCell className="font-mono text-xs">
                            {model.version_count}
                          </TableCell>
                          <TableCell className="text-xs text-muted-foreground">
                            {formatTimestamp(model.last_updated_timestamp)}
                          </TableCell>
                        </TableRow>
                      );
                    })}
                  </TableBody>
                </Table>
              </div>
            </CardContent>
          </Card>

          {/* Selected Model Versions & Alias Controls */}
          {selectedModelName && (
            <Card className="border-indigo-200">
              <CardHeader className="pb-3 border-b bg-gray-50/50">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <CardTitle className="text-lg flex items-center gap-2 font-mono">
                      <ShieldCheck className="h-5 w-5 text-indigo-600" />
                      {selectedModelName}
                    </CardTitle>
                    <CardDescription className="text-xs mt-1">
                      {modelDetail?.algorithm || 'Model'} (
                      {modelDetail?.task_type || 'Task'})
                      {modelDetail?.dataset_uuid && (
                        <>
                          {' '}
                          • Dataset{' '}
                          <Link
                            href={`/datasets/${modelDetail.dataset_uuid}/profile`}
                            className="text-indigo-600 hover:underline font-mono"
                          >
                            {modelDetail.dataset_uuid}
                          </Link>
                        </>
                      )}
                    </CardDescription>
                  </div>
                  <div className="flex items-center gap-2">
                    {modelDetail?.champion_version ? (
                      <Badge className="bg-emerald-600 text-white px-3 py-1">
                        <Award className="h-3.5 w-3.5 mr-1" />
                        Current Champion: v{modelDetail.champion_version}
                      </Badge>
                    ) : (
                      <Badge variant="outline" className="text-muted-foreground">
                        No Champion Assigned
                      </Badge>
                    )}
                  </div>
                </div>
              </CardHeader>
              <CardContent className="pt-4 space-y-6">
                {detailLoading || !modelDetail ? (
                  <div className="py-10 flex items-center justify-center gap-2 text-sm text-muted-foreground">
                    <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
                    Loading version history...
                  </div>
                ) : (
                  <>
                    <div className="rounded-md border overflow-x-auto">
                      <Table>
                        <TableHeader>
                          <TableRow>
                            <TableHead>Version</TableHead>
                            <TableHead>Aliases</TableHead>
                            <TableHead>Metrics</TableHead>
                            <TableHead>Run Lineage</TableHead>
                            <TableHead>Status</TableHead>
                            <TableHead className="text-right">
                              Governance Actions
                            </TableHead>
                          </TableRow>
                        </TableHeader>
                        <TableBody>
                          {modelDetail.versions.map((ver) => {
                            const isChampion =
                              ver.aliases.includes('champion');
                            const isCandidate =
                              ver.aliases.includes('candidate');
                            const topMetrics = Object.entries(
                              ver.metrics || {},
                            ).slice(0, 3);

                            return (
                              <TableRow key={ver.version}>
                                <TableCell className="font-mono font-semibold text-sm">
                                  v{ver.version}
                                </TableCell>
                                <TableCell>
                                  <div className="flex flex-wrap gap-1.5">
                                    {ver.aliases.length === 0 ? (
                                      <span className="text-xs text-muted-foreground">
                                        -
                                      </span>
                                    ) : (
                                      ver.aliases.map((alias) => (
                                        <span
                                          key={alias}
                                          className="inline-flex items-center gap-1"
                                        >
                                          <AliasBadge alias={alias} />
                                          <button
                                            type="button"
                                            title={`Remove @${alias} alias`}
                                            disabled={actingKey !== null}
                                            onClick={() =>
                                              void handleRemoveAlias(
                                                modelDetail.name,
                                                ver.version,
                                                alias,
                                              )
                                            }
                                            className="text-gray-400 hover:text-rose-600 p-0.5"
                                          >
                                            <Trash2 className="h-3 w-3" />
                                          </button>
                                        </span>
                                      ))
                                    )}
                                  </div>
                                </TableCell>
                                <TableCell className="text-xs font-mono">
                                  {topMetrics.length === 0 ? (
                                    '-'
                                  ) : (
                                    <div className="space-y-0.5">
                                      {topMetrics.map(([k, v]) => (
                                        <div key={k}>
                                          <span className="text-muted-foreground">
                                            {k}:{' '}
                                          </span>
                                          <span className="font-semibold">
                                            {Number(v).toFixed(4)}
                                          </span>
                                        </div>
                                      ))}
                                    </div>
                                  )}
                                </TableCell>
                                <TableCell className="text-xs font-mono text-muted-foreground">
                                  {ver.run_id ? ver.run_id.slice(0, 12) : '-'}
                                </TableCell>
                                <TableCell>
                                  <Badge
                                    variant="outline"
                                    className="text-emerald-700 border-emerald-200 bg-emerald-50 gap-1"
                                  >
                                    <CheckCircle2 className="h-3 w-3" />
                                    {ver.status}
                                  </Badge>
                                </TableCell>
                                <TableCell className="text-right">
                                  <div className="flex items-center justify-end gap-2">
                                    {!isCandidate && (
                                      <Button
                                        size="sm"
                                        variant="outline"
                                        className="h-7 text-xs"
                                        disabled={actingKey !== null}
                                        onClick={() =>
                                          void handleAssignAlias(
                                            modelDetail.name,
                                            ver.version,
                                            'candidate',
                                          )
                                        }
                                      >
                                        {actingKey ===
                                        `${ver.version}:candidate` ? (
                                          <Loader2 className="h-3 w-3 animate-spin" />
                                        ) : (
                                          'Set Candidate'
                                        )}
                                      </Button>
                                    )}
                                    {!isChampion && (
                                      <Button
                                        size="sm"
                                        className="h-7 text-xs bg-emerald-600 hover:bg-emerald-700 text-white"
                                        disabled={actingKey !== null}
                                        onClick={() =>
                                          setChampionConfirmTarget({
                                            modelName: modelDetail.name,
                                            version: ver.version,
                                            currentChampion:
                                              modelDetail.champion_version,
                                          })
                                        }
                                      >
                                        Promote Champion
                                      </Button>
                                    )}
                                  </div>
                                </TableCell>
                              </TableRow>
                            );
                          })}
                        </TableBody>
                      </Table>
                    </div>

                    {/* Promotion Audit History */}
                    {modelDetail.promotion_history.length > 0 && (
                      <div>
                        <h4 className="text-xs font-semibold uppercase text-muted-foreground mb-2 flex items-center gap-1.5">
                          <History className="h-3.5 w-3.5" />
                          Alias Governance Audit Log
                        </h4>
                        <div className="rounded-md border bg-white divide-y text-xs">
                          {modelDetail.promotion_history.map((evt, idx) => (
                            <div
                              key={`${evt.acted_at}-${idx}`}
                              className="px-3 py-2 flex flex-wrap items-center justify-between gap-2"
                            >
                              <div className="flex items-center gap-2">
                                <AliasBadge alias={evt.alias} />
                                <span>
                                  <strong className="font-mono">
                                    v{evt.version}
                                  </strong>{' '}
                                  {evt.action}
                                  {evt.previous_champion_version &&
                                    ` (replaced champion v${evt.previous_champion_version})`}
                                </span>
                              </div>
                              <span className="text-muted-foreground">
                                {formatTimestamp(evt.acted_at)}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </>
                )}
              </CardContent>
            </Card>
          )}
        </div>
      )}

      {/* Confirmation Dialog for Champion Promotion */}
      <AlertDialog
        open={championConfirmTarget !== null}
        onOpenChange={(open) => {
          if (!open) setChampionConfirmTarget(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              Promote v{championConfirmTarget?.version} to Champion?
            </AlertDialogTitle>
            <AlertDialogDescription>
              {championConfirmTarget?.currentChampion
                ? `Model "${championConfirmTarget.modelName}" currently has champion v${championConfirmTarget.currentChampion}. Promoting v${championConfirmTarget.version} will reassign the @champion alias to v${championConfirmTarget.version}.`
                : `Assign the @champion alias to "${championConfirmTarget?.modelName}" version v${championConfirmTarget?.version}.`}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              className="bg-emerald-600 hover:bg-emerald-700 text-white"
              onClick={() => {
                if (championConfirmTarget) {
                  void handleAssignAlias(
                    championConfirmTarget.modelName,
                    championConfirmTarget.version,
                    'champion',
                  );
                  setChampionConfirmTarget(null);
                }
              }}
            >
              Confirm Promotion
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
