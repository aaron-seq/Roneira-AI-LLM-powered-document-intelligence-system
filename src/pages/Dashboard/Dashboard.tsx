import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
    Alert,
    Box,
    Button,
    Card,
    CardContent,
    Chip,
    Dialog,
    DialogActions,
    DialogContent,
    DialogContentText,
    DialogTitle,
    Grid,
    IconButton,
    LinearProgress,
    List,
    ListItem,
    ListItemButton,
    Skeleton,
    Stack,
    TextField,
    Tooltip,
    Typography,
} from '@mui/material';
import { alpha } from '@mui/material/styles';
import Article from '@mui/icons-material/Article';
import AutoAwesome from '@mui/icons-material/AutoAwesome';
import CheckCircle from '@mui/icons-material/CheckCircle';
import DeleteOutline from '@mui/icons-material/DeleteOutline';
import ErrorOutline from '@mui/icons-material/ErrorOutline';
import HourglassTop from '@mui/icons-material/HourglassTop';
import Memory from '@mui/icons-material/Memory';
import PieChart from '@mui/icons-material/PieChart';
import Refresh from '@mui/icons-material/Refresh';
import Schedule from '@mui/icons-material/Schedule';
import Storage from '@mui/icons-material/Storage';
import Timeline from '@mui/icons-material/Timeline';
import UploadFile from '@mui/icons-material/UploadFile';
import { useNavigate } from 'react-router-dom';
import toast from 'react-hot-toast';
import { apiClient } from '../../api/client';
import { deleteDocument, UNNAMED_DOCUMENT } from '../../api/documents';
import { palette } from '../../styles/palette';
import type { DocumentStatus } from '../../utils/documentStatus';
import { extractErrorMessage } from '../../utils/errors';
import {
    describeHealth,
    filterByName,
    formatFeedback,
    formatFileSize,
    getStatusMeta,
    healthProblems,
    listQueries,
    mergeListings,
    PAGE_SIZE,
    rangeLabel,
} from './indicators';


type StatusFilter = 'all' | DocumentStatus;

/** In place of a number that the server has not said. */
const UNKNOWN = '–';

interface DocumentListItem {
    document_id: string;
    status: DocumentStatus;
    progress?: number;
    message?: string | null;
    filename?: string | null;
    error?: string | null;
    page_count?: number | null;
    word_count?: number | null;
    chunk_count?: number;
    size_bytes?: number;
    embeddings_are_real?: boolean;
}

interface HealthComponent {
    status: string;
    detail?: string | null;
}

interface HealthResponse {
    status?: string;
    components?: Record<string, HealthComponent>;
}

interface DashboardMetrics {
    total_documents?: number;
    documents_by_status?: Record<string, number>;
    indexed_chunks?: number;
    total_words?: number;
    feedback?: {
        total: number;
        satisfaction_rate: number | null;
    };
    embeddings_are_real?: boolean;
    ai_enrichment_available?: boolean;
}

interface MetricCardProps {
    title: string;
    value: string | number;
    subValue?: string;
    icon: React.ReactNode;
    accentColor: string;
    loading?: boolean;
}

const MetricCard = ({ title, value, subValue, icon, accentColor, loading }: MetricCardProps) => (
    <Card
        sx={{
            height: '100%',
            position: 'relative',
            overflow: 'hidden',
            bgcolor: 'background.paper',
        }}
    >
        <Box
            sx={{
                position: 'absolute',
                top: 0,
                right: 0,
                width: 96,
                height: 96,
                background: accentColor,
                opacity: 0.08,
                borderRadius: '0 0 0 100%',
            }}
        />
        <CardContent sx={{ p: 3 }}>
            <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', mb: 2 }}>
                <Box
                    sx={{
                        p: 1.25,
                        borderRadius: 1.5,
                        bgcolor: alpha(accentColor, 0.12),
                        border: `1px solid ${alpha(accentColor, 0.25)}`,
                        display: 'inline-flex',
                    }}
                >
                    {icon}
                </Box>
            </Box>

            <Typography variant="body2" sx={{ color: 'text.secondary', fontWeight: 600, mb: 0.5 }}>
                {title}
            </Typography>

            {loading ? (
                <Skeleton variant="text" width={120} height={52} />
            ) : (
                <Box sx={{ display: 'flex', alignItems: 'baseline', gap: 1, flexWrap: 'wrap' }}>
                    <Typography
                        variant="h3"
                        sx={{
                            fontWeight: 700,
                            fontSize: '2.25rem',
                            color: accentColor,
                        }}
                    >
                        {value}
                    </Typography>
                    {subValue && (
                        <Typography variant="body2" sx={{ color: 'text.secondary' }}>
                            {subValue}
                        </Typography>
                    )}
                </Box>
            )}
        </CardContent>
    </Card>
);

const DistributionBar = ({
    label,
    value,
    color,
    count,
}: {
    label: string;
    value: number;
    color: string;
    /** Null when the server has not said it. */
    count: number | null;
}) => (
    <Box sx={{ mb: 2 }}>
        <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 0.75 }}>
            <Typography
                variant="caption"
                sx={{ fontWeight: 600, color: 'text.secondary', textTransform: 'uppercase' }}
            >
                {label}
            </Typography>
            <Typography variant="caption" sx={{ fontWeight: 600, color }}>
                {count === null ? UNKNOWN : `${count} docs`}
            </Typography>
        </Box>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
            {count !== null && (
                <LinearProgress
                    variant="determinate"
                    aria-label={label}
                    value={value}
                    sx={{
                        flex: 1,
                        height: 6,
                        borderRadius: 3,
                        bgcolor: palette.rule,
                        '& .MuiLinearProgress-bar': { bgcolor: color, borderRadius: 3 },
                    }}
                />
            )}
            <Typography
                variant="caption"
                sx={{ width: 38, ml: 'auto', textAlign: 'right', color: 'text.secondary' }}
            >
                {count === null ? UNKNOWN : `${Math.round(value)}%`}
            </Typography>
        </Box>
    </Box>
);

const STATUS_FILTER_OPTIONS: Array<{ value: StatusFilter; label: string }> = [
    { value: 'all', label: 'All' },
    { value: 'completed', label: 'Completed' },
    { value: 'processing', label: 'Processing' },
    { value: 'queued', label: 'Queued' },
    { value: 'failed', label: 'Failed' },
];

const Dashboard = () => {
    const navigate = useNavigate();
    /** Null until the first answer for the chosen status. */
    const [listing, setListing] = useState<{
        documents: DocumentListItem[];
        total: number;
    } | null>(null);
    const [rowCount, setRowCount] = useState(PAGE_SIZE);
    const [isLoadingMore, setIsLoadingMore] = useState(false);
    const [nameFilter, setNameFilter] = useState('');
    const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');

    const [health, setHealth] = useState<HealthResponse | null>(null);
    const [metrics, setMetrics] = useState<DashboardMetrics | null>(null);
    const [loading, setLoading] = useState(true);
    const [loadError, setLoadError] = useState<string | null>(null);

    const [deleteTarget, setDeleteTarget] = useState<DocumentListItem | null>(null);
    const [isDeleting, setIsDeleting] = useState(false);
    const fetchSeqRef = useRef(0);
    const isFetchingRef = useRef(false);
    const listHeadingRef = useRef<HTMLHeadingElement>(null);
    const loadMoreRef = useRef<HTMLButtonElement>(null);
    const rangeRef = useRef<HTMLSpanElement>(null);

    const fetchData = useCallback(async () => {
        const seq = fetchSeqRef.current + 1;
        fetchSeqRef.current = seq;
        isFetchingRef.current = true;
        try {
            // apiClient sends the bearer token; /health stays readable even when unauthenticated.
            const [docsRes, healthRes, metricsRes] = await Promise.allSettled([
                Promise.all(
                    listQueries(rowCount, statusFilter).map((params) =>
                        apiClient.get<{ documents?: DocumentListItem[]; total?: number }>(
                            '/documents',
                            { params },
                        ),
                    ),
                ),
                apiClient.get('/health'),
                apiClient.get('/dashboard/metrics'),
            ]);
            if (seq !== fetchSeqRef.current) return;

            if (docsRes.status === 'fulfilled') {
                const listed = mergeListings(docsRes.value.map((response) => response.data));
                const isComplete = listed.documents.length >= listed.total;
                if (isComplete && document.activeElement === loadMoreRef.current) {
                    // The last rows take the button away, and keyboard focus with it.
                    rangeRef.current?.focus();
                }
                setListing(listed);
                setLoadError(null);
            } else {
                setLoadError(extractErrorMessage(docsRes.reason, 'Failed to load documents.'));
            }

            setHealth(healthRes.status === 'fulfilled' ? healthRes.value.data : null);
            // A failed refresh keeps the last counts: zero would be a wrong answer.
            if (metricsRes.status === 'fulfilled') setMetrics(metricsRes.value.data);
        } catch (error) {
            if (seq !== fetchSeqRef.current) return;
            setLoadError(extractErrorMessage(error, 'Failed to refresh dashboard data.'));
        } finally {
            if (seq === fetchSeqRef.current) {
                isFetchingRef.current = false;
                setLoading(false);
                setIsLoadingMore(false);
            }
        }
    }, [rowCount, statusFilter]);

    useEffect(() => {
        fetchData();
        const intervalId = setInterval(() => {
            // Starting another would discard an answer that is only slow.
            if (!isFetchingRef.current) fetchData();
        }, 15000);
        return () => clearInterval(intervalId);
    }, [fetchData]);

    const showStatus = (status: StatusFilter) => {
        if (status === statusFilter) return;
        // Rows of the previous status must not stand under the new one.
        setListing(null);
        setLoadError(null);
        setRowCount(PAGE_SIZE);
        setStatusFilter(status);
    };

    const loadMore = () => {
        setIsLoadingMore(true);
        setRowCount((count) => count + PAGE_SIZE);
    };

    const handleConfirmDelete = async () => {
        if (!deleteTarget) return;
        setIsDeleting(true);
        try {
            const { alreadyGone } = await deleteDocument(deleteTarget.document_id);
            const name = deleteTarget.filename || UNNAMED_DOCUMENT;
            toast.success(alreadyGone ? `${name} was already deleted` : `Deleted ${name}`);
            setDeleteTarget(null);
            await fetchData();
            // The button that opened the dialog went with its row.
            listHeadingRef.current?.focus();
        } catch (error) {
            toast.error(extractErrorMessage(error, 'Could not delete this document.'));
        } finally {
            setIsDeleting(false);
        }
    };

    const loaded = listing?.documents ?? [];
    const documents = filterByName(loaded, nameFilter);
    const listedTotal = listing?.total ?? 0;
    const hasMore = loaded.length < listedTotal;
    const hasNoDocuments = listing !== null && listedTotal === 0 && statusFilter === 'all';
    const problems = healthProblems(health?.components);

    // Before the first answer there is no number to show, not even zero.
    const total = metrics?.total_documents ?? 0;
    const byStatus = metrics?.documents_by_status ?? {};
    const completedCount = byStatus.completed ?? 0;
    const processingCount = byStatus.processing ?? 0;
    const queuedCount = byStatus.queued ?? 0;
    const failedCount = byStatus.failed ?? 0;

    const feedbackRating = formatFeedback(metrics);
    const healthColor = health?.status === 'healthy' ? palette.moss : palette.oxide;

    const renderStatusIcon = (status: DocumentStatus) => {
        switch (status) {
            case 'completed':
                return <CheckCircle fontSize="small" color="success" />;
            case 'failed':
                return <ErrorOutline fontSize="small" color="error" />;
            case 'processing':
                return <HourglassTop fontSize="small" color="warning" />;
            case 'queued':
                return <Schedule fontSize="small" color="info" />;
            default:
                return <Article fontSize="small" color="primary" />;
        }
    };

    return (
        <Box sx={{ flexGrow: 1, p: { xs: 1, md: 2 }, minHeight: '100%' }}>
            {/* Header */}
            <Box
                sx={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: { xs: 'flex-start', sm: 'center' },
                    flexDirection: { xs: 'column', sm: 'row' },
                    gap: 2,
                    mb: 4,
                }}
            >
                <Box>
                    <Typography variant="h4" sx={{ fontWeight: 700, mb: 0.5, color: 'text.primary' }}>
                        Document overview
                    </Typography>
                    <Typography variant="body1" sx={{ color: 'text.secondary' }}>
                        Documents, answer feedback, and service availability
                    </Typography>
                </Box>
                <Box sx={{ display: 'flex', gap: 1.5, alignItems: 'center' }}>
                    <Button
                        variant="outlined"
                        startIcon={<UploadFile />}
                        onClick={() => navigate('/upload')}
                    >
                        Upload
                    </Button>
                    <Button
                        variant="contained"
                        color="primary"
                        startIcon={<AutoAwesome />}
                        onClick={() => navigate('/chat')}
                    >
                        Ask AI Assistant
                    </Button>
                    <Tooltip title="Refresh dashboard">
                        <IconButton
                            onClick={fetchData}
                            aria-label="Refresh dashboard"
                            sx={{
                                border: `1px solid ${palette.rule}`,
                                borderRadius: 1.5,
                                width: 40,
                                height: 40,
                            }}
                        >
                            <Refresh fontSize="small" />
                        </IconButton>
                    </Tooltip>
                </Box>
            </Box>

            {loadError && (
                <Alert severity="error" role="alert" sx={{ mb: 3 }}>
                    {loadError}
                </Alert>
            )}

            {/* Core Metrics Grid */}
            <Grid container spacing={3} sx={{ mb: 3 }}>
                <Grid item xs={12} sm={6} lg={4}>
                    <MetricCard
                        title="Documents"
                        value={metrics ? total : UNKNOWN}
                        subValue={metrics ? `${completedCount} completed` : undefined}
                        icon={<Storage sx={{ color: palette.ochre }} />}
                        accentColor={palette.ochre}
                        loading={loading}
                    />
                </Grid>
                <Grid item xs={12} sm={6} lg={4}>
                    <MetricCard
                        title="Positive answer feedback"
                        value={feedbackRating}
                        subValue={metrics?.feedback ? `${metrics.feedback.total} ratings` : undefined}
                        icon={<CheckCircle sx={{ color: palette.moss }} />}
                        accentColor={palette.moss}
                        loading={loading}
                    />
                </Grid>
                <Grid item xs={12} sm={6} lg={4}>
                    <MetricCard
                        title="Indexed chunks"
                        value={metrics ? (metrics.indexed_chunks ?? 0) : UNKNOWN}
                        subValue={
                            metrics
                                ? `${(metrics.total_words ?? 0).toLocaleString()} words`
                                : undefined
                        }
                        icon={<Memory sx={{ color: palette.slate }} />}
                        accentColor={palette.slate}
                        loading={loading}
                    />
                </Grid>
            </Grid>

            <Grid container spacing={3}>
                <Grid item xs={12} md={4}>
                    <Card sx={{ height: '100%' }}>
                        <CardContent sx={{ p: 3 }}>
                            <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 3 }}>
                                <Typography variant="h6" sx={{ fontWeight: 700, color: 'text.primary' }}>
                                    Index status
                                </Typography>
                                <PieChart sx={{ color: 'text.secondary' }} />
                            </Box>

                            <DistributionBar
                                label="Completed"
                                value={total > 0 ? (completedCount / total) * 100 : 0}
                                count={metrics && completedCount}
                                color={palette.moss}
                            />
                            <DistributionBar
                                label="Processing"
                                value={total > 0 ? (processingCount / total) * 100 : 0}
                                count={metrics && processingCount}
                                color={palette.amber}
                            />
                            <DistributionBar
                                label="Queued"
                                value={total > 0 ? (queuedCount / total) * 100 : 0}
                                count={metrics && queuedCount}
                                color={palette.slate}
                            />
                            <DistributionBar
                                label="Failed"
                                value={total > 0 ? (failedCount / total) * 100 : 0}
                                count={metrics && failedCount}
                                color={palette.oxide}
                            />

                            {metrics && (
                                <Stack direction="row" spacing={1} sx={{ mt: 2, flexWrap: 'wrap', gap: 1 }}>
                                    <Chip
                                        size="small"
                                        variant="outlined"
                                        color={metrics.embeddings_are_real ? 'success' : 'warning'}
                                        label={
                                            metrics.embeddings_are_real
                                                ? 'Semantic embeddings'
                                                : 'Keyword-only index'
                                        }
                                    />
                                    <Chip
                                        size="small"
                                        variant="outlined"
                                        color={metrics.ai_enrichment_available ? 'success' : 'warning'}
                                        label={
                                            metrics.ai_enrichment_available
                                                ? 'AI enrichment ready'
                                                : 'Extractive mode'
                                        }
                                    />
                                </Stack>
                            )}
                        </CardContent>
                    </Card>
                </Grid>

                <Grid item xs={12} md={8}>
                    <Grid container spacing={3}>
                        {/* System Status */}
                        <Grid item xs={12}>
                            <Card sx={{ borderColor: healthColor }}>
                                <CardContent
                                    sx={{
                                        p: 3,
                                        display: 'flex',
                                        alignItems: { xs: 'flex-start', sm: 'center' },
                                        justifyContent: 'space-between',
                                        flexDirection: { xs: 'column', sm: 'row' },
                                        gap: 2,
                                    }}
                                >
                                    <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
                                        <Box
                                            sx={{
                                                width: 12,
                                                height: 12,
                                                borderRadius: '50%',
                                                bgcolor: healthColor,
                                                flexShrink: 0,
                                            }}
                                        />
                                        <Box>
                                            <Typography variant="h6" sx={{ fontWeight: 700, color: 'text.primary' }}>
                                                {describeHealth(health?.status)}
                                            </Typography>
                                            <Typography variant="body2" sx={{ color: 'text.secondary' }}>
                                                Document and model service availability
                                            </Typography>
                                        </Box>
                                    </Box>
                                    <Box sx={{ display: 'flex', gap: 3 }}>
                                        <Box sx={{ textAlign: 'right' }}>
                                            <Typography variant="caption" sx={{ color: 'text.secondary', display: 'block' }}>
                                                Database
                                            </Typography>
                                            <Typography
                                                variant="body1"
                                                sx={{
                                                    fontWeight: 600,
                                                    color:
                                                        health?.components?.database?.status === 'ok'
                                                            ? palette.moss
                                                            : palette.oxide,
                                                }}
                                            >
                                                {health?.components?.database?.status ?? 'unknown'}
                                            </Typography>
                                        </Box>
                                        <Box sx={{ textAlign: 'right' }}>
                                            <Typography variant="caption" sx={{ color: 'text.secondary', display: 'block' }}>
                                                Processing
                                            </Typography>
                                            <Typography variant="body1" sx={{ fontWeight: 600, color: palette.amber }}>
                                                {metrics ? `${processingCount} docs` : UNKNOWN}
                                            </Typography>
                                        </Box>
                                        <Box sx={{ textAlign: 'right' }}>
                                            <Typography variant="caption" sx={{ color: 'text.secondary', display: 'block' }}>
                                                Services
                                            </Typography>
                                            <Typography variant="body1" sx={{ fontWeight: 600, color: healthColor }}>
                                                {health?.status ?? 'unknown'}
                                            </Typography>
                                        </Box>
                                    </Box>
                                </CardContent>
                                {problems.length > 0 && (
                                    <Alert severity="warning" sx={{ mx: 3, mb: 3 }}>
                                        {problems.map((problem) => (
                                            <div key={problem}>{problem}</div>
                                        ))}
                                    </Alert>
                                )}
                            </Card>
                        </Grid>

                        <Grid item xs={12}>
                            <Card>
                                <CardContent sx={{ p: 3 }}>
                                    <Box
                                        sx={{
                                            display: 'flex',
                                            justifyContent: 'space-between',
                                            alignItems: 'center',
                                            flexWrap: 'wrap',
                                            gap: 1.5,
                                            mb: 2,
                                        }}
                                    >
                                        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                                            <Timeline sx={{ color: 'text.secondary' }} />
                                            <Typography
                                                ref={listHeadingRef}
                                                tabIndex={-1}
                                                variant="h6"
                                                sx={{ fontWeight: 700, color: 'text.primary' }}
                                            >
                                                Your documents
                                            </Typography>
                                        </Box>
                                        <Stack direction="row" spacing={0.75} sx={{ flexWrap: 'wrap', gap: 0.75 }}>
                                            {STATUS_FILTER_OPTIONS.map((option) => (
                                                <Chip
                                                    key={option.value}
                                                    label={option.label}
                                                    size="small"
                                                    clickable
                                                    aria-pressed={statusFilter === option.value}
                                                    color={statusFilter === option.value ? 'primary' : 'default'}
                                                    variant={statusFilter === option.value ? 'filled' : 'outlined'}
                                                    onClick={() => showStatus(option.value)}
                                                    sx={
                                                        statusFilter === option.value
                                                            ? { color: 'primary.contrastText', fontWeight: 700 }
                                                            : undefined
                                                    }
                                                />
                                            ))}
                                        </Stack>
                                    </Box>

                                    {!hasNoDocuments && (
                                        <TextField
                                            fullWidth
                                            size="small"
                                            type="search"
                                            label="Filter the loaded documents by name"
                                            value={nameFilter}
                                            onChange={(e) => setNameFilter(e.target.value)}
                                            sx={{ mb: 2 }}
                                        />
                                    )}

                                    {listing === null && !loadError ? (
                                        <Stack spacing={1.5}>
                                            <Skeleton variant="rounded" height={56} />
                                            <Skeleton variant="rounded" height={56} />
                                            <Skeleton variant="rounded" height={56} />
                                        </Stack>
                                    ) : listing === null ? null : loaded.length > 0 &&
                                      documents.length === 0 ? (
                                        <Typography
                                            variant="body2"
                                            color="text.secondary"
                                            sx={{ py: 4, textAlign: 'center' }}
                                        >
                                            None of the {loaded.length} loaded documents has this in
                                            its name.
                                            {hasMore && ' Load more to look further.'}
                                        </Typography>
                                    ) : documents.length === 0 ? (
                                        <Box sx={{ py: 4, textAlign: 'center' }}>
                                            <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
                                                {statusFilter === 'all'
                                                    ? 'No documents uploaded yet.'
                                                    : `No ${statusFilter} documents found.`}
                                            </Typography>
                                            {statusFilter === 'all' && (
                                                <Button
                                                    variant="outlined"
                                                    startIcon={<UploadFile />}
                                                    onClick={() => navigate('/upload')}
                                                >
                                                    Upload your first document
                                                </Button>
                                            )}
                                        </Box>
                                    ) : (
                                        <List disablePadding>
                                            {documents.map((doc, idx) => {
                                                const meta = getStatusMeta(doc.status);
                                                const docLabel = doc.filename || UNNAMED_DOCUMENT;
                                                return (
                                                    <ListItem
                                                        key={doc.document_id}
                                                        disablePadding
                                                        divider={idx < documents.length - 1}
                                                        secondaryAction={
                                                            <Tooltip title={`Delete ${docLabel}`}>
                                                                <IconButton
                                                                    edge="end"
                                                                    aria-label={`Delete ${docLabel}`}
                                                                    onClick={(e) => {
                                                                        e.stopPropagation();
                                                                        setDeleteTarget(doc);
                                                                    }}
                                                                    sx={{
                                                                        color: 'text.secondary',
                                                                        '&:hover': { color: 'error.main' },
                                                                    }}
                                                                >
                                                                    <DeleteOutline fontSize="small" />
                                                                </IconButton>
                                                            </Tooltip>
                                                        }
                                                    >
                                                        <ListItemButton
                                                            onClick={() => navigate(`/documents/${doc.document_id}`)}
                                                            sx={{
                                                                mx: 0,
                                                                py: 1.5,
                                                                pr: 7,
                                                                display: 'flex',
                                                                alignItems: 'center',
                                                                justifyContent: 'space-between',
                                                                gap: 2,
                                                            }}
                                                        >
                                                            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.75, minWidth: 0, flex: 1 }}>
                                                                <Box
                                                                    sx={{
                                                                        width: 38,
                                                                        height: 38,
                                                                        borderRadius: 1.5,
                                                                        bgcolor: alpha(palette.rule, 0.5),
                                                                        display: 'flex',
                                                                        alignItems: 'center',
                                                                        justifyContent: 'center',
                                                                        flexShrink: 0,
                                                                    }}
                                                                >
                                                                    {renderStatusIcon(doc.status)}
                                                                </Box>
                                                                <Box sx={{ minWidth: 0, flex: 1 }}>
                                                                    <Typography
                                                                        variant="body2"
                                                                        noWrap
                                                                        sx={{ fontWeight: 600, color: 'text.primary' }}
                                                                    >
                                                                        {docLabel}
                                                                    </Typography>
                                                                    <Typography variant="caption" sx={{ color: 'text.secondary', display: 'block' }}>
                                                                        {formatFileSize(doc.size_bytes)}
                                                                        {doc.page_count ? ` · ${doc.page_count} ${doc.page_count === 1 ? 'page' : 'pages'}` : ''}
                                                                    </Typography>
                                                                    {doc.status === 'failed' && doc.error && (
                                                                        <Typography
                                                                            variant="caption"
                                                                            role="alert"
                                                                            sx={{
                                                                                display: 'block',
                                                                                color: 'error.main',
                                                                                mt: 0.25,
                                                                            }}
                                                                        >
                                                                            {doc.error}
                                                                        </Typography>
                                                                    )}
                                                                </Box>
                                                            </Box>
                                                            <Chip
                                                                label={meta.label}
                                                                size="small"
                                                                color={meta.tone}
                                                                variant="outlined"
                                                                sx={{ fontWeight: 700, flexShrink: 0 }}
                                                            />
                                                        </ListItemButton>
                                                    </ListItem>
                                                );
                                            })}
                                        </List>
                                    )}

                                    <Box
                                        sx={{
                                            display: 'flex',
                                            justifyContent: 'space-between',
                                            alignItems: 'center',
                                            mt: 2.5,
                                            pt: 2,
                                            borderTop: `1px solid ${palette.rule}`,
                                        }}
                                    >
                                        <Typography
                                            ref={rangeRef}
                                            tabIndex={-1}
                                            variant="caption"
                                            color="text.secondary"
                                        >
                                            {listing &&
                                                rangeLabel(
                                                    loaded.length,
                                                    listedTotal,
                                                    nameFilter.trim() ? documents.length : undefined,
                                                )}
                                        </Typography>
                                        {hasMore && (
                                            <Button
                                                ref={loadMoreRef}
                                                size="small"
                                                variant="outlined"
                                                onClick={loadMore}
                                            >
                                                {isLoadingMore ? 'Loading...' : 'Load more'}
                                            </Button>
                                        )}
                                    </Box>
                                </CardContent>
                            </Card>
                        </Grid>
                    </Grid>
                </Grid>
            </Grid>

            <Dialog
                open={Boolean(deleteTarget)}
                onClose={() => !isDeleting && setDeleteTarget(null)}
                aria-labelledby="delete-document-dialog-title"
                aria-describedby="delete-document-dialog-description"
            >
                <DialogTitle id="delete-document-dialog-title">Delete document</DialogTitle>
                <DialogContent>
                    <DialogContentText
                        id="delete-document-dialog-description"
                        sx={{ overflowWrap: 'anywhere' }}
                    >
                        Delete{' '}
                        <strong>{deleteTarget?.filename || UNNAMED_DOCUMENT}</strong>?
                        This removes the stored file, extracted text, and search index entries permanently.
                    </DialogContentText>
                </DialogContent>
                <DialogActions>
                    <Button onClick={() => setDeleteTarget(null)} disabled={isDeleting}>
                        Cancel
                    </Button>
                    <Button
                        onClick={handleConfirmDelete}
                        color="error"
                        variant="contained"
                        disabled={isDeleting}
                    >
                        {isDeleting ? 'Deleting...' : 'Delete'}
                    </Button>
                </DialogActions>
            </Dialog>
        </Box>
    );
};

export default Dashboard;
