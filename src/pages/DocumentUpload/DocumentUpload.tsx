import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { FileRejection, FileWithPath, useDropzone } from 'react-dropzone';
import { useNavigate } from 'react-router-dom';
import {
    Alert,
    Box,
    Button,
    CircularProgress,
    IconButton,
    LinearProgress,
    List,
    ListItem,
    ListItemIcon,
    ListItemText,
    Paper,
    Stack,
    Typography,
} from '@mui/material';
import CheckCircle from '@mui/icons-material/CheckCircle';
import DeleteIcon from '@mui/icons-material/Delete';
import ErrorIcon from '@mui/icons-material/Error';
import RefreshIcon from '@mui/icons-material/Refresh';
import UploadFileIcon from '@mui/icons-material/UploadFile';
import toast from 'react-hot-toast';
import { apiClient } from '../../api/client';
import { uploadDocument } from '../../api/documents';
import { TOKEN_STORAGE_KEY } from '../../contexts/authHelpers';
import { DocumentStatus, isInProgress } from '../../utils/documentStatus';
import { extractErrorMessage, isNotFound, isUnauthorized } from '../../utils/errors';
import { newId } from '../../utils/newId';
import { unreadNotices } from '../DocumentViewer/viewerHelpers';
import {
    buildDropzoneAccept,
    canRetryUpload,
    countPendingUploads,
    DEFAULT_SUPPORTED_FORMATS,
    formatAllowedExtensionsLabel,
    POLL_INTERVAL_MS,
    pollDelayAfterError,
    rejectionReason,
    startPolling,
    runBoundedUploadQueue,
    SupportedFormatsConfig,
} from './uploadHelpers';

interface ProcessingStatus {
    document_id: string;
    status: DocumentStatus;
    progress: number;
    message?: string | null;
    error?: string | null;
    ocr_skipped_pages?: number[];
    unreadable_characters?: number;
}

interface FileWithStatus {
    localId: string;
    file: File;
    id?: string;
    uploadStatus: 'idle' | 'uploading' | 'uploaded' | 'error';
    uploadProgress: number;
    errorMessage?: string;
}

const MAX_CONCURRENT_UPLOADS = 2;

/** Longer than usual, for what nothing on the current page repeats. */
const AWAY_NOTICE_MS = 20_000;

const DocumentUpload = () => {
    const navigate = useNavigate();
    const [files, setFiles] = useState<FileWithStatus[]>([]);
    const [processingStatuses, setProcessingStatuses] = useState<Record<string, ProcessingStatus>>({});
    const [supportedFormats, setSupportedFormats] =
        useState<SupportedFormatsConfig>(DEFAULT_SUPPORTED_FORMATS);
    const [dropRejectionErrors, setDropRejectionErrors] = useState<string[]>([]);
    const [isUploading, setIsUploading] = useState(false);
    const isUploadingRef = useRef(false);
    /** The message that other pages show while the uploads go on without this one. */
    const awayNotice = useRef<string | null>(null);

    useEffect(
        () => () => {
            if (!isUploadingRef.current) return;
            awayNotice.current = toast.loading('Your files are still being uploaded. Keep this tab open.');
        },
        [],
    );

    // Fetch backend format capabilities on mount so dropzone & banners stay accurate.
    useEffect(() => {
        let cancelled = false;
        apiClient
            .get<Partial<SupportedFormatsConfig>>('/documents/formats/supported')
            .then((response) => {
                if (cancelled || !response.data) return;
                const data = response.data;
                setSupportedFormats({
                    extensions:
                        Array.isArray(data.extensions) && data.extensions.length > 0
                            ? data.extensions
                            : DEFAULT_SUPPORTED_FORMATS.extensions,
                    max_file_size_bytes:
                        typeof data.max_file_size_bytes === 'number' && data.max_file_size_bytes > 0
                            ? data.max_file_size_bytes
                            : DEFAULT_SUPPORTED_FORMATS.max_file_size_bytes,
                    max_file_size_mb:
                        typeof data.max_file_size_mb === 'number'
                            ? data.max_file_size_mb
                            : Math.round(
                                  (data.max_file_size_bytes ??
                                      DEFAULT_SUPPORTED_FORMATS.max_file_size_bytes) /
                                      (1024 * 1024),
                              ),
                    ocr_available:
                        typeof data.ocr_available === 'boolean'
                            ? data.ocr_available
                            : DEFAULT_SUPPORTED_FORMATS.ocr_available,
                    ocr_reason: data.ocr_reason ?? null,
                });
            })
            .catch(() => undefined);

        return () => {
            cancelled = true;
        };
    }, []);

    const updateFileState = useCallback((localId: string, updates: Partial<FileWithStatus>) => {
        setFiles((prev) =>
            prev.map((item) => (item.localId === localId ? { ...item, ...updates } : item)),
        );
    }, []);

    const statusesRef = useRef(processingStatuses);
    statusesRef.current = processingStatuses;
    const hasUnfinished = Object.values(processingStatuses).some((s) => isInProgress(s.status));

    // One listing covers every document here. A request for each document would
    // use up the user's request limit after two or three uploads.
    useEffect(() => {
        if (!hasUnfinished) return;
        return startPolling(async (stopped) => {
            let delay = POLL_INTERVAL_MS;
            try {
                const listing = await apiClient.get<{ documents: ProcessingStatus[] }>(
                    '/documents',
                    { params: { limit: 100 } },
                );
                const latest = new Map(listing.data.documents.map((d) => [d.document_id, d]));
                const watched = Object.values(statusesRef.current).filter((s) => isInProgress(s.status));

                // Deleted elsewhere, or older than the newest 100: ask about one.
                const unlisted = watched.find((s) => !latest.has(s.document_id))?.document_id;
                if (unlisted) {
                    try {
                        const single = await apiClient.get<ProcessingStatus>(
                            `/documents/${unlisted}/status`,
                        );
                        latest.set(unlisted, single.data);
                    } catch (error) {
                        if (isUnauthorized(error)) return null;
                        if (isNotFound(error)) {
                            latest.set(unlisted, {
                                document_id: unlisted,
                                status: 'failed',
                                progress: 0,
                                error: extractErrorMessage(error, 'Document status unavailable.'),
                            });
                        } else {
                            // Only this one is unknown; the listing still counts.
                            delay = pollDelayAfterError(error);
                        }
                    }
                }
                if (stopped()) return null;

                const changed = watched.flatMap((s) => latest.get(s.document_id) ?? []);
                setProcessingStatuses((prev) => ({
                    ...prev,
                    ...Object.fromEntries(
                        changed.filter((s) => prev[s.document_id]).map((s) => [s.document_id, s]),
                    ),
                }));
                for (const status of changed) {
                    if (status.status === 'completed') {
                        toast.success('Document processing completed!');
                    } else if (status.status === 'failed') {
                        toast.error(status.error || 'Document processing failed');
                    }
                }
            } catch (error) {
                if (isUnauthorized(error)) return null;
                delay = pollDelayAfterError(error);
            }
            return delay;
        });
    }, [hasUnfinished]);

    const onDrop = useCallback((acceptedFiles: FileWithPath[]) => {
        setDropRejectionErrors([]);
        const newFiles: FileWithStatus[] = acceptedFiles.map((file) => ({
            localId: newId(),
            file: file as File,
            uploadStatus: 'idle',
            uploadProgress: 0,
        }));
        setFiles((prev) => [...prev, ...newFiles]);
    }, []);

    const onDropRejected = useCallback((rejections: FileRejection[]) => {
        const messages = rejections.map((rejection) => {
            const reasons = rejection.errors.map((e) => rejectionReason(e, supportedFormats));
            return `${rejection.file.name}: ${reasons.join(' ')}`;
        });
        setDropRejectionErrors(messages);
        if (messages.length === 1) toast.error(messages[0]);
        else if (messages.length > 1) toast.error(`${messages.length} files cannot be uploaded.`);
    }, [supportedFormats]);

    const dropzoneAccept = useMemo(
        () => buildDropzoneAccept(supportedFormats.extensions),
        [supportedFormats.extensions],
    );

    const maxFileSizeBytes =
        supportedFormats.max_file_size_bytes || DEFAULT_SUPPORTED_FORMATS.max_file_size_bytes;

    const { getRootProps, getInputProps, isDragActive } = useDropzone({
        onDrop,
        onDropRejected,
        accept: dropzoneAccept,
        maxSize: maxFileSizeBytes,
        multiple: true,
    });

    const removeFile = (localId: string) => {
        const target = files.find((item) => item.localId === localId);
        if (target?.id) {
            const { [target.id]: _removed, ...rest } = processingStatuses;
            setProcessingStatuses(rest);
        }
        setFiles((prev) => prev.filter((item) => item.localId !== localId));
    };

    const handleClearAll = () => {
        setFiles([]);
        setProcessingStatuses({});
        setDropRejectionErrors([]);
    };

    const uploadFiles = async (targetLocalIds?: string[]) => {
        const targets = files.filter((f) =>
            targetLocalIds
                ? targetLocalIds.includes(f.localId)
                : f.uploadStatus === 'idle' || f.uploadStatus === 'error',
        );
        if (targets.length === 0) return;

        setIsUploading(true);
        isUploadingRef.current = true;

        // The files belong to whoever chose them. After they sign out, no more are sent and
        // no message has a name in it.
        const token = localStorage.getItem(TOKEN_STORAGE_KEY);
        const currentToken = () => localStorage.getItem(TOKEN_STORAGE_KEY);
        const notify = (show: typeof toast.success, message: string) => {
            if (currentToken() !== token) return;
            show(message, awayNotice.current ? { duration: AWAY_NOTICE_MS } : undefined);
        };
        // They go on when another page is opened, but not when the tab is closed.
        const warnBeforeClosing = (event: BeforeUnloadEvent) => event.preventDefault();
        window.addEventListener('beforeunload', warnBeforeClosing);

        const results = await runBoundedUploadQueue(
            targets,
            async (fileWrapper) => {
                updateFileState(fileWrapper.localId, {
                    id: undefined,
                    uploadStatus: 'uploading',
                    uploadProgress: 0,
                    errorMessage: undefined,
                });

                const document_id = await uploadDocument(fileWrapper.file, (percent) =>
                    updateFileState(fileWrapper.localId, { uploadProgress: percent }),
                );
                updateFileState(fileWrapper.localId, {
                    uploadStatus: 'uploaded',
                    id: document_id,
                    uploadProgress: 100,
                    errorMessage: undefined,
                });
                notify(toast.success, `Uploaded ${fileWrapper.file.name}`);

                setProcessingStatuses((prev) => ({
                    ...prev,
                    [document_id]: { document_id, status: 'queued', progress: 0 },
                }));
                return document_id;
            },
            {
                maxConcurrent: MAX_CONCURRENT_UPLOADS,
                maxRetriesOn429: 2,
                shouldContinue: () => currentToken() === token,
                onItemSettled: (result) => {
                    if (result.status !== 'rejected') return;
                    const message = extractErrorMessage(
                        result.error,
                        'Upload failed. Please try again.',
                    );
                    updateFileState(result.item.localId, {
                        uploadStatus: 'error',
                        errorMessage: message,
                    });
                    notify(toast.error, `Failed to upload ${result.item.file.name}: ${message}`);
                },
            },
        );

        window.removeEventListener('beforeunload', warnBeforeClosing);
        setIsUploading(false);
        isUploadingRef.current = false;
        if (awayNotice.current) toast.dismiss(awayNotice.current);

        if (currentToken() !== token) {
            const uploaded = results.filter((result) => result.status === 'fulfilled').length;
            toast(
                `An upload ended because its user was signed out. ${uploaded} of ${results.length} files were uploaded.`,
                { duration: AWAY_NOTICE_MS },
            );
        }
    };

    const allCompleted =
        files.length > 0 &&
        files.every((f) => {
            if (f.uploadStatus !== 'uploaded' || !f.id) return false;
            return processingStatuses[f.id]?.status === 'completed';
        });

    const pendingCount = countPendingUploads(files);
    const maxSizeMb =
        supportedFormats.max_file_size_mb ?? Math.round(maxFileSizeBytes / (1024 * 1024));

    return (
        <Box>
            <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 2 }}>
                <Typography variant="h4">Upload Documents</Typography>
                {allCompleted && (
                    <Button variant="outlined" onClick={() => navigate('/dashboard')}>
                        Go to Dashboard
                    </Button>
                )}
            </Box>

            {supportedFormats.ocr_available === false && (
                <Alert severity="warning" sx={{ mb: 2 }}>
                    {supportedFormats.ocr_reason ?? 'OCR is unavailable on the server.'} Scanned
                    PDFs and image uploads may fail text extraction or skip unreadable pages.
                </Alert>
            )}

            {dropRejectionErrors.length > 0 && (
                <Alert
                    severity="error"
                    role="alert"
                    onClose={() => setDropRejectionErrors([])}
                    sx={{ mb: 2 }}
                >
                    <Typography variant="body2" sx={{ fontWeight: 600 }}>
                        Some files could not be queued:
                    </Typography>
                    {dropRejectionErrors.map((msg, idx) => (
                        <Typography
                            key={idx}
                            variant="caption"
                            sx={{ display: 'block', overflowWrap: 'anywhere' }}
                        >
                            {msg}
                        </Typography>
                    ))}
                </Alert>
            )}

            <Paper
                {...getRootProps()}
                sx={{
                    p: 4,
                    textAlign: 'center',
                    border: '2px dashed',
                    borderColor: isDragActive ? 'primary.main' : 'divider',
                    cursor: 'pointer',
                    bgcolor: isDragActive ? 'action.hover' : 'background.paper',
                    mb: 3,
                }}
            >
                <input {...getInputProps()} />
                <UploadFileIcon
                    sx={{ fontSize: 56, color: isDragActive ? 'primary.main' : 'text.secondary', mb: 1 }}
                />
                <Typography variant="body1" sx={{ mb: 0.75 }}>
                    {isDragActive
                        ? 'Drop files here ...'
                        : 'Drag & drop documents here, or click to select multiple files'}
                </Typography>
                <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
                    Accepted: {formatAllowedExtensionsLabel(supportedFormats.extensions)} · Max{' '}
                    {maxSizeMb} MB per file · Up to {MAX_CONCURRENT_UPLOADS} concurrent uploads
                </Typography>
            </Paper>

            {files.length > 0 && (
                <Paper sx={{ mb: 3, p: 2 }}>
                    <List>
                        {files.map((fileWrapper) => {
                            const docId = fileWrapper.id;
                            const procStatus = docId ? processingStatuses[docId] : null;
                            const isError =
                                fileWrapper.uploadStatus === 'error' ||
                                procStatus?.status === 'failed';
                            const isDone = procStatus?.status === 'completed';
                            const unread = unreadNotices(procStatus);

                            return (
                                <ListItem key={fileWrapper.localId} divider alignItems="flex-start">
                                    <ListItemIcon sx={{ mt: 0.5 }}>
                                        {isDone ? (
                                            <CheckCircle color="success" />
                                        ) : isError ? (
                                            <ErrorIcon color="error" />
                                        ) : (
                                            <UploadFileIcon color="primary" />
                                        )}
                                    </ListItemIcon>
                                    <ListItemText
                                        primary={fileWrapper.file.name}
                                        primaryTypographyProps={{ sx: { overflowWrap: 'anywhere' } }}
                                        secondaryTypographyProps={{ component: 'div' }}
                                        secondary={
                                            <Box sx={{ width: '100%', mt: 0.75 }}>
                                                {fileWrapper.uploadStatus === 'uploading' && (
                                                    <>
                                                        <Typography variant="caption">
                                                            Uploading... {fileWrapper.uploadProgress}%
                                                        </Typography>
                                                        <LinearProgress
                                                            variant="determinate"
                                                            value={fileWrapper.uploadProgress}
                                                        />
                                                    </>
                                                )}
                                                {fileWrapper.uploadStatus === 'uploaded' &&
                                                    procStatus && (
                                                        <>
                                                            <Typography variant="caption">
                                                                {procStatus.status.toUpperCase()} -{' '}
                                                                {procStatus.message ||
                                                                    `${procStatus.progress}%`}
                                                            </Typography>
                                                            <LinearProgress
                                                                variant={
                                                                    procStatus.status === 'queued'
                                                                        ? 'indeterminate'
                                                                        : 'determinate'
                                                                }
                                                                value={procStatus.progress}
                                                                color={
                                                                    isDone
                                                                        ? 'success'
                                                                        : procStatus.status ===
                                                                            'failed'
                                                                          ? 'error'
                                                                          : 'primary'
                                                                }
                                                            />
                                                            {procStatus.status === 'failed' && (
                                                                <Typography
                                                                    variant="caption"
                                                                    role="alert"
                                                                    sx={{
                                                                        display: 'block',
                                                                        color: 'error.main',
                                                                        mt: 0.5,
                                                                    }}
                                                                >
                                                                    {procStatus.error ||
                                                                        procStatus.message ||
                                                                        'Document processing failed'}
                                                                </Typography>
                                                            )}
                                                            {procStatus.status === 'failed' && (
                                                                <Typography
                                                                    variant="caption"
                                                                    color="text.secondary"
                                                                    sx={{ display: 'block' }}
                                                                >
                                                                    Retry uploads the file again as a
                                                                    new document. It does not replace
                                                                    the failed one.
                                                                </Typography>
                                                            )}
                                                            {unread.length > 0 && (
                                                                <Alert
                                                                    severity="warning"
                                                                    sx={{ mt: 1, py: 0.25 }}
                                                                >
                                                                    {unread.join('. ')}
                                                                </Alert>
                                                            )}
                                                        </>
                                                    )}
                                                {fileWrapper.uploadStatus === 'idle' && (
                                                    <Typography
                                                        variant="caption"
                                                        color="text.secondary"
                                                    >
                                                        Ready to upload
                                                    </Typography>
                                                )}
                                                {fileWrapper.uploadStatus === 'error' && (
                                                    <Typography
                                                        variant="caption"
                                                        role="alert"
                                                        sx={{ display: 'block', color: 'error.main' }}
                                                    >
                                                        {fileWrapper.errorMessage || 'Upload failed'}
                                                    </Typography>
                                                )}
                                            </Box>
                                        }
                                    />
                                    <Stack direction="row" spacing={1} alignItems="center" sx={{ ml: 1 }}>
                                        {canRetryUpload(fileWrapper, procStatus?.status) && !isUploading && (
                                            <Button
                                                size="small"
                                                variant="outlined"
                                                startIcon={<RefreshIcon fontSize="small" />}
                                                onClick={() => uploadFiles([fileWrapper.localId])}
                                            >
                                                Retry
                                            </Button>
                                        )}
                                        {isDone && docId && (
                                            <Button
                                                size="small"
                                                onClick={() => navigate(`/documents/${docId}`)}
                                            >
                                                View
                                            </Button>
                                        )}
                                        {!isUploading && fileWrapper.uploadStatus !== 'uploading' && (
                                            <IconButton
                                                aria-label={`Remove ${fileWrapper.file.name}`}
                                                onClick={() => removeFile(fileWrapper.localId)}
                                            >
                                                <DeleteIcon />
                                            </IconButton>
                                        )}
                                    </Stack>
                                </ListItem>
                            );
                        })}
                    </List>

                    <Box sx={{ mt: 2, display: 'flex', justifyContent: 'flex-end', gap: 2 }}>
                        <Button onClick={handleClearAll} disabled={isUploading}>
                            Clear All
                        </Button>
                        <Button
                            variant="contained"
                            onClick={() => uploadFiles()}
                            disabled={isUploading || pendingCount === 0}
                            startIcon={isUploading ? <CircularProgress size={18} color="inherit" /> : null}
                        >
                            {isUploading
                                ? 'Processing...'
                                : `Upload ${pendingCount} File${pendingCount === 1 ? '' : 's'}`}
                        </Button>
                    </Box>
                </Paper>
            )}
        </Box>
    );
};

export default DocumentUpload;
