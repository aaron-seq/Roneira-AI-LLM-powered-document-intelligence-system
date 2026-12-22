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
import {
    CheckCircle,
    Delete as DeleteIcon,
    Error as ErrorIcon,
    Refresh as RefreshIcon,
    UploadFile as UploadFileIcon,
} from '@mui/icons-material';
import toast from 'react-hot-toast';
import { apiClient, UNAUTHORIZED_EVENT } from '../../api/client';
import { extractErrorMessage } from '../../utils/errors';
import {
    buildDropzoneAccept,
    canRetryUpload,
    countPendingUploads,
    DEFAULT_SUPPORTED_FORMATS,
    extractOcrSkippedPages,
    formatAllowedExtensionsLabel,
    runBoundedUploadQueue,
    shouldStopPollingOnError,
    stopAllPolls,
    stopPoll,
    SupportedFormatsConfig,
} from './uploadHelpers';

interface ProcessingStatus {
    document_id: string;
    status: 'pending' | 'queued' | 'processing' | 'analyzing' | 'enhancing' | 'completed' | 'failed';
    progress: number;
    message?: string | null;
    error?: string | null;
    metadata?: Record<string, unknown>;
    ocr_skipped_pages?: number[];
    pages_without_text_layer?: number[];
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

const DocumentUpload = () => {
    const navigate = useNavigate();
    const [files, setFiles] = useState<FileWithStatus[]>([]);
    const [processingStatuses, setProcessingStatuses] = useState<Record<string, ProcessingStatus>>({});
    const [supportedFormats, setSupportedFormats] =
        useState<SupportedFormatsConfig>(DEFAULT_SUPPORTED_FORMATS);
    const [dropRejectionErrors, setDropRejectionErrors] = useState<string[]>([]);
    const [isUploading, setIsUploading] = useState(false);

    const activePolls = useRef<Record<string, ReturnType<typeof setInterval>>>({});
    const isMountedRef = useRef(true);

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

    const pollStatus = useCallback(async (docId: string): Promise<boolean> => {
        if (!isMountedRef.current) return true;
        try {
            const response = await apiClient.get<ProcessingStatus>(`/documents/${docId}/status`);
            if (!isMountedRef.current) return true;
            const status = response.data;

            if (status.document_id === docId) {
                if (status.status === 'completed') {
                    // Best-effort fetch of document detail metadata if skipped-page details are not on /status.
                    let mergedStatus = status;
                    if (extractOcrSkippedPages(status).length === 0) {
                        try {
                            const detailRes = await apiClient.get(`/documents/${docId}`);
                            if (!isMountedRef.current) return true;
                            const detailMeta = detailRes.data?.result?.metadata;
                            if (detailMeta && typeof detailMeta === 'object') {
                                mergedStatus = { ...status, metadata: detailMeta };
                            }
                        } catch {
                            // Non-fatal: status completion stands on its own.
                        }
                    }
                    if (!isMountedRef.current) return true;
                    setProcessingStatuses((prev) => ({ ...prev, [docId]: mergedStatus }));
                    toast.success('Document processing completed!');
                    return true;
                }

                setProcessingStatuses((prev) => ({ ...prev, [docId]: status }));
                if (status.status === 'failed') {
                    toast.error(status.error || 'Document processing failed');
                    return true;
                }
            }
        } catch (error) {
            if (!isMountedRef.current) return true;
            if (shouldStopPollingOnError(error)) {
                const reason = extractErrorMessage(error, 'Document status unavailable.');
                setProcessingStatuses((prev) => ({
                    ...prev,
                    [docId]: {
                        document_id: docId,
                        status: 'failed',
                        progress: prev[docId]?.progress ?? 0,
                        error: reason,
                    },
                }));
                return true;
            }
            console.error(`Polling error for ${docId}:`, error);
        }
        return false;
    }, []);

    const startPollingForDoc = useCallback(
        (docId: string) => {
            if (activePolls.current[docId]) return;

            activePolls.current[docId] = setInterval(async () => {
                const shouldStop = await pollStatus(docId);
                if (shouldStop) {
                    stopPoll(activePolls.current, docId);
                }
            }, 2000);
        },
        [pollStatus],
    );

    // Clear all active polls on unmount and on 401 unauthorized events.
    useEffect(() => {
        isMountedRef.current = true;
        const polls = activePolls.current;
        const handleUnauthorized = () => {
            stopAllPolls(polls);
        };
        window.addEventListener(UNAUTHORIZED_EVENT, handleUnauthorized);
        return () => {
            isMountedRef.current = false;
            window.removeEventListener(UNAUTHORIZED_EVENT, handleUnauthorized);
            stopAllPolls(polls);
        };
    }, []);

    const onDrop = useCallback((acceptedFiles: FileWithPath[]) => {
        setDropRejectionErrors([]);
        const newFiles: FileWithStatus[] = acceptedFiles.map((file) => ({
            localId: crypto.randomUUID(),
            file: file as File,
            uploadStatus: 'idle',
            uploadProgress: 0,
        }));
        setFiles((prev) => [...prev, ...newFiles]);
    }, []);

    const onDropRejected = useCallback((rejections: FileRejection[]) => {
        const messages = rejections.map((rejection) => {
            const reasons = rejection.errors.map((e) => e.message).join('; ');
            return `${rejection.file.name}: ${reasons}`;
        });
        setDropRejectionErrors(messages);
        if (messages.length > 0) {
            toast.error(`Rejected ${messages.length} file(s): ${messages[0]}`);
        }
    }, []);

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
        disabled: isUploading,
    });

    const removeFile = (localId: string) => {
        const target = files.find((item) => item.localId === localId);
        if (target?.id) {
            stopPoll(activePolls.current, target.id);
        }
        setFiles((prev) => prev.filter((item) => item.localId !== localId));
    };

    const handleClearAll = () => {
        stopAllPolls(activePolls.current);
        setFiles([]);
        setProcessingStatuses({});
        setDropRejectionErrors([]);
    };

    const uploadFiles = async (targetLocalIds?: string[]) => {
        const targets = files.filter((f) => {
            const isUploadable = f.uploadStatus === 'idle' || f.uploadStatus === 'error';
            if (!isUploadable) return false;
            return targetLocalIds ? targetLocalIds.includes(f.localId) : true;
        });
        if (targets.length === 0) return;

        setIsUploading(true);

        const results = await runBoundedUploadQueue(
            targets,
            async (fileWrapper) => {
                updateFileState(fileWrapper.localId, {
                    uploadStatus: 'uploading',
                    uploadProgress: 0,
                    errorMessage: undefined,
                });

                const formData = new FormData();
                formData.append('file', fileWrapper.file);

                const response = await apiClient.post('/documents/upload', formData, {
                    onUploadProgress: (progressEvent) => {
                        if (!isMountedRef.current) return;
                        if (progressEvent.total) {
                            const percent = Math.round(
                                (progressEvent.loaded * 100) / progressEvent.total,
                            );
                            updateFileState(fileWrapper.localId, { uploadProgress: percent });
                        }
                    },
                    headers: { 'Content-Type': 'multipart/form-data' },
                });

                const { document_id } = response.data;
                if (!isMountedRef.current) {
                    return document_id;
                }
                updateFileState(fileWrapper.localId, {
                    uploadStatus: 'uploaded',
                    id: document_id,
                    uploadProgress: 100,
                    errorMessage: undefined,
                });
                toast.success(`Uploaded ${fileWrapper.file.name}`);

                setProcessingStatuses((prev) => ({
                    ...prev,
                    [document_id]: { document_id, status: 'queued', progress: 0 },
                }));
                startPollingForDoc(document_id);
                return document_id;
            },
            {
                maxConcurrent: MAX_CONCURRENT_UPLOADS,
                maxRetriesOn429: 2,
                shouldContinue: () => isMountedRef.current,
            },
        );

        if (!isMountedRef.current) return;

        for (const result of results) {
            if (!result) continue;
            if (result.status === 'rejected') {
                const message = extractErrorMessage(
                    result.error,
                    'Upload failed. Please try again.',
                );
                updateFileState(result.item.localId, {
                    uploadStatus: 'error',
                    errorMessage: message,
                });
                toast.error(`Failed to upload ${result.item.file.name}: ${message}`);
            }
        }

        setIsUploading(false);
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
                        <Typography key={idx} variant="caption" sx={{ display: 'block' }}>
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
                    cursor: isUploading ? 'not-allowed' : 'pointer',
                    bgcolor: isDragActive ? 'action.hover' : 'background.paper',
                    mb: 3,
                    opacity: isUploading ? 0.7 : 1,
                }}
            >
                <input {...getInputProps()} disabled={isUploading} />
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
                            const skippedPages = procStatus
                                ? extractOcrSkippedPages(procStatus)
                                : [];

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
                                                            {skippedPages.length > 0 && (
                                                                <Alert
                                                                    severity="warning"
                                                                    sx={{ mt: 1, py: 0.25 }}
                                                                >
                                                                    OCR skipped page(s):{' '}
                                                                    {skippedPages.join(', ')}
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
                                        {canRetryUpload(fileWrapper) && !isUploading && (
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
