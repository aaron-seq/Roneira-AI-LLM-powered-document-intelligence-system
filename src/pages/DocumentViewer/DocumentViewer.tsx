import { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import {
    Alert,
    Box,
    Button,
    Chip,
    CircularProgress,
    Dialog,
    DialogActions,
    DialogContent,
    DialogContentText,
    DialogTitle,
    Divider,
    Grid,
    MenuItem,
    Paper,
    Select,
    Stack,
    TextField,
    Tooltip,
    Typography,
} from '@mui/material';
import CompareArrows from '@mui/icons-material/CompareArrows';
import DeleteOutline from '@mui/icons-material/DeleteOutline';
import DeleteSweep from '@mui/icons-material/DeleteSweep';
import Description from '@mui/icons-material/Description';
import DocumentScanner from '@mui/icons-material/DocumentScanner';
import Download from '@mui/icons-material/Download';
import PrivacyTip from '@mui/icons-material/PrivacyTip';
import WarningAmber from '@mui/icons-material/WarningAmber';
import toast from 'react-hot-toast';
import AnswerBasisChip from '../../components/UI/AnswerBasisChip';
import { apiClient, CHAT_TIMEOUT_MS } from '../../api/client';
import { deleteDocument, UNNAMED_DOCUMENT } from '../../api/documents';
import { palette } from '../../styles/palette';
import { DocumentStatus, isInProgress } from '../../utils/documentStatus';
import { extractErrorMessage, isNotFound, isUnauthorized } from '../../utils/errors';
import {
    answerFields,
    CUT_OFF_NOTE,
    similarityLabel,
    SOURCE_ORDER_NOTE,
    TEXT_ONLY_NOTE,
} from '../AIChat/chatHelpers';
import { POLL_INTERVAL_MS, pollDelayAfterError, startPolling } from '../DocumentUpload/uploadHelpers';
import {
    buildDocumentChatPayload,
    ComparisonOutcome,
    describeComparison,
    formatComparisonPageLabel,
    getPiiNoticeState,
    isKeywordOnly,
    PiiSummary,
    unreadNotices,
    withStoredHistory,
} from './viewerHelpers';

interface DocumentDetail {
    document_id: string;
    status: DocumentStatus;
    filename?: string | null;
    error?: string | null;
    page_count?: number | null;
    word_count?: number | null;
    chunk_count?: number;
    embeddings_are_real?: boolean;
    ocr_skipped_pages?: number[];
    unreadable_characters?: number;
    ai_insights?: {
        summary?: string;
        summary_source?: string;
        entities?: Record<string, string[]>;
        pii?: PiiSummary;
    } | null;
    result?: {
        original_text?: string;
        metadata?: {
            ocr_pages?: number[];
            [key: string]: unknown;
        };
    } | null;
}

interface ChatSource {
    document_id: string;
    chunk_id: string;
    filename?: string | null;
    page_number?: number | null;
    score: number;
    content_preview: string;
}

interface DocumentChatEntry {
    role: 'user' | 'assistant';
    content: string;
    grounded?: boolean;
    embeddingsAreReal?: boolean;
    truncated?: boolean;
    sources?: ChatSource[];
    error?: string;
}

interface ComparisonChange {
    kind: string;
    left: string[];
    right: string[];
    left_page?: number | null;
    right_page?: number | null;
}

interface DocumentComparisonResult extends ComparisonOutcome {
    left_document_id: string;
    right_document_id: string;
    changes: ComparisonChange[];
    added: number;
    removed: number;
    changed: number;
    truncated: boolean;
}

const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? '' : 's'}`;

const CHANGE_COLOURS: Record<string, string> = {
    added: palette.moss,
    removed: palette.oxide,
    changed: palette.amber,
};

const SUMMARY_CAPTIONS: Record<string, string> = {
    llm: 'Written by the language model from the document.',
    extractive:
        "The document's own sentences, selected automatically — no model was involved.",
    verbatim: 'Short enough to read in full, so nothing was summarised.',
};

const DocumentViewer = () => {
    const { documentId } = useParams();
    const navigate = useNavigate();
    const [documentData, setDocumentData] = useState<DocumentDetail | null>(null);
    const [loadError, setLoadError] = useState<string | null>(null);
    const [isLoading, setIsLoading] = useState(true);
    const [question, setQuestion] = useState('');
    const [chatHistory, setChatHistory] = useState<DocumentChatEntry[]>([]);
    const [isAnswering, setIsAnswering] = useState(false);

    const [otherDocuments, setOtherDocuments] = useState<DocumentDetail[]>([]);
    const [compareWith, setCompareWith] = useState('');
    const [comparison, setComparison] = useState<DocumentComparisonResult | null>(null);
    const [isComparing, setIsComparing] = useState(false);
    const [deleteOpen, setDeleteOpen] = useState(false);
    const [isDeleting, setIsDeleting] = useState(false);
    const activeDocumentIdRef = useRef(documentId);
    const historyRequestRef = useRef<AbortController | null>(null);
    const questionRef = useRef<HTMLInputElement>(null);
    const conversationRef = useRef<HTMLDivElement>(null);

    /** Resolves to true once this document is on screen. */
    const fetchDocument = useCallback(async () => {
        if (!documentId) return false;
        const targetId = documentId;
        setIsLoading(true);
        setLoadError(null);
        try {
            const response = await apiClient.get<DocumentDetail>(`/documents/${targetId}`);
            if (activeDocumentIdRef.current !== targetId) return false;
            setDocumentData(response.data);
            return true;
        } catch (error) {
            if (activeDocumentIdRef.current !== targetId) return false;
            const message = extractErrorMessage(error, 'Failed to load this document.');
            setLoadError(message);
            toast.error(message);
            return false;
        } finally {
            if (activeDocumentIdRef.current === targetId) {
                setIsLoading(false);
            }
        }
    }, [documentId]);

    // Reset transient state and hydrate document-scoped session history when documentId changes.
    useEffect(() => {
        activeDocumentIdRef.current = documentId;
        if (!documentId) return;
        const historyRequest = new AbortController();
        historyRequestRef.current = historyRequest;

        setDocumentData(null);
        setComparison(null);
        setCompareWith('');
        setQuestion('');
        setChatHistory([]);
        // Requests for the previous document no longer clear these themselves.
        setIsAnswering(false);
        setIsComparing(false);
        setDeleteOpen(false);
        setIsDeleting(false);

        const loadDocumentThenHistory = async () => {
            if (!(await fetchDocument())) return;
            const response = await apiClient.get<{
                messages?: Array<{ role: string; content: string }>;
            }>(`/memory/doc-${documentId}`, { signal: historyRequest.signal });
            // A question may have been asked while this loaded.
            setChatHistory((prev) => withStoredHistory(response.data?.messages ?? [], prev));
        };
        loadDocumentThenHistory().catch(() => undefined);

        return () => {
            historyRequest.abort();
            activeDocumentIdRef.current = undefined;
        };
    }, [documentId, fetchDocument]);

    // Only the conversation scrolls, not the page around it.
    useEffect(() => {
        const conversation = conversationRef.current;
        if (conversation) conversation.scrollTop = conversation.scrollHeight;
    }, [chatHistory]);

    const stillProcessing = isInProgress(documentData?.status);
    useEffect(() => {
        if (!documentId || !stillProcessing) return;
        return startPolling(async (stopped) => {
            try {
                const response = await apiClient.get<DocumentDetail>(`/documents/${documentId}`);
                if (!stopped()) setDocumentData(response.data);
                return POLL_INTERVAL_MS;
            } catch (error) {
                if (isUnauthorized(error)) return null;
                if (!isNotFound(error)) return pollDelayAfterError(error);
                // Deleted elsewhere while this page waited for it.
                if (!stopped()) {
                    setDocumentData(null);
                    setLoadError(extractErrorMessage(error));
                }
                return null;
            }
        });
    }, [documentId, stillProcessing]);

    useEffect(() => {
        let cancelled = false;
        apiClient
            .get<{ documents?: DocumentDetail[] }>('/documents', {
                params: { limit: 100, status_filter: 'completed' },
            })
            .then((response) => {
                if (cancelled) return;
                setOtherDocuments(
                    (response.data?.documents ?? []).filter(
                        (d) => d.document_id !== documentId,
                    ),
                );
            })
            .catch(() => undefined);
        return () => {
            cancelled = true;
        };
    }, [documentId]);

    const saveBlob = (data: BlobPart, filename: string) => {
        const url = window.URL.createObjectURL(new Blob([data]));
        const link = document.createElement('a');
        link.href = url;
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        link.remove();
        window.setTimeout(() => window.URL.revokeObjectURL(url), 0);
    };

    const handleDownload = async () => {
        try {
            const response = await apiClient.get(`/documents/${documentId}/source`, {
                responseType: 'blob',
            });
            saveBlob(response.data, documentData?.filename || UNNAMED_DOCUMENT);
        } catch (error) {
            toast.error(
                extractErrorMessage(
                    error,
                    'The source file is no longer retained for this document.',
                ),
            );
        }
    };

    const handleExport = async () => {
        try {
            const response = await apiClient.get(`/documents/${documentId}/export`, {
                responseType: 'blob',
            });
            saveBlob(response.data, `${documentData?.filename || UNNAMED_DOCUMENT}.md`);
        } catch (error) {
            toast.error(extractErrorMessage(error, 'Could not export this document.'));
        }
    };

    const handleCompare = async () => {
        if (!compareWith) return;
        const targetId = documentId;
        setIsComparing(true);
        try {
            const response = await apiClient.get<DocumentComparisonResult>('/documents/compare', {
                params: { left: targetId, right: compareWith },
            });
            if (activeDocumentIdRef.current !== targetId) return;
            setComparison(response.data);
        } catch (error) {
            if (activeDocumentIdRef.current !== targetId) return;
            toast.error(extractErrorMessage(error, 'Could not compare these documents.'));
        } finally {
            if (activeDocumentIdRef.current === targetId) {
                setIsComparing(false);
            }
        }
    };

    const handleConfirmDelete = async () => {
        if (!documentId) return;
        const targetId = documentId;
        setIsDeleting(true);
        try {
            const { alreadyGone } = await deleteDocument(targetId);
            const name = documentData?.filename || UNNAMED_DOCUMENT;
            toast.success(alreadyGone ? `${name} was already deleted` : `Deleted ${name}`);
            if (activeDocumentIdRef.current === targetId) navigate('/dashboard');
        } catch (error) {
            toast.error(extractErrorMessage(error, 'Could not delete this document.'));
            if (activeDocumentIdRef.current === targetId) setIsDeleting(false);
        }
    };

    const handleClearDocumentChat = async () => {
        if (!documentId) return;
        const targetId = documentId;
        // The session is reused, so a question asked now would be cleared with the rest.
        setIsAnswering(true);
        // The Clear button is about to be disabled, and keyboard focus would go with it.
        questionRef.current?.focus();
        try {
            await apiClient.delete(`/memory/doc-${targetId}`);
            if (activeDocumentIdRef.current !== targetId) return;
            // History still on its way would bring back what was just cleared.
            historyRequestRef.current?.abort();
            setChatHistory([]);
            toast.success('Document conversation cleared.');
        } catch (error) {
            if (activeDocumentIdRef.current !== targetId) return;
            toast.error(extractErrorMessage(error, 'Could not clear this conversation.'));
        } finally {
            if (activeDocumentIdRef.current === targetId) setIsAnswering(false);
        }
    };

    const handleAskQuestion = async () => {
        if (!question.trim() || !documentId || isAnswering) return;
        const targetId = documentId;
        const promptText = question.trim();
        setIsAnswering(true);
        setQuestion('');

        const append = (entry: DocumentChatEntry) => setChatHistory((prev) => [...prev, entry]);
        append({ role: 'user', content: promptText });

        try {
            const response = await apiClient.post(
                '/chat',
                buildDocumentChatPayload({
                    question: promptText,
                    documentId: targetId,
                    ragTopK: 3,
                }),
                { timeout: CHAT_TIMEOUT_MS },
            );
            if (activeDocumentIdRef.current !== targetId) return;

            append({
                role: 'assistant',
                ...answerFields(response.data),
                sources: response.data.sources ?? [],
            });
        } catch (error) {
            if (activeDocumentIdRef.current !== targetId) return;
            const msg = extractErrorMessage(error, 'Failed to get an answer.');
            toast.error(msg);
            append({ role: 'assistant', content: msg, error: msg });
        } finally {
            if (activeDocumentIdRef.current === targetId) {
                setIsAnswering(false);
            }
        }
    };

    if (isLoading) return <CircularProgress />;

    if (!documentData) {
        return (
            <Alert severity="error" role="alert">
                {loadError || 'This document could not be loaded.'}
            </Alert>
        );
    }

    const metadata = documentData.result?.metadata ?? {};
    const insights = documentData.ai_insights ?? {};
    const ocrPages: number[] = Array.isArray(metadata.ocr_pages) ? metadata.ocr_pages : [];
    const outcome = comparison && describeComparison(comparison);
    const pii = insights.pii;
    const piiNotice = getPiiNoticeState(pii);
    const entities = insights.entities ?? {};
    const text = documentData.result?.original_text;

    return (
        <Grid container spacing={3}>
            <Grid item xs={12}>
                <Typography variant="h5" sx={{ overflowWrap: 'anywhere' }}>
                    {documentData.filename || 'Document'}
                </Typography>

                <Stack direction="row" spacing={1} sx={{ mt: 1, flexWrap: 'wrap', gap: 1 }}>
                    <Chip
                        size="small"
                        label={documentData.status}
                        color={
                            documentData.status === 'completed'
                                ? 'success'
                                : documentData.status === 'failed'
                                  ? 'error'
                                  : 'default'
                        }
                    />
                    {documentData.page_count ? (
                        <Chip
                            size="small"
                            variant="outlined"
                            label={plural(documentData.page_count, 'page')}
                        />
                    ) : null}
                    {documentData.word_count ? (
                        <Chip
                            size="small"
                            variant="outlined"
                            label={plural(documentData.word_count, 'word')}
                        />
                    ) : null}
                    <Chip
                        size="small"
                        variant="outlined"
                        label={plural(documentData.chunk_count ?? 0, 'searchable chunk')}
                    />

                    {ocrPages.length > 0 && (
                        <Tooltip describeChild title="These pages had no text layer and were read with OCR. Check them against the original before relying on an answer drawn from them.">
                            <Chip
                                size="small"
                                color="info"
                                variant="outlined"
                                icon={<DocumentScanner sx={{ fontSize: 16 }} />}
                                label={`OCR: page${ocrPages.length > 1 ? 's' : ''} ${ocrPages.join(', ')}`}
                            />
                        </Tooltip>
                    )}

                    {unreadNotices(documentData).map((notice) => (
                        <Tooltip
                            key={notice}
                            describeChild
                            title="Searches, answers and comparisons work without what is missing."
                        >
                            <Chip
                                size="small"
                                color="warning"
                                variant="outlined"
                                icon={<WarningAmber sx={{ fontSize: 16 }} />}
                                label={notice}
                            />
                        </Tooltip>
                    ))}

                    {isKeywordOnly(documentData) && (
                        <Tooltip describeChild title="No embedding model was loaded when this document was indexed, so it is matched on keywords rather than meaning.">
                            <Chip
                                size="small"
                                color="warning"
                                variant="outlined"
                                icon={<WarningAmber sx={{ fontSize: 16 }} />}
                                label="Keyword-only index"
                            />
                        </Tooltip>
                    )}

                    <Button
                        size="small"
                        startIcon={<Download />}
                        onClick={handleDownload}
                        sx={{ ml: 'auto' }}
                    >
                        Original
                    </Button>
                    <Button size="small" startIcon={<Description />} onClick={handleExport}>
                        Export
                    </Button>
                    <Button
                        size="small"
                        color="error"
                        startIcon={<DeleteOutline />}
                        onClick={() => setDeleteOpen(true)}
                    >
                        Delete
                    </Button>
                </Stack>

                {stillProcessing && (
                    <Alert severity="info" role="status" sx={{ mt: 2 }}>
                        Still processing. This page updates by itself when the document is ready;
                        until then, questions about it cannot be answered.
                    </Alert>
                )}

                {documentData.error && (
                    <Alert severity="error" role="alert" sx={{ mt: 2 }}>
                        {documentData.error}
                    </Alert>
                )}

                {piiNotice.kind !== 'none' && (
                    <Alert severity={piiNotice.kind} icon={<PrivacyTip />} sx={{ mt: 2 }}>
                        {piiNotice.message}
                    </Alert>
                )}
            </Grid>

            <Grid item xs={12} md={6}>
                <Paper sx={{ p: 2, height: '70vh', overflowY: 'auto' }}>
                    {insights.summary && (
                        <>
                            <Typography variant="h6">
                                {insights.summary_source === 'verbatim'
                                    ? 'Document text'
                                    : 'Summary'}
                            </Typography>
                            <Typography variant="caption" color="text.secondary">
                                {SUMMARY_CAPTIONS[insights.summary_source ?? 'llm'] ??
                                    SUMMARY_CAPTIONS.llm}
                            </Typography>
                            <Typography paragraph sx={{ mt: 1 }}>
                                {insights.summary}
                            </Typography>
                            <Divider sx={{ my: 2 }} />
                        </>
                    )}

                    {Object.keys(entities).length > 0 && (
                        <>
                            <Typography variant="h6">Extracted details</Typography>
                            <Box sx={{ mt: 1 }}>
                                {Object.entries(entities).map(([type, values]) => (
                                    <Box key={type} sx={{ mb: 1 }}>
                                        <Typography variant="caption" color="text.secondary">
                                            {type}
                                        </Typography>
                                        <Box
                                            sx={{
                                                display: 'flex',
                                                flexWrap: 'wrap',
                                                gap: 0.5,
                                                mt: 0.5,
                                            }}
                                        >
                                            {(Array.isArray(values) ? values : []).map((value) => (
                                                <Chip
                                                    key={`${type}-${value}`}
                                                    size="small"
                                                    label={value}
                                                />
                                            ))}
                                        </Box>
                                    </Box>
                                ))}
                            </Box>
                            <Divider sx={{ my: 2 }} />
                        </>
                    )}

                    <Typography variant="h6">Extracted text</Typography>
                    <Typography
                        paragraph
                        sx={{ whiteSpace: 'pre-wrap', fontSize: '0.85rem', mt: 1 }}
                    >
                        {text && text.trim()
                            ? text
                            : stillProcessing
                              ? 'Still processing. The text appears here when it is ready.'
                              : 'No text was extracted from this document.'}
                    </Typography>
                </Paper>
            </Grid>

            <Grid item xs={12} md={6}>
                <Paper sx={{ p: 2, height: '70vh', display: 'flex', flexDirection: 'column' }}>
                    <Box
                        sx={{
                            display: 'flex',
                            justifyContent: 'space-between',
                            alignItems: 'center',
                            mb: 1,
                        }}
                    >
                        <Typography variant="h6">Ask about this document</Typography>
                        {chatHistory.length > 0 && (
                            <Button
                                size="small"
                                startIcon={<DeleteSweep fontSize="small" />}
                                onClick={handleClearDocumentChat}
                                disabled={isAnswering}
                            >
                                Clear
                            </Button>
                        )}
                    </Box>
                    <Typography variant="caption" color="text.secondary" sx={{ mb: 1.5 }}>
                        This conversation lasts until the server restarts.
                    </Typography>

                    <Box
                        ref={conversationRef}
                        role="log"
                        aria-label="Conversation about this document"
                        sx={{ flexGrow: 1, overflowY: 'auto', mb: 2 }}
                    >
                        {chatHistory.length === 0 && (
                            <Typography variant="body2" color="text.secondary">
                                Answers here are drawn only from this document, and say so when
                                nothing in it supports the question.
                            </Typography>
                        )}
                        {chatHistory.map((entry, index) => (
                            <Box
                                key={index}
                                sx={{
                                    mb: 1.5,
                                    textAlign: entry.role === 'user' ? 'right' : 'left',
                                }}
                            >
                                <Typography
                                    variant="caption"
                                    color="text.secondary"
                                    sx={{ display: 'block', mb: 0.25 }}
                                >
                                    {entry.role}
                                </Typography>
                                <Paper
                                    role={entry.error ? 'alert' : undefined}
                                    sx={{
                                        p: 1.25,
                                        display: 'inline-block',
                                        textAlign: 'left',
                                        maxWidth: '92%',
                                        bgcolor:
                                            entry.role === 'user' ? 'primary.main' : 'background.paper',
                                        color:
                                            entry.role === 'user'
                                                ? 'primary.contrastText'
                                                : entry.error
                                                  ? 'error.main'
                                                  : 'text.primary',
                                    }}
                                >
                                    <Typography
                                        variant="body2"
                                        sx={{ whiteSpace: 'pre-wrap', color: 'inherit' }}
                                    >
                                        {entry.content}
                                    </Typography>
                                    {entry.truncated && (
                                        <Typography
                                            variant="caption"
                                            color="text.secondary"
                                            sx={{ display: 'block', mt: 0.75 }}
                                        >
                                            {CUT_OFF_NOTE}
                                        </Typography>
                                    )}
                                </Paper>

                                {entry.role === 'assistant' && !entry.error && (
                                    <Stack
                                        direction="row"
                                        spacing={0.75}
                                        sx={{ mt: 0.75, flexWrap: 'wrap', gap: 0.75 }}
                                    >
                                        {entry.grounded === undefined ? (
                                            <Typography variant="caption" color="text.secondary">
                                                {TEXT_ONLY_NOTE}
                                            </Typography>
                                        ) : (
                                            <AnswerBasisChip
                                                grounded={entry.grounded}
                                                hasSources={Boolean(entry.sources?.length)}
                                                documents="this document"
                                            />
                                        )}
                                        {entry.embeddingsAreReal === false && (
                                            <Tooltip describeChild title="No embedding model is loaded, so search is matching keywords rather than meaning.">
                                                <Chip
                                                    size="small"
                                                    variant="outlined"
                                                    color="warning"
                                                    icon={<WarningAmber sx={{ fontSize: 14 }} />}
                                                    label="Keyword-only search"
                                                />
                                            </Tooltip>
                                        )}
                                    </Stack>
                                )}

                                {entry.role === 'assistant' &&
                                    entry.sources &&
                                    entry.sources.length > 0 && (
                                        <Box
                                            sx={{
                                                mt: 1,
                                                pl: 1.25,
                                                borderLeft: `2px solid ${palette.ochreDim}`,
                                            }}
                                        >
                                            <Typography
                                                variant="caption"
                                                sx={{ color: 'primary.main', fontWeight: 600 }}
                                            >
                                                Sources ({entry.sources.length})
                                            </Typography>
                                            {entry.embeddingsAreReal && (
                                                <Typography
                                                    variant="caption"
                                                    color="text.secondary"
                                                    sx={{ display: 'block' }}
                                                >
                                                    {SOURCE_ORDER_NOTE}
                                                </Typography>
                                            )}
                                            {entry.sources.map((src) => (
                                                <Box key={src.chunk_id} sx={{ mt: 0.5 }}>
                                                    <Stack
                                                        direction="row"
                                                        spacing={0.75}
                                                        alignItems="center"
                                                        sx={{ flexWrap: 'wrap' }}
                                                    >
                                                        {src.page_number != null && (
                                                            <Chip
                                                                size="small"
                                                                variant="outlined"
                                                                label={`p. ${src.page_number}`}
                                                                sx={{ height: 20 }}
                                                            />
                                                        )}
                                                        <Typography
                                                            variant="caption"
                                                            color="text.secondary"
                                                        >
                                                            {similarityLabel(
                                                                src.score,
                                                                entry.embeddingsAreReal,
                                                            )}
                                                        </Typography>
                                                    </Stack>
                                                    <Typography
                                                        variant="caption"
                                                        sx={{
                                                            display: 'block',
                                                            fontFamily: 'monospace',
                                                            color: 'text.secondary',
                                                            mt: 0.25,
                                                        }}
                                                    >
                                                        {src.content_preview}
                                                    </Typography>
                                                </Box>
                                            ))}
                                        </Box>
                                    )}
                            </Box>
                        ))}
                    </Box>

                    <Box sx={{ display: 'flex' }}>
                        <TextField
                            fullWidth
                            size="small"
                            inputRef={questionRef}
                            label="Ask a question about the document"
                            value={question}
                            onChange={(e) => setQuestion(e.target.value)}
                            onKeyDown={(e) => {
                                if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                                    e.preventDefault();
                                    handleAskQuestion();
                                }
                            }}
                        />
                        <Button
                            variant="contained"
                            onClick={handleAskQuestion}
                            disabled={isAnswering || !question.trim()}
                            sx={{ ml: 1 }}
                        >
                            {isAnswering ? <CircularProgress size={22} color="inherit" /> : 'Ask'}
                        </Button>
                    </Box>
                </Paper>
            </Grid>

            <Grid item xs={12}>
                <Paper sx={{ p: 2 }}>
                    <Typography variant="h6" gutterBottom>
                        Compare with another document
                    </Typography>
                    <Typography variant="body2" color="text.secondary" gutterBottom>
                        Differences are computed from the text of both documents, so nothing here is
                        generated.
                    </Typography>

                    <Stack direction="row" spacing={1} sx={{ mt: 2, alignItems: 'center' }}>
                        <Select
                            size="small"
                            displayEmpty
                            value={compareWith}
                            inputProps={{ 'aria-label': 'Document to compare with' }}
                            onChange={(e) => {
                                setCompareWith(e.target.value);
                                setComparison(null);
                            }}
                            disabled={isComparing}
                            sx={{ width: { xs: 260, sm: 360 }, minWidth: 0 }}
                        >
                            <MenuItem value="">
                                <em>Choose a document…</em>
                            </MenuItem>
                            {otherDocuments.map((doc) => (
                                <MenuItem
                                    key={doc.document_id}
                                    value={doc.document_id}
                                    // Names that begin alike differ only at the end.
                                    sx={{ whiteSpace: 'normal', overflowWrap: 'anywhere' }}
                                >
                                    {doc.filename || UNNAMED_DOCUMENT}
                                </MenuItem>
                            ))}
                        </Select>
                        <Button
                            variant="outlined"
                            startIcon={<CompareArrows />}
                            onClick={handleCompare}
                            disabled={!compareWith || isComparing}
                            sx={{ flexShrink: 0 }}
                        >
                            {isComparing ? <CircularProgress size={20} /> : 'Compare'}
                        </Button>
                    </Stack>

                    {otherDocuments.length === 0 && (
                        <Typography variant="body2" color="text.secondary" sx={{ mt: 2 }}>
                            Upload a second document to compare this one against.
                        </Typography>
                    )}

                    {comparison && outcome && (
                        <Box sx={{ mt: 2 }}>
                            <Stack
                                direction="row"
                                spacing={1}
                                sx={{ mb: 2, flexWrap: 'wrap', gap: 1 }}
                            >
                                <Chip size="small" label={outcome.unchangedLabel} />
                                <Chip size="small" label={`${comparison.changed} changed`} />
                                <Chip size="small" label={`${comparison.added} added`} />
                                <Chip size="small" label={`${comparison.removed} removed`} />
                            </Stack>

                            {outcome.unread && (
                                <Alert severity="warning" sx={{ mb: 2 }}>
                                    {outcome.unread}
                                </Alert>
                            )}

                            {outcome.noChanges && (
                                <Alert severity={outcome.unread ? 'info' : 'success'}>
                                    {outcome.noChanges}
                                </Alert>
                            )}

                            {comparison.changes.map((change, index) => {
                                const changeColor = CHANGE_COLOURS[change.kind] ?? palette.graphite;
                                return (
                                    <Box
                                        key={index}
                                        sx={{
                                            mb: 1.5,
                                            pl: 1.5,
                                            borderLeft: `3px solid ${changeColor}`,
                                        }}
                                    >
                                        <Typography variant="caption" sx={{ color: changeColor }}>
                                            {change.kind}
                                            {formatComparisonPageLabel(
                                                change.left_page,
                                                change.right_page,
                                            )}
                                        </Typography>
                                        {change.left.map((paragraph, i) => (
                                            <Typography
                                                key={`l-${i}`}
                                                variant="body2"
                                                sx={{ textDecoration: 'line-through', opacity: 0.7 }}
                                            >
                                                {paragraph}
                                            </Typography>
                                        ))}
                                        {change.right.map((paragraph, i) => (
                                            <Typography key={`r-${i}`} variant="body2">
                                                {paragraph}
                                            </Typography>
                                        ))}
                                    </Box>
                                );
                            })}

                            {comparison.truncated && (
                                <Alert severity="info">
                                    Only the first {comparison.changes.length} changes are shown.
                                </Alert>
                            )}
                        </Box>
                    )}
                </Paper>
            </Grid>

            <Dialog
                open={deleteOpen}
                onClose={() => !isDeleting && setDeleteOpen(false)}
                aria-labelledby="delete-document-dialog-title"
                aria-describedby="delete-document-dialog-description"
            >
                <DialogTitle id="delete-document-dialog-title">Delete document</DialogTitle>
                <DialogContent>
                    <DialogContentText
                        id="delete-document-dialog-description"
                        sx={{ overflowWrap: 'anywhere' }}
                    >
                        Delete <strong>{documentData.filename || UNNAMED_DOCUMENT}</strong>? This removes
                        the stored file, extracted text, and search index entries permanently.
                    </DialogContentText>
                </DialogContent>
                <DialogActions>
                    <Button onClick={() => setDeleteOpen(false)} disabled={isDeleting}>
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
        </Grid>
    );
};

export default DocumentViewer;
