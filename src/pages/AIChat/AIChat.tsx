import { useCallback, useEffect, useRef, useState } from 'react';
import {
    Alert,
    Box,
    Button,
    Chip,
    CircularProgress,
    Collapse,
    Divider,
    Drawer,
    FormControlLabel,
    IconButton,
    Paper,
    Switch,
    TextField,
    Tooltip,
    Typography,
} from '@mui/material';
import { alpha } from '@mui/material/styles';
import ArrowBack from '@mui/icons-material/ArrowBack';
import AttachFile from '@mui/icons-material/AttachFile';
import AutoAwesome from '@mui/icons-material/AutoAwesome';
import ContentCopy from '@mui/icons-material/ContentCopy';
import DeleteSweep from '@mui/icons-material/DeleteSweep';
import Description from '@mui/icons-material/Description';
import Download from '@mui/icons-material/Download';
import ExpandLess from '@mui/icons-material/ExpandLess';
import ExpandMore from '@mui/icons-material/ExpandMore';
import Refresh from '@mui/icons-material/Refresh';
import Send from '@mui/icons-material/Send';
import Settings from '@mui/icons-material/Settings';
import ThumbDown from '@mui/icons-material/ThumbDown';
import ThumbUp from '@mui/icons-material/ThumbUp';
import WarningAmber from '@mui/icons-material/WarningAmber';
import { useNavigate } from 'react-router-dom';
import toast from 'react-hot-toast';
import AnswerBasisChip from '../../components/UI/AnswerBasisChip';
import { apiClient, CHAT_TIMEOUT_MS } from '../../api/client';
import { UNNAMED_DOCUMENT } from '../../api/documents';
import { useAuth } from '../../contexts/AuthContext';
import { palette } from '../../styles/palette';
import { extractErrorMessage } from '../../utils/errors';
import { copyText } from '../../utils/clipboard';
import { newId } from '../../utils/newId';
import {
    answerFields,
    buildChatRequestPayload,
    clearChatSession,
    countStoredMessages,
    CUT_OFF_NOTE,
    searchableLabel,
    shownText,
    similarityLabel,
    SOURCE_ORDER_NOTE,
    TEXT_ONLY_NOTE,
    deriveModelDisplay,
    waitingLabel,
    withLateAnswer,
    findForgottenAnswerIds,
    loadChatSession,
    prepareRegenerate,
    saveChatSession,
} from './chatHelpers';
import { searchIndexNotice } from '../Dashboard/indicators';

interface DocumentReference {
    document_id: string;
    chunk_id: string;
    filename: string | null;
    page_number: number | null;
    score: number;
    content_preview: string;
}

interface ChatMessage {
    id: string;
    role: 'user' | 'assistant';
    content: string;
    timestamp: Date;
    references?: DocumentReference[];
    isLoading?: boolean;
    grounded?: boolean;
    embeddingsAreReal?: boolean;
    documentsWaiting?: number;
    truncated?: boolean;
    textOnly?: boolean;
    error?: string;
    forgotten?: boolean;
}

interface HealthComponent {
    status?: string;
    detail?: string;
}

const WELCOME_CONTENT =
    'Hello! This is Roneira AI, ready to search your uploaded documents and answer from them, with the pages to check.';

function createWelcomeMessage(): ChatMessage {
    return {
        id: 'welcome',
        role: 'assistant',
        content: WELCOME_CONTENT,
        timestamp: new Date(),
    };
}

function getSafeSessionStorage(): Storage | undefined {
    return typeof window !== 'undefined' ? window.sessionStorage : undefined;
}

const DETAILED_LABEL = 'Detailed context (up to 8 passages instead of 3)';

const AIChat = () => {
    const navigate = useNavigate();
    const { user } = useAuth();
    const userId = user?.user_id;

    const [sessionId, setSessionId] = useState<string>(() => {
        const persisted = loadChatSession(getSafeSessionStorage(), userId);
        return persisted?.sessionId || newId();
    });
    const [messages, setMessages] = useState<ChatMessage[]>(() => {
        const persisted = loadChatSession(getSafeSessionStorage(), userId);
        return persisted && persisted.messages.length > 0
            ? (persisted.messages as ChatMessage[])
            : [createWelcomeMessage()];
    });
    const [inputValue, setInputValue] = useState('');
    const [isLoading, setIsLoading] = useState(false);
    const [searchableCount, setSearchableCount] = useState<number | 'unknown' | null>(null);
    const [detailedMode, setDetailedMode] = useState(false);
    const [expandedRefs, setExpandedRefs] = useState<string[]>([]);
    const [settingsOpen, setSettingsOpen] = useState(false);
    const [ragEnabled, setRagEnabled] = useState(true);
    const [activeModel, setActiveModel] = useState<string | null>(null);
    const [components, setComponents] = useState<Record<string, HealthComponent>>({});

    const conversationRef = useRef<HTMLDivElement>(null);
    const pageRef = useRef<HTMLDivElement>(null);
    const questionRef = useRef<HTMLTextAreaElement>(null);
    const hydratedUserRef = useRef<string | undefined>(userId);

    // Re-hydrate if user identity resolves after mount (e.g. /auth/me check completes).
    useEffect(() => {
        if (hydratedUserRef.current === userId) return;
        hydratedUserRef.current = userId;
        const persisted = loadChatSession(getSafeSessionStorage(), userId);
        if (persisted && persisted.messages.length > 0) {
            setSessionId(persisted.sessionId);
            setMessages(persisted.messages as ChatMessage[]);
        } else {
            setSessionId(newId());
            setMessages([createWelcomeMessage()]);
        }
    }, [userId]);

    // The transcript outlives the server's memory, which a restart empties, and the
    // server finishes an answer that this page did not wait for. Compare the two
    // before relying on the transcript, so it never implies context the server has
    // lost and never counts turns the server does not hold.
    const matchServer = useCallback(
        async (transcript: ChatMessage[], session: string): Promise<ChatMessage[]> => {
            if (!transcript.some((msg) => msg.role === 'user')) return transcript;
            try {
                const response = await apiClient.get<{
                    messages?: Array<{ role: string; content: string }>;
                }>(`/memory/${session}`);
                const stored = response.data?.messages ?? [];
                const complete = withLateAnswer(transcript, stored);
                const forgotten = findForgottenAnswerIds(complete, stored);
                const matched = complete.map((msg) =>
                    forgotten.has(msg.id) ? { ...msg, forgotten: true } : msg,
                );
                const changed = new Map(
                    matched.flatMap((msg, i) => (msg === transcript[i] ? [] : [[msg.id, msg]])),
                );
                // More may have been asked in the meantime.
                if (changed.size > 0) {
                    setMessages((prev) => prev.map((msg) => changed.get(msg.id) ?? msg));
                }
                return matched;
            } catch {
                return transcript;
            }
        },
        [],
    );

    useEffect(() => {
        const opened = loadChatSession(getSafeSessionStorage(), userId);
        if (opened) matchServer(opened.messages as ChatMessage[], opened.sessionId);
    }, [userId, matchServer]);

    // Persist active session & non-loading turns in sessionStorage keyed by user_id.
    useEffect(() => {
        saveChatSession(getSafeSessionStorage(), userId, {
            sessionId,
            messages,
        });
    }, [userId, sessionId, messages]);

    const fetchDocuments = useCallback(async () => {
        try {
            // Only completed documents can be cited, so only those are counted.
            const response = await apiClient.get<{ total?: number }>('/documents', {
                params: { limit: 1, status_filter: 'completed' },
            });
            setSearchableCount(response.data?.total ?? 0);
        } catch {
            setSearchableCount('unknown');
        }
    }, []);

    const fetchHealth = useCallback(async () => {
        try {
            const response = await apiClient.get<{
                components?: Record<string, HealthComponent>;
            }>('/health');
            setComponents(response.data?.components ?? {});
        } catch {
            setComponents({});
        }
    }, []);

    useEffect(() => {
        fetchDocuments();
        fetchHealth();
    }, [fetchDocuments, fetchHealth]);

    // To the start of the last message. The end of a long answer is only its sources.
    useEffect(() => {
        const conversation = conversationRef.current;
        const last = conversation?.lastElementChild;
        if (conversation && last instanceof HTMLElement) {
            conversation.scrollTop = last.offsetTop - conversation.offsetTop - 16;
        }
    }, [messages]);

    // On a small screen, notices can push the conversation out of the window. A question
    // and its answer bring it back.
    useEffect(() => {
        if (!isLoading) return undefined;
        const showConversation = () => pageRef.current?.scrollIntoView({ block: 'end' });
        showConversation();
        return showConversation;
    }, [isLoading]);

    const handleDownload = async (docId: string, filename: string) => {
        try {
            const response = await apiClient.get(`/documents/${docId}/source`, {
                responseType: 'blob',
            });

            const url = window.URL.createObjectURL(new Blob([response.data]));
            const link = document.createElement('a');
            link.href = url;
            link.download = filename;
            document.body.appendChild(link);
            link.click();
            link.remove();
            window.setTimeout(() => window.URL.revokeObjectURL(url), 0);
        } catch (error) {
            toast.error(
                extractErrorMessage(
                    error,
                    'Could not download the source document. It may no longer be retained.',
                ),
            );
        }
    };

    const queryLLM = async (
        query: string,
        isDetailed: boolean,
        truncateHistoryTo: number,
    ) => {
        const payload = buildChatRequestPayload({
            message: query,
            sessionId,
            useRag: ragEnabled,
            detailedMode: isDetailed,
            documentId: null,
            truncateHistoryTo,
        });

        const response = await apiClient.post('/chat', payload, { timeout: CHAT_TIMEOUT_MS });
        if (typeof response.data?.model === 'string' && response.data.model.trim()) {
            setActiveModel(response.data.model.trim());
        }
        return response.data;
    };

    const handleSend = async () => {
        if (!inputValue.trim() || isLoading) return;
        const promptText = inputValue.trim();

        const userMessage: ChatMessage = {
            id: newId(),
            role: 'user',
            content: promptText,
            timestamp: new Date(),
        };

        const assistantMessage: ChatMessage = {
            id: newId(),
            role: 'assistant',
            content: '',
            timestamp: new Date(),
            isLoading: true,
        };

        setMessages((prev) => [...prev, userMessage, assistantMessage]);
        setInputValue('');
        setIsLoading(true);

        try {
            const data = await queryLLM(
                promptText,
                detailedMode,
                countStoredMessages(await matchServer(messages, sessionId)),
            );
            setMessages((prev) =>
                prev.map((msg) =>
                    msg.id === assistantMessage.id
                        ? {
                              ...msg,
                              ...answerFields(data, { searched: ragEnabled }),
                              isLoading: false,
                              references: data.sources,
                              error: undefined,
                          }
                        : msg,
                ),
            );
        } catch (error) {
            const errorMessage = extractErrorMessage(
                error,
                'An error occurred while processing your request.',
            );
            toast.error(errorMessage);
            setMessages((prev) =>
                prev.map((msg) =>
                    msg.id === assistantMessage.id
                        ? {
                              ...msg,
                              content: errorMessage,
                              isLoading: false,
                              error: errorMessage,
                          }
                        : msg,
                ),
            );
        } finally {
            setIsLoading(false);
        }
    };

    const toggleRefExpand = (id: string) => {
        setExpandedRefs((prev) =>
            prev.includes(id) ? prev.filter((r) => r !== id) : [...prev, id],
        );
    };

    const copyToClipboard = async (text: string) => {
        if (await copyText(text)) toast.success('Copied to clipboard');
        else toast.error('Could not copy. Select the text and copy it yourself.');
    };

    const regenerateResponse = async (messageId: string) => {
        if (isLoading) return;
        const target = messages.findIndex((msg) => msg.id === messageId);
        if (
            target < messages.length - 1 &&
            !window.confirm('Regenerating this answer removes the messages after it. Continue?')
        ) {
            return;
        }

        setIsLoading(true);
        // The button goes away while the answer is written, and keyboard focus with it.
        questionRef.current?.focus();
        const current = await matchServer(messages, sessionId);
        const prepared = prepareRegenerate(current, messageId);
        if (!prepared) {
            setIsLoading(false);
            return;
        }
        setMessages(prepared.nextMessages);

        try {
            const data = await queryLLM(
                prepared.userMessage.content,
                detailedMode,
                prepared.truncateHistoryTo,
            );
            setMessages((prev) =>
                prev.map((msg) =>
                    msg.id === messageId
                        ? {
                              ...msg,
                              ...answerFields(data, { searched: ragEnabled }),
                              isLoading: false,
                              references: data.sources,
                              error: undefined,
                          }
                        : msg,
                ),
            );
        } catch (error) {
            const errorMessage = extractErrorMessage(
                error,
                'An error occurred while regenerating.',
            );
            toast.error(errorMessage);
            // Whatever the server did with it, the next request compares histories.
            setMessages(current);
        } finally {
            setIsLoading(false);
        }
    };

    const handleClearChat = () => {
        // Not awaited: the server first finishes any answer it is still writing, and
        // the new conversation has its own session.
        apiClient.delete(`/memory/${sessionId}`).then(
            () => toast.success('Conversation cleared'),
            (error) =>
                toast.error(
                    'Cleared on this page, but the server may keep the conversation until it ' +
                        `restarts. ${extractErrorMessage(error)}`,
                ),
        );
        clearChatSession(getSafeSessionStorage(), userId);
        setExpandedRefs([]);
        setSessionId(newId());
        setMessages([createWelcomeMessage()]);
    };

    const handleFeedback = async (messageId: string, isPositive: boolean) => {
        try {
            await apiClient.post('/feedback', {
                message_id: messageId,
                is_positive: isPositive,
                session_id: sessionId,
            });
            toast.success('Thanks for your feedback! This helps us improve.');
        } catch (error) {
            toast.error(extractErrorMessage(error, 'Failed to submit feedback'));
        }
    };

    const handleAttach = () => {
        navigate('/upload');
        toast('Upload documents here to chat with them.');
    };

    const modelDisplay = deriveModelDisplay(activeModel, components.llm);
    const indexNotice = searchIndexNotice(components);

    return (
        <Box
            ref={pageRef}
            sx={{
                display: 'flex',
                flexDirection: 'column',
                height: { xs: 'calc(100dvh - 88px)', md: 'calc(100dvh - 108px)' },
                // On a small screen the notices, some messages and the question box need
                // more room than this. Then the page scrolls, and the box stays in view.
                minHeight: 'min-content',
                bgcolor: palette.ink,
                border: `1px solid ${palette.rule}`,
                borderRadius: 1.5,
                overflow: 'clip',
                // Room for the tallest question box, which would cover what the Tab key reaches.
                '& :is(a, button, [role="button"])': { scrollMarginBottom: '170px' },
            }}
        >
            {/* Header */}
            <Box
                sx={{
                    p: 2,
                    borderBottom: `1px solid ${palette.rule}`,
                    bgcolor: palette.inkSunken,
                }}
            >
                <Box
                    sx={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        gap: 1.5,
                        flexWrap: 'wrap',
                    }}
                >
                    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.5, flex: '1 1 280px' }}>
                        <IconButton
                            aria-label="Back to dashboard"
                            onClick={() => navigate('/dashboard')}
                            sx={{ color: 'text.secondary' }}
                        >
                            <ArrowBack />
                        </IconButton>
                        <AutoAwesome sx={{ color: 'primary.main', fontSize: 26 }} />
                        <Box>
                            <Typography variant="h6" sx={{ fontWeight: 700, color: 'text.primary' }}>
                                Roneira{' '}
                                <Box component="span" sx={{ color: 'primary.main' }}>
                                    Document Intelligence System
                                </Box>
                            </Typography>
                            <Typography variant="caption" sx={{ color: 'text.secondary' }}>
                                {searchableLabel(searchableCount)} · This conversation lasts
                                until the server restarts.
                            </Typography>
                        </Box>
                    </Box>

                    <Box
                        sx={{
                            display: 'flex',
                            alignItems: 'center',
                            gap: { xs: 0, sm: 1 },
                            minWidth: 0,
                        }}
                    >
                        <Tooltip describeChild title={DETAILED_LABEL}>
                            <Chip
                                label={
                                    detailedMode
                                        ? 'Detailed (up to 8 passages)'
                                        : 'Concise (up to 3 passages)'
                                }
                                onClick={() => setDetailedMode((prev) => !prev)}
                                color={detailedMode ? 'primary' : 'default'}
                                sx={{ fontWeight: 600 }}
                            />
                        </Tooltip>
                        <Tooltip title="Clear chat">
                            <IconButton
                                aria-label="Clear chat"
                                onClick={handleClearChat}
                                disabled={isLoading}
                                sx={{ color: 'text.secondary' }}
                            >
                                <DeleteSweep fontSize="small" />
                            </IconButton>
                        </Tooltip>
                        <Tooltip title="Settings">
                            <IconButton
                                aria-label="Chat settings"
                                onClick={() => setSettingsOpen(true)}
                                sx={{ color: 'text.secondary' }}
                            >
                                <Settings fontSize="small" />
                            </IconButton>
                        </Tooltip>
                    </Box>
                </Box>

                {modelDisplay.isDegraded && (
                    <Alert severity="warning" sx={{ mt: 1.5, py: 0.25 }}>
                        {modelDisplay.detail ||
                            'The language model service is currently degraded or unavailable.'}
                    </Alert>
                )}

                {indexNotice && (
                    <Alert severity="warning" sx={{ mt: 1.5, py: 0.25 }}>
                        {indexNotice}
                    </Alert>
                )}

                {messages.some((msg) => msg.forgotten) && (
                    <Alert severity="info" sx={{ mt: 1.5, py: 0.25 }}>
                        The server no longer has the earlier messages in this conversation, most
                        likely because it restarted. You can still read them here, but new answers
                        will not use them.
                    </Alert>
                )}
            </Box>

            {/* Messages Area */}
            <Box
                ref={conversationRef}
                role="log"
                aria-label="Conversation"
                sx={{
                    flex: '1 0 200px',
                    overflowY: 'auto',
                    scrollBehavior: 'smooth',
                    overflowWrap: 'anywhere',
                    p: { xs: 2, md: 3 },
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 2.5,
                }}
            >
                {messages.map((message, index) => {
                    const isUser = message.role === 'user';
                    return (
                        <Box
                            key={message.id}
                            sx={{
                                display: 'flex',
                                justifyContent: isUser ? 'flex-end' : 'flex-start',
                            }}
                        >
                            <Paper
                                role={message.error ? 'alert' : undefined}
                                sx={{
                                    maxWidth: { xs: '92%', md: '80%' },
                                    p: 2.25,
                                    borderRadius: isUser
                                        ? '18px 18px 4px 18px'
                                        : '18px 18px 18px 4px',
                                    bgcolor: isUser ? 'primary.main' : palette.inkRaised,
                                    color: isUser
                                        ? 'primary.contrastText'
                                        : message.error
                                          ? 'error.main'
                                          : 'text.primary',
                                    border: isUser ? 'none' : `1px solid ${palette.rule}`,
                                }}
                            >
                                {message.isLoading ? (
                                    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.5 }}>
                                        <CircularProgress size={18} color="primary" />
                                        <Typography variant="body2" sx={{ color: 'text.secondary' }}>
                                            Analyzing documents...
                                        </Typography>
                                    </Box>
                                ) : (
                                    <>
                                        <Typography
                                            variant="body1"
                                            sx={{
                                                color: 'inherit',
                                                whiteSpace: 'pre-wrap',
                                                lineHeight: 1.65,
                                            }}
                                        >
                                            {shownText(message, index === messages.length - 1)}
                                        </Typography>

                                        {(message.truncated || message.textOnly) && (
                                            <Typography
                                                variant="caption"
                                                sx={{
                                                    display: 'block',
                                                    mt: 1,
                                                    color: 'text.secondary',
                                                }}
                                            >
                                                {message.textOnly ? TEXT_ONLY_NOTE : CUT_OFF_NOTE}
                                            </Typography>
                                        )}

                                        {message.role === 'assistant' &&
                                            !message.error &&
                                            message.grounded !== undefined && (
                                                <Box
                                                    sx={{
                                                        display: 'flex',
                                                        gap: 1,
                                                        mt: 1.5,
                                                        flexWrap: 'wrap',
                                                    }}
                                                >
                                                    <AnswerBasisChip
                                                        grounded={message.grounded}
                                                        hasSources={Boolean(
                                                            message.references?.length,
                                                        )}
                                                        documents="your documents"
                                                    />
                                                    {message.embeddingsAreReal === false && (
                                                        <Tooltip describeChild title="No embedding model is loaded, so search is matching keywords rather than meaning. Paraphrased questions may miss the right passage.">
                                                            <Chip
                                                                size="small"
                                                                variant="outlined"
                                                                color="warning"
                                                                icon={
                                                                    <WarningAmber
                                                                        sx={{ fontSize: 14 }}
                                                                    />
                                                                }
                                                                label="Keyword-only search"
                                                            />
                                                        </Tooltip>
                                                    )}
                                                    {Boolean(message.documentsWaiting) && (
                                                        <Tooltip describeChild title="These documents are still being processed or prepared for search. Ask again later to include them.">
                                                            <Chip
                                                                size="small"
                                                                variant="outlined"
                                                                color="warning"
                                                                icon={
                                                                    <WarningAmber
                                                                        sx={{ fontSize: 14 }}
                                                                    />
                                                                }
                                                                label={waitingLabel(
                                                                    message.documentsWaiting ?? 0,
                                                                )}
                                                            />
                                                        </Tooltip>
                                                    )}
                                                </Box>
                                            )}

                                        {message.references && message.references.length > 0 && (
                                            <Box
                                                sx={{
                                                    mt: 2,
                                                    pt: 1.5,
                                                    borderTop: `1px solid ${palette.rule}`,
                                                }}
                                            >
                                                <Typography
                                                    variant="caption"
                                                    sx={{
                                                        color: 'primary.main',
                                                        fontWeight: 600,
                                                        display: 'flex',
                                                        alignItems: 'center',
                                                        gap: 0.75,
                                                    }}
                                                >
                                                    <Description sx={{ fontSize: 16 }} />
                                                    Sources ({message.references.length})
                                                </Typography>
                                                {message.embeddingsAreReal && (
                                                    <Typography
                                                        variant="caption"
                                                        color="text.secondary"
                                                    >
                                                        {SOURCE_ORDER_NOTE}
                                                    </Typography>
                                                )}

                                                <Box
                                                    sx={{
                                                        mt: 1,
                                                        display: 'flex',
                                                        flexDirection: 'column',
                                                        gap: 1,
                                                    }}
                                                >
                                                    {message.references.map((ref, idx) => (
                                                        <Box
                                                            key={ref.chunk_id}
                                                            sx={{
                                                                p: 1.25,
                                                                borderRadius: 1.5,
                                                                bgcolor: alpha(palette.ochre, 0.08),
                                                                border: `1px solid ${palette.rule}`,
                                                            }}
                                                        >
                                                            <Box
                                                                sx={{
                                                                    display: 'flex',
                                                                    alignItems: 'center',
                                                                    justifyContent: 'space-between',
                                                                    gap: 1,
                                                                }}
                                                            >
                                                                <Box
                                                                    onClick={() =>
                                                                        toggleRefExpand(ref.chunk_id)
                                                                    }
                                                                    sx={{
                                                                        display: 'flex',
                                                                        alignItems: 'center',
                                                                        gap: 1,
                                                                        flex: 1,
                                                                        minWidth: 0,
                                                                        cursor: 'pointer',
                                                                        flexWrap: 'wrap',
                                                                    }}
                                                                >
                                                                    <Chip
                                                                        label={idx + 1}
                                                                        size="small"
                                                                        sx={{
                                                                            minWidth: 24,
                                                                            height: 24,
                                                                            fontWeight: 700,
                                                                            bgcolor: 'primary.main',
                                                                            color: 'primary.contrastText',
                                                                        }}
                                                                    />
                                                                    <Typography
                                                                        variant="body2"
                                                                        sx={{
                                                                            fontWeight: 500,
                                                                            color: 'text.primary',
                                                                        }}
                                                                    >
                                                                        {ref.filename ?? UNNAMED_DOCUMENT}
                                                                    </Typography>
                                                                    {ref.page_number !== null &&
                                                                        ref.page_number !==
                                                                            undefined && (
                                                                            <Chip
                                                                                label={`p. ${ref.page_number}`}
                                                                                size="small"
                                                                                variant="outlined"
                                                                                color="primary"
                                                                                sx={{ height: 20 }}
                                                                            />
                                                                        )}
                                                                    <Typography
                                                                        variant="caption"
                                                                        sx={{
                                                                            color: 'text.secondary',
                                                                        }}
                                                                    >
                                                                        {similarityLabel(
                                                                            ref.score,
                                                                            message.embeddingsAreReal,
                                                                        )}
                                                                    </Typography>
                                                                </Box>
                                                                <Box
                                                                    sx={{
                                                                        display: 'flex',
                                                                        alignItems: 'center',
                                                                    }}
                                                                >
                                                                    <Tooltip title="Download Document">
                                                                        <IconButton
                                                                            size="small"
                                                                            aria-label={`Download ${ref.filename ?? UNNAMED_DOCUMENT}`}
                                                                            onClick={(e) => {
                                                                                e.stopPropagation();
                                                                                handleDownload(
                                                                                    ref.document_id,
                                                                                    ref.filename ?? UNNAMED_DOCUMENT,
                                                                                );
                                                                            }}
                                                                            sx={{
                                                                                color: 'primary.main',
                                                                                mr: 0.5,
                                                                            }}
                                                                        >
                                                                            <Download fontSize="small" />
                                                                        </IconButton>
                                                                    </Tooltip>
                                                                    <IconButton
                                                                        size="small"
                                                                        aria-label="Source excerpt"
                                                                        aria-expanded={expandedRefs.includes(
                                                                            ref.chunk_id,
                                                                        )}
                                                                        onClick={() =>
                                                                            toggleRefExpand(
                                                                                ref.chunk_id,
                                                                            )
                                                                        }
                                                                    >
                                                                        {expandedRefs.includes(
                                                                            ref.chunk_id,
                                                                        ) ? (
                                                                            <ExpandLess />
                                                                        ) : (
                                                                            <ExpandMore />
                                                                        )}
                                                                    </IconButton>
                                                                </Box>
                                                            </Box>

                                                            <Collapse
                                                                in={expandedRefs.includes(
                                                                    ref.chunk_id,
                                                                )}
                                                            >
                                                                <Typography
                                                                    variant="caption"
                                                                    sx={{
                                                                        display: 'block',
                                                                        mt: 1,
                                                                        color: 'text.secondary',
                                                                        bgcolor: palette.inkSunken,
                                                                        p: 1,
                                                                        borderRadius: 1,
                                                                        fontFamily: 'monospace',
                                                                    }}
                                                                >
                                                                    {ref.content_preview}
                                                                </Typography>
                                                            </Collapse>
                                                        </Box>
                                                    ))}
                                                </Box>
                                            </Box>
                                        )}

                                        {message.role === 'assistant' &&
                                            !message.isLoading &&
                                            message.id !== 'welcome' && (
                                                <Box sx={{ display: 'flex', gap: 0.75, mt: 1.5 }}>
                                                    {!message.error && (
                                                        <Tooltip title="Copy">
                                                            <IconButton
                                                                size="small"
                                                                aria-label="Copy answer"
                                                                onClick={() =>
                                                                    copyToClipboard(message.content)
                                                                }
                                                            >
                                                                <ContentCopy
                                                                    sx={{
                                                                        fontSize: 16,
                                                                        color: 'text.secondary',
                                                                    }}
                                                                />
                                                            </IconButton>
                                                        </Tooltip>
                                                    )}
                                                    <Tooltip title="Regenerate">
                                                        <IconButton
                                                            size="small"
                                                            aria-label="Regenerate answer"
                                                            onClick={() =>
                                                                regenerateResponse(message.id)
                                                            }
                                                            disabled={isLoading}
                                                        >
                                                            <Refresh
                                                                sx={{
                                                                    fontSize: 16,
                                                                    color: 'text.secondary',
                                                                }}
                                                            />
                                                        </IconButton>
                                                    </Tooltip>
                                                    {!message.error && (
                                                        <>
                                                            <Tooltip title="Good response">
                                                                <IconButton
                                                                    size="small"
                                                                    aria-label="Good response"
                                                                    onClick={() =>
                                                                        handleFeedback(
                                                                            message.id,
                                                                            true,
                                                                        )
                                                                    }
                                                                >
                                                                    <ThumbUp
                                                                        sx={{
                                                                            fontSize: 16,
                                                                            color: 'text.secondary',
                                                                        }}
                                                                    />
                                                                </IconButton>
                                                            </Tooltip>
                                                            <Tooltip title="Poor response">
                                                                <IconButton
                                                                    size="small"
                                                                    aria-label="Poor response"
                                                                    onClick={() =>
                                                                        handleFeedback(
                                                                            message.id,
                                                                            false,
                                                                        )
                                                                    }
                                                                >
                                                                    <ThumbDown
                                                                        sx={{
                                                                            fontSize: 16,
                                                                            color: 'text.secondary',
                                                                        }}
                                                                    />
                                                                </IconButton>
                                                            </Tooltip>
                                                        </>
                                                    )}
                                                </Box>
                                            )}
                                    </>
                                )}
                            </Paper>
                        </Box>
                    );
                })}
            </Box>

            {/* Input Area */}
            <Box
                sx={{
                    position: 'sticky',
                    bottom: 0,
                    zIndex: 1,
                    p: 2,
                    borderTop: `1px solid ${palette.rule}`,
                    bgcolor: palette.inkSunken,
                }}
            >
                <Paper
                    sx={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 1,
                        p: 1,
                        pl: 2,
                        borderRadius: 2.5,
                        bgcolor: palette.inkRaised,
                        border: `1px solid ${palette.rule}`,
                        '&:focus-within': {
                            borderColor: 'primary.main',
                        },
                    }}
                >
                    <TextField
                        fullWidth
                        inputRef={questionRef}
                        placeholder="Ask about your documents..."
                        value={inputValue}
                        onChange={(e) => setInputValue(e.target.value)}
                        onKeyDown={(e) => {
                            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                                e.preventDefault();
                                handleSend();
                            }
                        }}
                        multiline
                        maxRows={4}
                        variant="standard"
                        InputProps={{ disableUnderline: true }}
                        sx={{
                            '& .MuiInputBase-input': {
                                color: 'text.primary',
                                fontSize: '0.95rem',
                            },
                        }}
                    />

                    <Tooltip title="Attach document">
                        <IconButton
                            aria-label="Upload documents"
                            onClick={handleAttach}
                            sx={{ color: 'text.secondary' }}
                        >
                            <AttachFile />
                        </IconButton>
                    </Tooltip>

                    <IconButton
                        aria-label="Send message"
                        onClick={handleSend}
                        disabled={!inputValue.trim() || isLoading}
                        sx={{
                            bgcolor: 'primary.main',
                            color: 'primary.contrastText',
                            '&:hover': {
                                bgcolor: palette.ochre,
                                filter: 'brightness(1.08)',
                            },
                            '&.Mui-disabled': {
                                bgcolor: palette.rule,
                                color: 'text.secondary',
                            },
                        }}
                    >
                        <Send fontSize="small" />
                    </IconButton>
                </Paper>
            </Box>

            {/* Settings Drawer */}
            <Drawer
                anchor="right"
                open={settingsOpen}
                onClose={() => setSettingsOpen(false)}
                PaperProps={{
                    sx: {
                        width: 320,
                        bgcolor: palette.inkSunken,
                        borderLeft: `1px solid ${palette.rule}`,
                        p: 3,
                        display: 'flex',
                        flexDirection: 'column',
                    },
                }}
            >
                <Typography variant="h6" sx={{ fontWeight: 700, color: 'text.primary', mb: 2 }}>
                    Chat Settings
                </Typography>

                <Divider sx={{ mb: 2.5 }} />

                <FormControlLabel
                    control={
                        <Switch
                            checked={ragEnabled}
                            onChange={(e) => setRagEnabled(e.target.checked)}
                            color="primary"
                        />
                    }
                    label={<Typography sx={{ color: 'text.primary' }}>Enable RAG</Typography>}
                />
                <Typography variant="caption" sx={{ color: 'text.secondary', display: 'block', mb: 2.5 }}>
                    Retrieve supporting chunks from your uploaded documents before answering.
                </Typography>

                <FormControlLabel
                    control={
                        <Switch
                            checked={detailedMode}
                            onChange={(e) => setDetailedMode(e.target.checked)}
                            color="primary"
                        />
                    }
                    label={
                        <Typography sx={{ color: 'text.primary' }}>{DETAILED_LABEL}</Typography>
                    }
                />
                <Typography variant="caption" sx={{ color: 'text.secondary', display: 'block', mb: 2.5 }}>
                    How many matching passages of your documents the model reads for each answer.
                </Typography>

                <Divider sx={{ mb: 2.5 }} />

                <Typography variant="body2" sx={{ color: 'text.secondary', mb: 1 }}>
                    Model Status
                </Typography>
                <Chip
                    label={modelDisplay.label}
                    size="small"
                    variant="outlined"
                    color={modelDisplay.isDegraded ? 'warning' : 'primary'}
                    sx={{ alignSelf: 'flex-start', mb: 2.5 }}
                />

                <Alert severity="info" sx={{ mb: 2 }}>
                    This conversation lasts until the server restarts.
                </Alert>

                <Box sx={{ mt: 'auto', display: 'flex', flexDirection: 'column', gap: 1 }}>
                    <Button
                        fullWidth
                        variant="outlined"
                        color="error"
                        startIcon={<DeleteSweep />}
                        onClick={handleClearChat}
                        disabled={isLoading}
                    >
                        Clear Chat
                    </Button>
                    <Button fullWidth variant="outlined" onClick={() => setSettingsOpen(false)}>
                        Close
                    </Button>
                </Box>
            </Drawer>
        </Box>
    );
};

export default AIChat;
