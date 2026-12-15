export const CHAT_SESSION_KEY_PREFIX = 'roneira.chat.session.';

export interface ChatRequestPayload {
    message: string;
    session_id: string;
    use_rag: boolean;
    rag_top_k: number;
    document_id: string | null;
    truncate_history_to?: number;
}

export interface ChatMessageLike {
    id: string;
    role: 'user' | 'assistant';
    content: string;
    timestamp: Date | string;
    isLoading?: boolean;
    references?: unknown[];
    grounded?: boolean;
    embeddingsAreReal?: boolean;
    error?: string;
}

export interface PersistedChatState {
    sessionId: string;
    messages: ChatMessageLike[];
}

export interface StorageLike {
    getItem(key: string): string | null;
    setItem(key: string, value: string): void;
    removeItem(key: string): void;
    readonly length?: number;
    key?(index: number): string | null;
}

export function buildChatRequestPayload(opts: {
    message: string;
    sessionId: string;
    useRag: boolean;
    detailedMode: boolean;
    documentId?: string | null;
    truncateHistoryTo?: number;
}): ChatRequestPayload {
    const payload: ChatRequestPayload = {
        message: opts.message,
        session_id: opts.sessionId,
        use_rag: opts.useRag,
        rag_top_k: opts.detailedMode ? 8 : 3,
        document_id: opts.documentId ?? null,
    };
    if (typeof opts.truncateHistoryTo === 'number' && opts.truncateHistoryTo >= 0) {
        payload.truncate_history_to = opts.truncateHistoryTo;
    }
    return payload;
}

export function prepareRegenerate<T extends ChatMessageLike>(
    messages: T[],
    targetAssistantId: string,
): { nextMessages: T[]; userMessage: T; truncateHistoryTo: number } | null {
    const targetIdx = messages.findIndex((m) => m.id === targetAssistantId);
    if (targetIdx <= 0) return null;

    const userIdx = targetIdx - 1;
    const userMessage = messages[userIdx];
    if (!userMessage || userMessage.role !== 'user') return null;

    // Count persisted backend turns strictly before the regenerated user turn
    // (excluding UI-only welcome banner).
    const truncateHistoryTo = messages
        .slice(0, userIdx)
        .filter((m) => m.id !== 'welcome').length;

    const nextMessages = messages.slice(0, targetIdx + 1).map((msg, idx) =>
        idx === targetIdx
            ? {
                  ...msg,
                  isLoading: true,
                  content: '',
                  references: undefined,
                  grounded: undefined,
                  embeddingsAreReal: undefined,
                  error: undefined,
              }
            : msg,
    );

    return { nextMessages, userMessage, truncateHistoryTo };
}

export function deriveModelDisplay(
    activeModel: string | null,
    llmHealth?: { status?: string; detail?: string } | null,
): { label: string; isDegraded: boolean; detail?: string } {
    if (llmHealth && llmHealth.status && llmHealth.status !== 'ok') {
        return {
            label: activeModel ? `${activeModel} (degraded)` : 'LLM unavailable',
            isDegraded: true,
            detail: llmHealth.detail,
        };
    }

    if (activeModel && activeModel.trim()) {
        return { label: activeModel.trim(), isDegraded: false };
    }

    if (llmHealth?.status === 'ok') {
        return { label: 'Server default (pending reply)', isDegraded: false };
    }

    return { label: 'Checking server...', isDegraded: false };
}

export function getChatSessionKey(userId?: string | null): string {
    return `${CHAT_SESSION_KEY_PREFIX}${userId || 'anonymous'}`;
}

export function saveChatSession(
    storage: StorageLike | undefined,
    userId: string | null | undefined,
    state: PersistedChatState,
): void {
    if (!storage) return;
    try {
        const sanitizedMessages = state.messages
            .filter((msg) => !msg.isLoading)
            .map((msg) => ({
                ...msg,
                timestamp:
                    msg.timestamp instanceof Date
                        ? msg.timestamp.toISOString()
                        : String(msg.timestamp),
            }));
        storage.setItem(
            getChatSessionKey(userId),
            JSON.stringify({
                sessionId: state.sessionId,
                messages: sanitizedMessages,
            }),
        );
    } catch {
        // Ignore quota or storage restriction errors cleanly.
    }
}

export function loadChatSession(
    storage: StorageLike | undefined,
    userId: string | null | undefined,
): PersistedChatState | null {
    if (!storage) return null;
    try {
        const raw = storage.getItem(getChatSessionKey(userId));
        if (!raw) return null;
        const parsed = JSON.parse(raw) as unknown;
        if (!parsed || typeof parsed !== 'object') return null;
        const record = parsed as Record<string, unknown>;
        if (typeof record.sessionId !== 'string' || !record.sessionId.trim()) return null;
        if (!Array.isArray(record.messages)) return null;

        const messages: ChatMessageLike[] = record.messages
            .filter(
                (entry): entry is Record<string, unknown> =>
                    Boolean(entry) &&
                    typeof entry === 'object' &&
                    typeof (entry as Record<string, unknown>).id === 'string' &&
                    ((entry as Record<string, unknown>).role === 'user' ||
                        (entry as Record<string, unknown>).role === 'assistant'),
            )
            .map((entry) => ({
                ...(entry as unknown as ChatMessageLike),
                content: typeof entry.content === 'string' ? entry.content : '',
                isLoading: false,
                timestamp: new Date(
                    typeof entry.timestamp === 'string' || typeof entry.timestamp === 'number'
                        ? entry.timestamp
                        : Date.now(),
                ),
            }));

        return {
            sessionId: record.sessionId,
            messages,
        };
    } catch {
        return null;
    }
}

export function clearChatSession(
    storage: StorageLike | undefined,
    userId?: string | null,
): void {
    if (!storage) return;
    try {
        storage.removeItem(getChatSessionKey(userId));
    } catch {
        // Ignore storage errors cleanly.
    }
}

export function clearAllChatSessions(storage: StorageLike | undefined): void {
    if (!storage) return;
    try {
        if (typeof storage.length === 'number' && typeof storage.key === 'function') {
            const keysToRemove: string[] = [];
            for (let i = 0; i < storage.length; i += 1) {
                const key = storage.key(i);
                if (key && key.startsWith(CHAT_SESSION_KEY_PREFIX)) {
                    keysToRemove.push(key);
                }
            }
            for (const key of keysToRemove) {
                storage.removeItem(key);
            }
        }
    } catch {
        // Ignore storage errors cleanly.
    }
}
