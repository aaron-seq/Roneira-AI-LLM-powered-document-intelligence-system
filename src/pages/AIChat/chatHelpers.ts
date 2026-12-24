const CHAT_SESSION_KEY_PREFIX = 'roneira.chat.session.';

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
    documentsWaiting?: number;
    /** The model stopped at its length limit. */
    truncated?: boolean;
    /** Filled in from the server's history, without sources or warnings. */
    textOnly?: boolean;
    error?: string;
    /** An answer the server held once but no longer does, e.g. after a restart. */
    forgotten?: boolean;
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

export const LEFT_EARLY = 'No answer arrived while this page was open.';

/** For an answer from the server's history, which holds nothing but the text. */
export const TEXT_ONLY_NOTE =
    'The sources and warnings of this answer were not kept. Ask again to see them.';

export const CUT_OFF_NOTE = 'This answer was cut off at the length limit.';

export const SOURCE_ORDER_NOTE =
    'Matching words count too, so the order can differ from the percentages.';

/**
 * What a source's score says to a reader. Without an embedding model it only
 * reflects shared words and separates nothing, so then there is no number.
 */
export function similarityLabel(score: number, embeddingsAreReal?: boolean): string | null {
    return embeddingsAreReal ? `${Math.round(score * 100)}% similar in meaning` : null;
}

/** How many documents an answer can use; `null` until the server has said it. */
export function searchableLabel(count: number | 'unknown' | null): string {
    if (count === null) return 'Counting your documents…';
    if (count === 'unknown') return 'Could not count your documents';
    return `${count} document${count === 1 ? '' : 's'} available`;
}

/** Says that an answer may miss something, because not every document was searched. */
export function waitingLabel(count: number): string {
    return `${count} document${count === 1 ? '' : 's'} not searched yet`;
}

/**
 * What a page shows of a `/chat` response. An older server leaves fields out.
 *
 * Without a search the documents had no part in the answer, so it carries no
 * label that says they do or do not support it.
 */
export function answerFields(
    reply: {
        message: string;
        grounded?: boolean;
        embeddings_are_real?: boolean;
        answer_truncated?: boolean;
        documents_waiting?: number;
    },
    { searched } = { searched: true },
) {
    return {
        content: reply.message,
        grounded: searched ? reply.grounded : undefined,
        embeddingsAreReal: searched ? reply.embeddings_are_real : undefined,
        truncated: reply.answer_truncated === true,
        ...(searched && reply.documents_waiting
            ? { documentsWaiting: reply.documents_waiting }
            : {}),
    };
}

function isStoredAnswer(messages: ChatMessageLike[], index: number): boolean {
    const answer = messages[index];
    return (
        answer.role === 'assistant' &&
        messages[index - 1]?.role === 'user' &&
        !answer.isLoading &&
        !answer.error &&
        !answer.forgotten
    );
}

/**
 * How many messages the server should be holding for these turns.
 *
 * Only answered questions count. A rejected request (400, 401, 429) stores
 * nothing and a 500 can store the question without an answer, so every send
 * passes this as `truncate_history_to` to drop such leftovers and keep both
 * sides aligned.
 */
export function countStoredMessages(messages: ChatMessageLike[]): number {
    return messages.filter((_, index) => isStoredAnswer(messages, index)).length * 2;
}

/**
 * Ids of the answers on screen that are missing from the server's history.
 *
 * The same text can appear many times ("The language model is not running"), so
 * the order decides which one is missing. If the server holds the first turns, the
 * rest are missing. Otherwise it restarted, and holds the newest: match backwards,
 * each server answer once.
 */
export function findForgottenAnswerIds(
    messages: ChatMessageLike[],
    serverMessages: Array<{ role: string; content: string }>,
): Set<string> {
    const onScreen = messages.flatMap((m, i) =>
        isStoredAnswer(messages, i) ? [{ ...m, question: messages[i - 1].content }] : [],
    );
    const stored = serverMessages.flatMap((m, i) =>
        m.role === 'assistant' ? [{ ...m, question: serverMessages[i - 1]?.content }] : [],
    );
    const holdsFirstTurns = stored.every(
        (turn, i) =>
            turn.content === onScreen[i]?.content && turn.question === onScreen[i].question,
    );
    if (holdsFirstTurns) return new Set(onScreen.slice(stored.length).map((m) => m.id));

    const onServer = stored.map((turn) => turn.content);
    const forgotten = new Set<string>();
    for (const answer of onScreen.reverse()) {
        const match = onServer.lastIndexOf(answer.content);
        if (match === -1) forgotten.add(answer.id);
        else onServer.length = match;
    }
    return forgotten;
}

/** Fill in the last answer if the server finished it after the page had closed. */
export function withLateAnswer<T extends ChatMessageLike>(
    messages: T[],
    serverMessages: Array<{ role: string; content: string }>,
): T[] {
    const last = messages.at(-1);
    const [question, answer] = serverMessages.slice(-2);
    const isFinished =
        last?.error === INTERRUPTED &&
        answer?.role === 'assistant' &&
        question.role === 'user' &&
        question.content === messages.at(-2)?.content &&
        // The same question may have been asked before. If this turn is that one, the
        // answer on screen would be missing from the server's history without it.
        findForgottenAnswerIds(messages, serverMessages).size ===
            findForgottenAnswerIds(messages, serverMessages.slice(0, -2)).size;
    if (!isFinished) return messages;
    const lateAnswer = { ...last, content: answer.content, error: undefined, textOnly: true };
    return [...messages.slice(0, -1), lateAnswer];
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

    const truncateHistoryTo = countStoredMessages(messages.slice(0, userIdx));

    const nextMessages = messages.slice(0, targetIdx + 1).map((msg, idx) =>
        idx === targetIdx
            ? {
                  ...msg,
                  isLoading: true,
                  content: '',
                  references: undefined,
                  grounded: undefined,
                  embeddingsAreReal: undefined,
                  documentsWaiting: undefined,
                  truncated: undefined,
                  textOnly: undefined,
                  error: undefined,
                  forgotten: undefined,
              }
            : msg,
    );

    return { nextMessages, userMessage, truncateHistoryTo };
}

export function deriveModelDisplay(
    activeModel: string | null,
    llmHealth?: { status?: string; detail?: string } | null,
): { label: string; isDegraded: boolean; detail?: string } {
    if (llmHealth?.status === 'starting') {
        return { label: 'Model downloading', isDegraded: true, detail: llmHealth.detail };
    }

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

const INTERRUPTED = `${LEFT_EARLY} Reload it to look again, or regenerate the answer.`;

/** What a message says. The server drops an unfinished turn once more is asked. */
export function shownText(message: ChatMessageLike, isLast: boolean): string {
    return message.error === INTERRUPTED && !isLast
        ? `${LEFT_EARLY} Regenerate it to get one.`
        : message.content;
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
            // Replaced as soon as the answer arrives. If the page is left first,
            // this keeps the question answerable instead of stranding it.
            .map((msg) =>
                msg.isLoading
                    ? { ...msg, isLoading: false, content: INTERRUPTED, error: INTERRUPTED }
                    : msg,
            )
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

/** Remove every stored conversation, or everyone's but `keepUserId`'s. */
export function clearAllChatSessions(
    storage: StorageLike | undefined,
    keepUserId?: string,
): void {
    if (!storage) return;
    try {
        if (typeof storage.length === 'number' && typeof storage.key === 'function') {
            const keep = keepUserId ? getChatSessionKey(keepUserId) : null;
            const keysToRemove: string[] = [];
            for (let i = 0; i < storage.length; i += 1) {
                const key = storage.key(i);
                if (key && key !== keep && key.startsWith(CHAT_SESSION_KEY_PREFIX)) {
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
