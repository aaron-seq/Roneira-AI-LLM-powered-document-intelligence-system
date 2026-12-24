import assert from 'node:assert/strict';
import { test } from 'vitest';
import {
    answerFields,
    buildChatRequestPayload,
    clearAllChatSessions,
    clearChatSession,
    countStoredMessages,
    deriveModelDisplay,
    findForgottenAnswerIds,
    getChatSessionKey,
    loadChatSession,
    prepareRegenerate,
    saveChatSession,
} from '../../src/pages/AIChat/chatHelpers.ts';

function createMemoryStorage() {
    const map = new Map();
    return {
        get length() {
            return map.size;
        },
        key(index) {
            return Array.from(map.keys())[index] ?? null;
        },
        getItem(k) {
            return map.has(k) ? map.get(k) : null;
        },
        setItem(k, v) {
            map.set(k, String(v));
        },
        removeItem(k) {
            map.delete(k);
        },
    };
}

test('#61 buildChatRequestPayload wires use_rag & rag_top_k and omits unsupported keys', () => {
    const concise = buildChatRequestPayload({
        message: 'Summarize invoice',
        sessionId: 'sess-1',
        useRag: true,
        detailedMode: false,
    });
    assert.deepEqual(concise, {
        message: 'Summarize invoice',
        session_id: 'sess-1',
        use_rag: true,
        rag_top_k: 3,
        document_id: null,
    });
    assert.equal('temperature' in concise, false);
    assert.equal('max_tokens' in concise, false);
    assert.equal('detailed' in concise, false);

    const detailed = buildChatRequestPayload({
        message: 'Deep dive',
        sessionId: 'sess-1',
        useRag: false,
        detailedMode: true,
        truncateHistoryTo: 2,
    });
    assert.deepEqual(detailed, {
        message: 'Deep dive',
        session_id: 'sess-1',
        use_rag: false,
        rag_top_k: 8,
        document_id: null,
        truncate_history_to: 2,
    });
});

test('#61 deriveModelDisplay avoids hardcoded model and reflects live health & response model', () => {
    const initialOk = deriveModelDisplay(null, { status: 'ok' });
    assert.notEqual(initialOk.label, 'llama3.2:3b');
    assert.equal(initialOk.isDegraded, false);

    const degraded = deriveModelDisplay(null, { status: 'degraded', detail: 'Ollama unreachable' });
    assert.equal(degraded.isDegraded, true);
    assert.match(degraded.label, /unavailable|degraded/i);

    const downloading = deriveModelDisplay(null, { status: 'starting', detail: 'Downloading' });
    assert.equal(downloading.label, 'Model downloading');

    const live = deriveModelDisplay('qwen2.5:7b', { status: 'ok' });
    assert.equal(live.label, 'qwen2.5:7b');
    assert.equal(live.isDegraded, false);
});

test('#63 prepareRegenerate truncates trailing UI turns and counts non-welcome messages before turn', () => {
    const messages = [
        { id: 'welcome', role: 'assistant', content: 'Welcome', timestamp: new Date(1) },
        { id: 'u1', role: 'user', content: 'First question', timestamp: new Date(2) },
        { id: 'a1', role: 'assistant', content: 'First answer', timestamp: new Date(3) },
        { id: 'u2', role: 'user', content: 'Second question', timestamp: new Date(4) },
        { id: 'a2', role: 'assistant', content: 'Second answer', timestamp: new Date(5) },
    ];

    const regenFirst = prepareRegenerate(messages, 'a1');
    assert.ok(regenFirst);
    assert.equal(regenFirst.userMessage.id, 'u1');
    assert.equal(regenFirst.truncateHistoryTo, 0);
    assert.equal(regenFirst.nextMessages.length, 3);
    assert.equal(regenFirst.nextMessages[2].isLoading, true);
    assert.equal(regenFirst.nextMessages[2].content, '');

    const regenSecond = prepareRegenerate(messages, 'a2');
    assert.ok(regenSecond);
    assert.equal(regenSecond.userMessage.id, 'u2');
    assert.equal(regenSecond.truncateHistoryTo, 2);
    assert.equal(regenSecond.nextMessages.length, 5);
});

test('#87 stored conversations are kept per user and clear cleanly', () => {
    const storage = createMemoryStorage();
    saveChatSession(storage, 'user-1', {
        sessionId: 'sess-u1',
        messages: [
            { id: 'u1', role: 'user', content: 'Hi', timestamp: new Date('2026-01-01T00:00:00Z') },
            { id: 'a1', role: 'assistant', content: '', timestamp: new Date('2026-01-01T00:00:01Z'), isLoading: true },
        ],
    });
    saveChatSession(storage, 'user-2', {
        sessionId: 'sess-u2',
        messages: [
            { id: 'u9', role: 'user', content: 'Other user', timestamp: new Date('2026-01-01T00:00:02Z') },
        ],
    });

    assert.notEqual(getChatSessionKey('user-1'), getChatSessionKey('user-2'));

    const loaded1 = loadChatSession(storage, 'user-1');
    assert.ok(loaded1);
    assert.equal(loaded1.sessionId, 'sess-u1');
    // Leaving mid-answer keeps the question, as a turn that can be asked again.
    assert.equal(loaded1.messages.length, 2);
    assert.equal(loaded1.messages[1].isLoading, false);
    assert.ok(loaded1.messages[1].error);
    assert.equal(countStoredMessages(loaded1.messages), 0);
    assert.equal(prepareRegenerate(loaded1.messages, 'a1').userMessage.content, 'Hi');
    assert.ok(loaded1.messages[0].timestamp instanceof Date);

    clearChatSession(storage, 'user-1');
    assert.equal(loadChatSession(storage, 'user-1'), null);
    assert.ok(loadChatSession(storage, 'user-2'));

    clearAllChatSessions(storage);
    assert.equal(loadChatSession(storage, 'user-2'), null);
});

test('an answer cut off at the length limit is marked, and regenerating clears the mark', () => {
    const reply = { message: 'The total is', grounded: true, embeddings_are_real: false };
    const cutOff = answerFields({ ...reply, answer_truncated: true });
    assert.deepEqual(cutOff, {
        content: 'The total is',
        grounded: true,
        embeddingsAreReal: false,
        truncated: true,
    });
    // An older server does not send the field.
    assert.equal(answerFields(reply).truncated, false);
    assert.equal(answerFields({ ...reply, answer_truncated: false }).truncated, false);

    const asked = [
        { id: 'u1', role: 'user', content: 'Total?', timestamp: new Date(1) },
        { id: 'a1', role: 'assistant', timestamp: new Date(2), ...cutOff },
    ];
    assert.equal(prepareRegenerate(asked, 'a1').nextMessages[1].truncated, undefined);
});

test('an answer given without searching makes no claim about the documents', () => {
    const reply = { message: 'Hello', grounded: false, embeddings_are_real: false };
    const chatted = answerFields(reply, { searched: false });
    assert.equal(chatted.content, 'Hello');
    assert.equal(chatted.grounded, undefined);
    assert.equal(chatted.embeddingsAreReal, undefined);
    assert.equal(answerFields(reply, { searched: true }).grounded, false);
});

test('signing in removes the conversations of everyone else, not your own', () => {
    const storage = createMemoryStorage();
    storage.setItem('unrelated', 'kept');
    for (const user of ['user-1', 'user-2', 'user-3']) {
        saveChatSession(storage, user, {
            sessionId: `sess-${user}`,
            messages: [{ id: 'u1', role: 'user', content: 'Hi', timestamp: new Date() }],
        });
    }

    clearAllChatSessions(storage, 'user-2');
    assert.equal(loadChatSession(storage, 'user-1'), null);
    assert.equal(loadChatSession(storage, 'user-3'), null);
    assert.equal(loadChatSession(storage, 'user-2').sessionId, 'sess-user-2');
    assert.equal(storage.getItem('unrelated'), 'kept');
});

/** [question, answer, extra answer fields] tuples as the page would hold them. */
function transcript(...turns) {
    return [
        { id: 'welcome', role: 'assistant', content: 'Welcome' },
        ...turns.flatMap(([question, answer, extra], i) => [
            { id: `u${i + 1}`, role: 'user', content: question },
            { id: `a${i + 1}`, role: 'assistant', content: answer, ...extra },
        ]),
    ];
}

test('#63 failed turns do not inflate the history the server is told to keep', () => {
    const messages = transcript(
        ['Q1', 'A1'],
        ['blocked', 'Input validation failed', { error: 'Input validation failed' }],
        ['Q3', 'A3'],
        ['Q4', '', { isLoading: true }],
    );
    assert.equal(countStoredMessages(messages), 4);
    // The server holds [Q1, A1, Q3, A3]; regenerating A3 must drop the last two.
    assert.equal(prepareRegenerate(messages, 'a3').truncateHistoryTo, 2);
    assert.equal(prepareRegenerate(messages, 'a2').truncateHistoryTo, 2);
});

test('#87 answers the server lost in a restart are found and no longer counted', () => {
    const messages = transcript(['Q1', 'A1'], ['Q2', 'A2'], ['bad', 'x', { error: 'x' }]);

    assert.equal(findForgottenAnswerIds(messages, [
        { role: 'user', content: 'Q1' },
        { role: 'assistant', content: 'A1' },
        { role: 'user', content: 'Q2' },
        { role: 'assistant', content: 'A2' },
    ]).size, 0);
    assert.deepEqual(findForgottenAnswerIds(messages, []), new Set(['a1', 'a2']));
    assert.deepEqual(
        [...findForgottenAnswerIds(messages, [
            { role: 'user', content: 'Q2' },
            { role: 'assistant', content: 'A2' },
        ])],
        ['a1'],
    );

    // The same words twice on screen but once on the server: the older one is gone.
    const repeated = transcript(['Q1', 'No model'], ['Q2', 'No model']);
    assert.deepEqual(
        [...findForgottenAnswerIds(repeated, [{ role: 'assistant', content: 'No model' }])],
        ['a1'],
    );

    // A failed regenerate leaves the server one turn short: the newest is gone.
    const cutShort = transcript(['Q1', 'No model'], ['Q2', 'B'], ['Q3', 'No model']);
    assert.deepEqual(
        [...findForgottenAnswerIds(cutShort, [
            { role: 'user', content: 'Q1' },
            { role: 'assistant', content: 'No model' },
            { role: 'user', content: 'Q2' },
            { role: 'assistant', content: 'B' },
            { role: 'user', content: 'Q3' },
        ])],
        ['a3'],
    );

    const marked = messages.map((m) => (m.id === 'a1' ? { ...m, forgotten: true } : m));
    assert.equal(countStoredMessages(marked), 2);

    // Asking again stores the answer afresh, so the mark must go.
    const regenerated = prepareRegenerate(marked, 'a1');
    assert.equal(regenerated.truncateHistoryTo, 0);
    assert.equal(regenerated.nextMessages.at(-1).forgotten, undefined);
});
