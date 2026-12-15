import assert from 'node:assert/strict';
import test from 'node:test';
import {
    buildChatRequestPayload,
    clearAllChatSessions,
    clearChatSession,
    deriveModelDisplay,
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

test('#87 sessionStorage persistence isolates users, strips loading, and clears cleanly', () => {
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
    assert.equal(loaded1.messages.length, 1);
    assert.ok(loaded1.messages[0].timestamp instanceof Date);

    clearChatSession(storage, 'user-1');
    assert.equal(loadChatSession(storage, 'user-1'), null);
    assert.ok(loadChatSession(storage, 'user-2'));

    clearAllChatSessions(storage);
    assert.equal(loadChatSession(storage, 'user-2'), null);
});
