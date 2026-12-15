import assert from 'node:assert/strict';
import test from 'node:test';
import {
    buildDocumentChatPayload,
    formatComparisonPageLabel,
    getPiiNoticeState,
} from '../../src/pages/DocumentViewer/viewerHelpers.ts';

test('formatComparisonPageLabel displays both left_page and right_page cleanly', () => {
    assert.equal(formatComparisonPageLabel(2, 4), ' — left p. 2, right p. 4');
    assert.equal(formatComparisonPageLabel(3, 3), ' — page 3');
    assert.equal(formatComparisonPageLabel(null, 5), ' — right p. 5');
    assert.equal(formatComparisonPageLabel(2, null), ' — left p. 2');
    assert.equal(formatComparisonPageLabel(null, null), '');
});

test('getPiiNoticeState gates warning on confident > 0 and shows info for low-confidence hits', () => {
    assert.deepEqual(getPiiNoticeState(null), { kind: 'none', message: '' });
    assert.deepEqual(getPiiNoticeState({ found: 0, confident: 0, by_type: {} }), {
        kind: 'none',
        message: '',
    });

    const lowConfidence = getPiiNoticeState({
        found: 2,
        confident: 0,
        by_type: { SSN: 2 },
    });
    assert.equal(lowConfidence.kind, 'info');
    assert.match(lowConfidence.message, /not redacted/i);

    const highConfidence = getPiiNoticeState({
        found: 3,
        confident: 2,
        by_type: { EMAIL: 2, SSN: 1 },
    });
    assert.equal(highConfidence.kind, 'warning');
    assert.match(highConfidence.message, /2 x email/i);
    assert.match(highConfidence.message, /not redacted/i);
});

test('buildDocumentChatPayload uses doc-<id> session and omits dead keys', () => {
    const payload = buildDocumentChatPayload({
        question: 'What is the total?',
        documentId: 'doc-42',
    });
    assert.deepEqual(payload, {
        message: 'What is the total?',
        session_id: 'doc-doc-42',
        use_rag: true,
        rag_top_k: 3,
        document_id: 'doc-42',
    });
    assert.equal('detailed' in payload, false);
    assert.equal('max_tokens' in payload, false);
});
