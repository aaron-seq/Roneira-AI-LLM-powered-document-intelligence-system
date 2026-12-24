// @vitest-environment jsdom
import { fireEvent, screen, waitFor, within } from '@testing-library/react';
import { expect, test, vi } from 'vitest';
import { contrastRatio } from '@/styles/palette';
import { type ApiRequest, fail, later, openApp, passTime, serve, user } from './app';

interface ChatRequest {
    message: string;
    session_id: string;
    use_rag: boolean;
    rag_top_k: number;
    truncate_history_to: number;
}

const SOURCE = {
    chunk_id: 'c1',
    document_id: 'd1',
    filename: 'lease.pdf',
    page_number: 4,
    score: 0.9,
    content_preview: 'The lease ends on 4 March.',
};

/** A server that remembers conversations until `restart`, as the real one does. */
function chatServer(answers: Parameters<typeof serve>[0] = {}) {
    let history: Array<{ role: string; content: string }> = [];
    const server = serve({
        'POST /chat': ({ body }: ApiRequest) => {
            const { message, truncate_history_to } = body as ChatRequest;
            history = history.slice(0, truncate_history_to);
            const answer = `Answer ${history.length / 2 + 1} to: ${message}`;
            history.push({ role: 'user', content: message });
            history.push({ role: 'assistant', content: answer });
            return {
                message: answer,
                grounded: true,
                embeddings_are_real: true,
                sources: [SOURCE],
            };
        },
        'GET /memory/*': () => ({ messages: history }),
        'DELETE /memory/*': {},
        'POST /feedback': {},
        ...answers,
    });
    return {
        ...server,
        questions: () => server.to('POST', '/chat').map((request) => request.body as ChatRequest),
        restart: () => {
            history = [];
        },
    };
}

const questionBox = () => screen.findByPlaceholderText('Ask about your documents...');

async function ask(question: string) {
    await user.click(await questionBox());
    await user.paste(question);
    await user.keyboard('{Enter}');
}

test('the search switch and the detail setting decide what is asked of the server', async () => {
    const server = chatServer();
    openApp('/chat');
    await ask('First?');
    await screen.findByText('Answer 1 to: First?');

    await user.click(screen.getByLabelText('Chat settings'));
    await user.click(await screen.findByLabelText('Enable RAG'));
    await user.click(screen.getByLabelText('Detailed context (up to 8 passages instead of 3)'));
    await user.click(screen.getByText('Close'));
    await waitFor(() => expect(screen.queryByText('Chat Settings')).toBeNull());
    await ask('Second?');
    await screen.findByText('Answer 2 to: Second?');

    expect(server.questions().map((sent) => [sent.use_rag, sent.rag_top_k])).toEqual([
        [true, 3],
        [false, 8],
    ]);
});

test('an answer says where it comes from, not that it is right', async () => {
    const replies = [
        { message: 'On 4 March.', grounded: true, sources: [SOURCE] },
        { message: 'Paris.', grounded: false, sources: [] },
    ];
    chatServer({ 'POST /chat': () => replies.shift() });
    openApp('/chat');

    await ask('When does the lease end?');
    await screen.findByText('Written from your documents. Check the cited pages.');
    expect(screen.getByText('lease.pdf')).toBeTruthy();
    expect(screen.getByText('p. 4')).toBeTruthy();

    await ask('What is the capital of France?');
    await screen.findByText('Not supported by your documents');
    expect(screen.queryByText(/grounded|verified/i)).toBeNull();
});

test('writing the first answer again starts the conversation over', async () => {
    const server = chatServer();
    openApp('/chat');
    await ask('First?');
    await screen.findByText('Answer 1 to: First?');

    await user.click(screen.getByLabelText('Regenerate answer'));
    await waitFor(() => expect(server.questions()).toHaveLength(2));

    expect(server.questions()[1]).toMatchObject({ message: 'First?', truncate_history_to: 0 });
    await screen.findByText('Answer 1 to: First?');
});

test('writing an earlier answer again asks before the later ones are removed', async () => {
    const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
    const server = chatServer();
    openApp('/chat');
    await ask('First?');
    await screen.findByText('Answer 1 to: First?');
    await ask('Second?');
    await screen.findByText('Answer 2 to: Second?');

    await user.click(screen.getAllByLabelText('Regenerate answer')[0]);
    expect(confirm).toHaveBeenCalledTimes(1);
    screen.getByText('Answer 2 to: Second?');
    expect(server.questions()).toHaveLength(2);

    await user.click(screen.getAllByLabelText('Regenerate answer')[0]);
    await waitFor(() => expect(server.questions()).toHaveLength(3));
    expect(server.questions()[2]).toMatchObject({ message: 'First?', truncate_history_to: 0 });
    await screen.findByText('Answer 1 to: First?');
    expect(screen.queryByText(/Second\?/)).toBeNull();
});

test('one answer is written at a time', async () => {
    const second = later<object>();
    const replies = [{ message: 'One.' }, second.answer];
    const server = chatServer({ 'POST /chat': () => replies.shift() });
    openApp('/chat');
    await ask('First?');
    await screen.findByText('One.');
    await ask('Second?');
    await screen.findByText('Analyzing documents...');

    const regenerate = screen.getByLabelText('Regenerate answer');
    expect((regenerate as HTMLButtonElement).disabled).toBe(true);
    await ask('Third?');
    expect(server.questions()).toHaveLength(2);

    second.send({ message: 'Two.' });
    await screen.findByText('Two.');
    expect((regenerate as HTMLButtonElement).disabled).toBe(false);
});

test('after a server restart the page says what was forgotten and counts without it', async () => {
    const server = chatServer();
    openApp('/chat');
    await ask('First?');
    await screen.findByText('Answer 1 to: First?');
    await ask('Second?');
    await screen.findByText('Answer 2 to: Second?');

    server.restart();
    await ask('Third?');

    await screen.findByText('Answer 1 to: Third?');
    expect(server.questions().map((sent) => sent.truncate_history_to)).toEqual([0, 2, 0]);
    screen.getByText(/The server no longer has the earlier messages/);
});

test('an answer that was written after you left is there when you return', async () => {
    const finished = later<void>();
    const history: Array<{ role: string; content: string }> = [];
    const server = chatServer({
        'POST /chat': async ({ body }: ApiRequest) => {
            history.push({ role: 'user', content: (body as ChatRequest).message });
            if (history.length === 1) await finished.answer;
            history.push({ role: 'assistant', content: `Answer to: ${history.at(-1)?.content}` });
            return { message: history.at(-1)?.content, grounded: true, sources: [SOURCE] };
        },
        'GET /memory/*': () => ({ messages: history }),
    });
    const leaveAndReturn = async () => {
        fireEvent.click(screen.getByText('Upload'));
        await screen.findByText('Upload Documents');
        fireEvent.click(screen.getByText('Ask'));
        await questionBox();
    };
    openApp('/chat');
    await ask('First?');
    await waitFor(() => expect(history).toHaveLength(1));

    await leaveAndReturn();
    await screen.findByText(/^No answer arrived while this page was open\. Reload it/);

    finished.send();
    await leaveAndReturn();
    await screen.findByText('Answer to: First?');
    screen.getByText(/^The sources and warnings of this answer were not kept/);
    expect(screen.queryByText(/^No answer arrived/)).toBeNull();

    await ask('Second?');
    await screen.findByText('Answer to: Second?');
    expect(server.questions().map((sent) => sent.truncate_history_to)).toEqual([0, 2]);
});

test('the first answer to a question is not taken for the late second one', async () => {
    const replies: unknown[] = [{ message: 'It ends in March.' }, later<object>().answer];
    const history: Array<{ role: string; content: string }> = [];
    const server = chatServer({
        'POST /chat': ({ body }: ApiRequest) => {
            if (history.length === 0) {
                history.push({ role: 'user', content: (body as ChatRequest).message });
                history.push({ role: 'assistant', content: 'It ends in March.' });
            }
            return replies.shift() ?? { message: 'Third answer.' };
        },
        'GET /memory/*': () => ({ messages: history }),
    });
    openApp('/chat');
    await ask('When?');
    await screen.findByText('It ends in March.');
    await ask('When?');
    await waitFor(() => expect(server.questions()).toHaveLength(2));

    fireEvent.click(screen.getByText('Upload'));
    await screen.findByText('Upload Documents');
    fireEvent.click(screen.getByText('Ask'));
    await screen.findByText(/^No answer arrived while this page was open\. Reload it/);
    expect(screen.getAllByText('It ends in March.')).toHaveLength(1);
    expect(screen.queryByText(/The server no longer has/)).toBeNull();

    // Once more is asked, the server drops the turn, so looking again is no use.
    await ask('And who signed?');
    await screen.findByText('Third answer.');
    screen.getByText('No answer arrived while this page was open. Regenerate it to get one.');
    expect(server.questions()[2].truncate_history_to).toBe(2);
});

test('an answer that cannot be written again stays', async () => {
    const replies = [{ message: 'One.' }, fail(503, 'The model is busy.')];
    chatServer({ 'POST /chat': () => replies.shift() });
    openApp('/chat');
    await ask('First?');
    await screen.findByText('One.');

    await user.click(screen.getByLabelText('Regenerate answer'));
    await screen.findByText('The model is busy.');
    screen.getByText('One.');
    expect(screen.queryByText('Analyzing documents...')).toBeNull();
});

test('regenerating counts only what the server still holds', async () => {
    const server = chatServer();
    openApp('/chat');
    await ask('First?');
    await ask('Second?');
    await screen.findByText('Answer 2 to: Second?');

    server.restart();
    await user.click(screen.getAllByLabelText('Regenerate answer')[1]);
    await screen.findByText('Answer 1 to: Second?');
    expect(server.questions().at(-1)?.truncate_history_to).toBe(0);
});

test('you can ask when the history of the server cannot be read', async () => {
    const server = chatServer({ 'GET /memory/*': fail(503, 'Not now.') });
    openApp('/chat');
    await ask('First?');
    await screen.findByText('Answer 1 to: First?');
    await ask('Second?');
    await screen.findByText('Answer 2 to: Second?');
    expect(server.questions().map((sent) => sent.truncate_history_to)).toEqual([0, 2]);
});

test('feedback names the conversation that it is about', async () => {
    const server = chatServer();
    openApp('/chat');
    await ask('First?');
    await user.click(await screen.findByLabelText('Poor response'));
    await screen.findByText(/Thanks for your feedback/);

    const [{ body }] = server.to('POST', '/feedback');
    expect(body).toMatchObject({
        is_positive: false,
        session_id: server.questions()[0].session_id,
    });
    expect((body as { message_id: string }).message_id).toBeTruthy();
});

test('a slow answer still arrives after four minutes', async () => {
    const slow = later<object>();
    chatServer({ 'POST /chat': () => slow.answer });
    openApp('/chat');
    const box = await questionBox();

    vi.useFakeTimers();
    fireEvent.change(box, { target: { value: 'Anything?' } });
    fireEvent.click(screen.getByLabelText('Send message'));
    await passTime(240_000);
    expect(screen.getByText('Analyzing documents...')).toBeTruthy();

    slow.send({ message: 'Worth the wait.' });
    await passTime(0);
    expect(screen.getByText('Worth the wait.')).toBeTruthy();
});

test('a question that fails is not counted as part of the conversation', async () => {
    const replies = [fail(429, 'Too many requests.'), { message: 'Now it works.' }];
    const server = chatServer({ 'POST /chat': () => replies.shift() });
    openApp('/chat');
    await ask('First?');
    expect((await screen.findByRole('alert')).textContent).toContain('Too many requests.');

    await ask('Second?');
    await screen.findByText('Now it works.');
    expect(server.questions()[1].truncate_history_to).toBe(0);
});

test('only documents that can be searched are counted', async () => {
    serve({
        'GET /documents': ({ params }: ApiRequest) => ({
            documents: [],
            total: params.status_filter === 'completed' ? 2 : 5,
        }),
    });
    openApp('/chat');
    await screen.findByText(/^2 documents available/);
});

test('the number of documents is not shown before it is known', async () => {
    const count = later<object>();
    serve({ 'GET /documents': () => count.answer });
    openApp('/chat');
    await questionBox();
    expect(screen.queryByText(/documents? available/)).toBeNull();

    count.send({ documents: [], total: 1 });
    await screen.findByText(/^1 document available/);
});

test('a number of documents that cannot be loaded is not shown as none', async () => {
    serve({ 'GET /documents': fail(503, 'Database unavailable') });
    openApp('/chat');
    await screen.findByText(/^Could not count your documents/);
    expect(screen.queryByText(/documents? available/)).toBeNull();
});

test('a percentage says what it measures, and why the order differs', async () => {
    chatServer({
        'POST /chat': {
            message: 'On 4 March.',
            grounded: true,
            embeddings_are_real: true,
            sources: [
                { ...SOURCE, chunk_id: 'c1', score: 0.62 },
                { ...SOURCE, chunk_id: 'c2', score: 0.71 },
            ],
        },
    });
    openApp('/chat');
    await ask('When does it end?');

    await screen.findByText('62% similar in meaning');
    screen.getByText('71% similar in meaning');
    screen.getByText(/^Matching words count too/);
});

test('a search by words alone claims no similarity of meaning', async () => {
    chatServer({
        'POST /chat': {
            message: 'On 4 March.',
            grounded: true,
            embeddings_are_real: false,
            sources: [SOURCE],
        },
    });
    openApp('/chat');
    await ask('When does it end?');

    await screen.findByText('Sources (1)');
    screen.getByText('Keyword-only search');
    expect(screen.getByRole('log').textContent).not.toMatch(/%|similar|percentages/);
});

test('an answer says how many documents it could not use yet', async () => {
    const waiting = [2, 0, 1];
    chatServer({
        'POST /chat': () => ({
            message: 'Four March.',
            grounded: true,
            embeddings_are_real: true,
            sources: [SOURCE],
            documents_waiting: waiting.shift(),
        }),
    });
    openApp('/chat');
    await ask('When does the lease end?');
    await screen.findByText('2 documents not searched yet');

    await ask('And now?');
    await waitFor(() => expect(screen.getAllByText('Four March.')).toHaveLength(2));
    expect(screen.getAllByText(/not searched yet/)).toHaveLength(1);

    await ask('And with one?');
    await screen.findByText('1 document not searched yet');
});

test('your own words are easy to read in their bubble', async () => {
    chatServer();
    openApp('/chat');
    await ask('Can I read this?');
    const words = await within(screen.getByRole('log')).findByText('Can I read this?');

    const hex = (rgb: string) =>
        '#' +
        rgb
            .match(/\d+/g)!
            .map((part) => Number(part).toString(16).padStart(2, '0'))
            .join('');
    const { color } = getComputedStyle(words);
    const { backgroundColor } = getComputedStyle(words.parentElement!);
    expect(contrastRatio(hex(color), hex(backgroundColor))).toBeGreaterThanOrEqual(4.5);
});

test('an answer can be copied where the browser has no clipboard of its own', async () => {
    chatServer();
    openApp('/chat');
    await ask('First?');
    await screen.findByText('Answer 1 to: First?');

    vi.spyOn(navigator, 'clipboard', 'get').mockReturnValue(undefined as never);
    let copied = '';
    document.execCommand = (command) => {
        const area = document.activeElement as HTMLTextAreaElement;
        copied = area.value.slice(area.selectionStart, area.selectionEnd);
        return command === 'copy';
    };
    const button = screen.getByLabelText('Copy answer');
    button.focus();
    fireEvent.click(button);
    await screen.findByText('Copied to clipboard');
    expect(copied).toBe('Answer 1 to: First?');
    expect(document.activeElement).toBe(button);

    document.execCommand = () => false;
    fireEvent.click(button);
    await screen.findByText('Could not copy. Select the text and copy it yourself.');
});

test('clearing says so once the server has forgotten the conversation', async () => {
    const server = chatServer();
    openApp('/chat');
    await ask('First?');
    await screen.findByText('Answer 1 to: First?');
    await user.click(screen.getByLabelText('Clear chat'));

    await screen.findByText('Conversation cleared');
    const [{ session_id }] = server.questions();
    expect(server.to('DELETE', `/memory/${session_id}`)).toHaveLength(1);
});

test('clearing says what is left when the server refuses', async () => {
    chatServer({ 'DELETE /memory/*': fail(503, 'The service is starting.') });
    openApp('/chat');
    await ask('First?');
    await screen.findByText('Answer 1 to: First?');
    await user.click(screen.getByLabelText('Clear chat'));

    await screen.findByText(/^Cleared on this page, but the server may keep .* starting\.$/);
    expect(screen.queryByText('Conversation cleared')).toBeNull();
    expect(screen.queryByText('Answer 1 to: First?')).toBeNull();
});
