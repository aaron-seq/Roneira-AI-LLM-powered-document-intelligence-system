// @vitest-environment jsdom
import { fireEvent, screen, waitFor } from '@testing-library/react';
import { expect, test, vi } from 'vitest';
import { ANN, type ApiRequest, fail, later, openApp, passTime, serve, user } from './app';

const file = (name: string, type = 'text/plain') => new File(['text'], name, { type });

async function drop(...files: File[]) {
    const target = await screen.findByText(/Drag & drop documents here/);
    fireEvent.drop(target, { dataTransfer: { files, types: ['Files'] } });
}

const nameOf = ({ body }: ApiRequest) => ((body as FormData).get('file') as File).name;

/** Accepts every file, and says that all of them are still being read. */
function uploadServer(answers: Parameters<typeof serve>[0] = {}) {
    const server = serve({
        'POST /documents/upload': (request: ApiRequest) => ({ document_id: nameOf(request) }),
        'GET /documents': () => ({
            documents: server
                .to('POST', '/documents/upload')
                .map((sent) => ({ document_id: nameOf(sent), status: 'processing', progress: 40 })),
            total: 0,
        }),
        ...answers,
    });
    return {
        uploaded: () => server.to('POST', '/documents/upload').map(nameOf),
        // The other pages list documents too, but never a hundred.
        polls: () =>
            server.to('GET', '/documents').filter(({ params }) => params.limit === 100).length,
    };
}

test('Retry sends only the file that failed', async () => {
    let failing = true;
    const server = uploadServer({
        'POST /documents/upload': (request: ApiRequest) => {
            if (nameOf(request) === 'b.txt' && failing) return fail(500, 'Disk full.');
            return { document_id: nameOf(request) };
        },
    });
    openApp('/upload');
    await drop(file('a.txt'), file('b.txt'));
    await user.click(await screen.findByText('Upload 2 Files'));
    const retry = await screen.findByText('Retry');
    await drop(file('c.txt'));
    await screen.findByText('c.txt');

    failing = false;
    await user.click(retry);

    await waitFor(() => expect(server.uploaded()).toEqual(['a.txt', 'b.txt', 'b.txt']));
    await screen.findByText('Upload 1 File');
    expect(screen.queryByText('Retry')).toBeNull();
    expect(server.uploaded()).toHaveLength(3);
});

test('files added during an upload wait for their turn', async () => {
    const slow = later<object>();
    const server = uploadServer({ 'POST /documents/upload': () => slow.answer });
    openApp('/upload');
    await drop(file('first.txt'));
    await user.click(await screen.findByText('Upload 1 File'));
    await screen.findByText(/^Uploading/);

    await drop(file('second.txt'));
    await screen.findByText('second.txt');
    expect(screen.queryByLabelText(/^Remove/)).toBeNull();
    slow.send({ document_id: 'first.txt' });

    await screen.findByLabelText('Remove second.txt');
    await user.click(await screen.findByText('Upload 1 File'));
    await waitFor(() => expect(server.uploaded()).toEqual(['first.txt', 'second.txt']));
});

test('a file that you remove is not sent', async () => {
    const server = uploadServer();
    openApp('/upload');
    await drop(file('a.txt'), file('b.txt'));
    await user.click(await screen.findByLabelText('Remove a.txt'));
    await user.click(await screen.findByText('Upload 1 File'));

    await waitFor(() => expect(server.uploaded()).toEqual(['b.txt']));
    expect(screen.queryByText('a.txt')).toBeNull();
});

test('the page says when the server cannot read scans, and why', async () => {
    uploadServer({
        'GET /documents/formats/supported': {
            ocr_available: false,
            ocr_reason: 'Text recognition is not installed.',
        },
    });
    openApp('/upload');
    await screen.findByText(/^Text recognition is not installed\. Scanned/);
});

test('a file that the server cannot read is refused by name', async () => {
    const server = uploadServer({
        'GET /documents/formats/supported': { extensions: ['.pdf', '.txt'] },
    });
    openApp('/upload');
    await screen.findByText(/^Accepted: PDF, TXT/);
    await drop(file('notes.txt'), file('setup.exe', 'application/x-msdownload'));

    const refusal = await screen.findByText(/^setup\.exe: /);
    expect(refusal.closest('[role=alert]')?.textContent).toContain('could not be queued');
    await user.click(screen.getByText('Upload 1 File'));
    await waitFor(() => expect(server.uploaded()).toEqual(['notes.txt']));
});

test.each([
    ['clearing the list', () => screen.getByText('Clear All')],
    ['leaving the page', () => screen.getByText('Ask')],
])('the page asks for progress until %s', async (_, button) => {
    const server = uploadServer();
    openApp('/upload');
    await drop(file('a.txt'));
    const upload = await screen.findByText('Upload 1 File');

    vi.useFakeTimers();
    fireEvent.click(upload);
    await passTime(10_000);
    expect(screen.getByText(/^PROCESSING/)).toBeTruthy();
    expect(server.polls()).toBe(3);

    fireEvent.click(button());
    await passTime(60_000);
    expect(server.polls()).toBe(3);
    expect(screen.queryByText('a.txt')).toBeNull();
});

test('files that wait their turn are still sent after you leave the page', async () => {
    const slow = later<object>();
    const server = uploadServer({
        'POST /documents/upload': async (request: ApiRequest) => {
            await slow.answer;
            if (nameOf(request) === 'd.txt') return fail(500, 'Disk full.');
            return { document_id: nameOf(request) };
        },
    });
    openApp('/upload');
    await drop(file('a.txt'), file('b.txt'), file('c.txt'), file('d.txt'));
    await user.click(await screen.findByText('Upload 4 Files'));
    await waitFor(() => expect(server.uploaded()).toHaveLength(2));

    fireEvent.click(screen.getByText('Ask'));
    await screen.findByPlaceholderText('Ask about your documents...');
    await screen.findByText(/^Your files are still being uploaded/);
    vi.useFakeTimers();
    slow.send({});
    await passTime(15_000);

    // Nothing else says what happened, so these stay longer than usual.
    screen.getByText('Uploaded c.txt');
    screen.getByText(/^Failed to upload d\.txt: Disk full/);
    expect(screen.queryByText(/^Your files are still being uploaded/)).toBeNull();
    expect(server.uploaded()).toEqual(['a.txt', 'b.txt', 'c.txt', 'd.txt']);
});

test('signing out during an upload stops the files that were waiting, and says so', async () => {
    const slow = later<object>();
    const server = uploadServer({
        'POST /documents/upload': async (request: ApiRequest) => {
            await slow.answer;
            return { document_id: nameOf(request) };
        },
    });
    openApp('/upload');
    await drop(file('a.txt'), file('b.txt'), file('c.txt'));
    await user.click(await screen.findByText('Upload 3 Files'));
    await waitFor(() => expect(server.uploaded()).toHaveLength(2));

    fireEvent.click(screen.getByLabelText('Sign out'));
    slow.send({});

    await screen.findByText(/^An upload ended because its user was signed out\. 2 of 3 files were uploaded\./);
    expect(server.uploaded()).toEqual(['a.txt', 'b.txt']);
    // Someone else may be at the screen by now.
    expect(document.body.textContent).not.toMatch(/[a-c]\.txt/);
});

test('the next person sends none of your files and does not see their names', async () => {
    const slow = later<object>();
    const server = uploadServer({
        'POST /documents/upload': async (request: ApiRequest) => {
            if (nameOf(request) === 'a.txt') return fail(500, 'Disk full.');
            await slow.answer;
            return { document_id: nameOf(request) };
        },
        'POST /auth/token': { ...ANN, user_id: 'ben', username: 'ben', access_token: 'bens' },
    });
    openApp('/upload');
    await drop(file('a.txt'), file('b.txt'), file('c.txt'), file('d.txt'));
    await user.click(await screen.findByText('Upload 4 Files'));
    await screen.findByText(/^Failed to upload a\.txt/);
    await waitFor(() => expect(server.uploaded()).toHaveLength(3));

    fireEvent.click(screen.getByLabelText('Sign out'));
    const names = () => document.body.textContent?.match(/\b[a-d]\.txt/g);
    await waitFor(() => expect(names()).toBeNull());
    await user.type(await screen.findByLabelText(/Username/), 'ben');
    await user.type(screen.getByLabelText(/Password/), 'secret');
    await user.click(screen.getByRole('button', { name: 'Sign in' }));
    await screen.findByLabelText('Sign out');

    vi.useFakeTimers();
    slow.send({});
    await passTime(2_000);
    expect(server.uploaded()).toEqual(['a.txt', 'b.txt', 'c.txt']);
    screen.getByText(/2 of 4 files were uploaded/);
    expect(names()).toBeNull();
});

test('closing the tab during an upload asks first', async () => {
    const slow = later<object>();
    uploadServer({ 'POST /documents/upload': () => slow.answer });
    const asksBeforeClosing = () =>
        !window.dispatchEvent(new Event('beforeunload', { cancelable: true }));
    openApp('/upload');
    await drop(file('a.txt'));
    expect(asksBeforeClosing()).toBe(false);
    await user.click(await screen.findByText('Upload 1 File'));
    await screen.findByText(/^Uploading/);
    expect(asksBeforeClosing()).toBe(true);

    slow.send({ document_id: 'a.txt' });
    await screen.findByText('Uploaded a.txt');
    await waitFor(() => expect(asksBeforeClosing()).toBe(false));
});

test('the page says which part of a file could not be read', async () => {
    uploadServer({
        'GET /documents': {
            documents: [
                {
                    document_id: 'a.txt',
                    status: 'completed',
                    progress: 100,
                    ocr_skipped_pages: [2],
                    unreadable_characters: 3,
                },
            ],
        },
    });
    openApp('/upload');
    await drop(file('a.txt'));
    await user.click(await screen.findByText('Upload 1 File'));
    await screen.findByText(/Page 2 could not be read/);
    screen.getByText(/3 characters could not be read/);
});

test('a document can be opened once it is ready, and the page stops asking', async () => {
    const server = uploadServer({
        'GET /documents': {
            documents: [{ document_id: 'a.txt', status: 'completed', progress: 100 }],
        },
    });
    openApp('/upload');
    await drop(file('a.txt'));
    const upload = await screen.findByText('Upload 1 File');

    vi.useFakeTimers();
    fireEvent.click(upload);
    await passTime(60_000);

    expect(screen.getByText('View')).toBeTruthy();
    expect(server.polls()).toBe(1);
});

test('a file that cannot be uploaded says why in plain words', async () => {
    const server = uploadServer({
        'GET /documents/formats/supported': {
            extensions: ['.pdf', '.txt'],
            max_file_size_bytes: 2 * 1024 * 1024,
        },
    });
    openApp('/upload');
    await screen.findByText(/PDF, TXT/);

    const large = file('large.txt');
    Object.defineProperty(large, 'size', { value: 3 * 1024 * 1024 });
    await drop(file('setup.exe', 'application/x-msdownload'), large);

    const notice = await screen.findByRole('alert');
    expect(notice.textContent).toContain(
        'setup.exe: this file type is not supported. Use PDF, TXT.',
    );
    expect(notice.textContent).toContain('large.txt: the file is larger than 2 MB.');
    expect(document.body.textContent).not.toMatch(/application\/|bytes/);
    await screen.findByText('2 files cannot be uploaded.');
    expect(server.uploaded()).toEqual([]);
});
