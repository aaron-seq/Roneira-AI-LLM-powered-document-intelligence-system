import { isNotFound } from '../utils/errors.ts';
import { apiClient } from './client.ts';

/** Every document has a name; this is for a reply that lacks it. Never show an id. */
export const UNNAMED_DOCUMENT = 'Unnamed document';

/**
 * Send one file and return the new document's id.
 *
 * There is no time limit: a large scan on a slow line can take many minutes, and
 * the progress shows that it is moving.
 */
export async function uploadDocument(
    file: File,
    onProgress: (percent: number) => void,
): Promise<string> {
    const form = new FormData();
    form.append('file', file);
    const response = await apiClient.post<{ document_id: string }>('/documents/upload', form, {
        timeout: 0,
        headers: { 'Content-Type': 'multipart/form-data' },
        onUploadProgress: ({ loaded, total }) => {
            if (total) onProgress(Math.round((loaded * 100) / total));
        },
    });
    return response.data.document_id;
}

/** Delete a document. One that someone else deleted first is just as gone. */
export async function deleteDocument(documentId: string): Promise<{ alreadyGone: boolean }> {
    try {
        await apiClient.delete(`/documents/${documentId}`);
        return { alreadyGone: false };
    } catch (error) {
        if (isNotFound(error)) return { alreadyGone: true };
        throw error;
    }
}
