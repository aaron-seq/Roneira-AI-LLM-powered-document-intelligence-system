/** Every status the server sends: `DocumentStatus` in backend/core/models.py. */
export type DocumentStatus = 'queued' | 'processing' | 'completed' | 'failed';

/**
 * Whether it is worth asking for the document again.
 *
 * A status this app does not know counts as finished, so no page asks for ever.
 */
export function isInProgress(status?: DocumentStatus): boolean {
    return status === 'queued' || status === 'processing';
}
