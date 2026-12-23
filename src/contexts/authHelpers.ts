export const TOKEN_STORAGE_KEY = 'token';

/** The part of a browser `storage` event that says what another tab changed. */
interface StorageChange {
    key: string | null;
    oldValue: string | null;
    newValue: string | null;
}

/**
 * Forget the token here and in every other open tab.
 *
 * The token is emptied before it is removed, so other tabs can tell signing out
 * from a session that expired. Only signing out clears conversations.
 */
export function signOutOfEveryTab(storage: Pick<Storage, 'setItem' | 'removeItem'>): void {
    storage.setItem(TOKEN_STORAGE_KEY, '');
    storage.removeItem(TOKEN_STORAGE_KEY);
}

/** What another tab did to the session, or null if the event says nothing about it. */
export function readSessionChange(
    event: StorageChange,
): 'signed-in' | 'signed-out' | 'expired' | null {
    if (event.key === null) return 'signed-out'; // All site data was cleared.
    if (event.key !== TOKEN_STORAGE_KEY) return null;
    if (event.newValue) return 'signed-in';
    if (event.newValue === '') return 'signed-out';
    return event.oldValue ? 'expired' : null;
}
