/**
 * Authentication state for the browser client.
 *
 * This replaces a stub that returned `null` and a ProtectedRoute that
 * hard-coded `isAuthenticated = true`, so the UI behaved as if everyone were
 * signed in while the API — now that it enforces auth — answers 401.
 */
import React, {
    createContext,
    ReactNode,
    useCallback,
    useContext,
    useEffect,
    useMemo,
    useRef,
    useState,
} from 'react';
import toast from 'react-hot-toast';

import { apiClient, UNAUTHORIZED_EVENT } from '../api/client';
import { extractErrorMessage, isUnauthorized, signInErrorMessage } from '../utils/errors';
import { clearAllChatSessions } from '../pages/AIChat/chatHelpers';
import { readSessionChange, signOutOfEveryTab, TOKEN_STORAGE_KEY } from './authHelpers';

export interface User {
    user_id: string;
    username: string;
    roles: string[];
    is_anonymous: boolean;
}

interface AuthContextValue {
    user: User | null;
    isAuthenticated: boolean;
    /** True until any stored token has been checked against the API. */
    isLoading: boolean;
    error: string | null;
    /** Why the stored token could not be checked. The token is kept. */
    sessionError: string | null;
    retrySession: () => void;
    login: (username: string, password: string) => Promise<void>;
    logout: () => void;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

const SESSION_EXPIRED = 'Your session has expired. Please sign in again.';

function safeSessionStorage(): Storage | undefined {
    return typeof window !== 'undefined' ? window.sessionStorage : undefined;
}

export const AuthProvider = ({ children }: { children: ReactNode }) => {
    const [user, setUser] = useState<User | null>(null);
    const [isLoading, setIsLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);
    const [sessionError, setSessionError] = useState<string | null>(null);
    const [sessionCheck, setSessionCheck] = useState(0);

    const retrySession = useCallback(() => setSessionCheck((n) => n + 1), []);

    /**
     * Validate any stored token on mount, and again on retry.
     *
     * A token in localStorage is not proof of a session: it may have expired
     * while the tab was closed, or been signed with a key the server has
     * since rotated. Asking `/auth/me` is the only way to know.
     *
     * Only a 401 means the token is bad, and the listener below handles it.
     * An outage says nothing about the token, so it is kept for a retry.
     */
    useEffect(() => {
        setSessionError(null);
        const token = localStorage.getItem(TOKEN_STORAGE_KEY);
        if (!token) {
            setIsLoading(false);
            return;
        }

        let cancelled = false;
        setIsLoading(true);
        apiClient
            // Far below the client's default: nobody should watch a spinner for
            // two minutes to learn the server is unreachable.
            .get<User>('/auth/me', { timeout: 15000 })
            .then((response) => {
                if (!cancelled) setUser(response.data);
            })
            .catch((err) => {
                if (!cancelled && !isUnauthorized(err)) {
                    setSessionError(extractErrorMessage(err));
                }
            })
            .finally(() => {
                if (!cancelled) setIsLoading(false);
            });

        return () => {
            cancelled = true;
        };
    }, [sessionCheck]);

    /**
     * React cleanly when any non-login API call receives HTTP 401 (expired or
     * revoked JWT) by clearing user state so ProtectedRoute redirects to /login.
     */
    useEffect(() => {
        const handleUnauthorized = () => {
            // Conversations are stored per user, so the same person finds theirs
            // again after signing back in. Signing out clears them.
            localStorage.removeItem(TOKEN_STORAGE_KEY);
            setUser(null);
            setError(SESSION_EXPIRED);
        };

        window.addEventListener(UNAUTHORIZED_EVENT, handleUnauthorized);
        return () => {
            window.removeEventListener(UNAUTHORIZED_EVENT, handleUnauthorized);
        };
    }, []);

    /**
     * Follow what another tab does to the shared token. Requests here would
     * otherwise carry the next person's token under this person's name.
     */
    useEffect(() => {
        const handleStorage = (event: StorageEvent) => {
            const change = readSessionChange(event);
            if (!change) return;
            if (change === 'signed-out') clearAllChatSessions(safeSessionStorage());
            setUser(null);
            setError(change === 'expired' ? SESSION_EXPIRED : null);
            // Waiting for the check keeps the page's address for whoever signed in.
            if (change === 'signed-in') setIsLoading(true);
            retrySession();
        };

        window.addEventListener('storage', handleStorage);
        return () => window.removeEventListener('storage', handleStorage);
    }, [retrySession]);

    // An expired session leaves its conversations for the same person to find.
    // Once someone is signed in, any that belong to others go.
    const lastUserId = useRef<string | null>(null);
    useEffect(() => {
        if (!user) return;
        clearAllChatSessions(safeSessionStorage(), user.user_id);
        // Messages can name the files of the person before.
        if (lastUserId.current && lastUserId.current !== user.user_id) toast.dismiss();
        lastUserId.current = user.user_id;
    }, [user]);

    const login = useCallback(async (username: string, password: string) => {
        setError(null);

        // The token endpoint follows the OAuth2 password flow, so it expects
        // form encoding rather than JSON.
        const form = new URLSearchParams();
        form.append('username', username);
        form.append('password', password);

        try {
            const response = await apiClient.post('/auth/token', form, {
                headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
            });

            localStorage.setItem(TOKEN_STORAGE_KEY, response.data.access_token);
            setSessionError(null);
            setUser({
                user_id: response.data.user_id,
                username: response.data.username ?? username,
                roles: response.data.roles ?? [],
                is_anonymous: false,
            });
        } catch (err) {
            setError(signInErrorMessage(err));
            throw err;
        }
    }, []);

    const logout = useCallback(() => {
        signOutOfEveryTab(localStorage);
        clearAllChatSessions(safeSessionStorage());
        // Messages can name files.
        toast.dismiss();
        setUser(null);
        setError(null);
        setSessionError(null);
    }, []);

    const value = useMemo<AuthContextValue>(
        () => ({
            user,
            isAuthenticated: user !== null,
            isLoading,
            error,
            sessionError,
            retrySession,
            login,
            logout,
        }),
        [user, isLoading, error, sessionError, retrySession, login, logout],
    );

    return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
};

export const useAuth = (): AuthContextValue => {
    const context = useContext(AuthContext);
    if (context === undefined) {
        throw new Error('useAuth must be used within an <AuthProvider>');
    }
    return context;
};
