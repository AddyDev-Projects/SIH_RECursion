import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { getSession, login as apiLogin, setAuthToken } from './client';

/**
 * Who is signed in.
 *
 * The token lives in sessionStorage rather than localStorage: it is cleared
 * when the tab closes, which is the right default for a shared machine at a
 * station where the next person to sit down is not the person who signed in.
 *
 * The account shown in the top bar comes from the server, never from a
 * fixture. An interface that displays a plausible officer name nobody is
 * actually signed in as teaches its users to ignore the one place that says
 * who is accountable for a decision.
 */
const SessionContext = createContext({
  officer: null, token: null, loading: true, authRequired: false,
  signIn: async () => {}, signOut: () => {},
});

const KEY = 'caseintel.token';

const read = () => {
  try {
    return sessionStorage.getItem(KEY);
  } catch {
    return null;                    // private mode, or storage disabled
  }
};

const write = (token) => {
  try {
    if (token) sessionStorage.setItem(KEY, token);
    else sessionStorage.removeItem(KEY);
  } catch {
    /* a session that cannot be remembered still works for this tab */
  }
};

export function SessionProvider({ children }) {
  const [token, setToken] = useState(read);
  const [officer, setOfficer] = useState(null);
  const [authRequired, setAuthRequired] = useState(false);
  const [loading, setLoading] = useState(true);

  // Restore on load: a page refresh should not sign an officer out mid-case.
  useEffect(() => {
    let cancelled = false;
    setAuthToken(token);

    getSession()
      .then((status) => {
        if (cancelled) return;
        setAuthRequired(Boolean(status?.auth_required));
        setOfficer(status?.officer ?? null);
        if (!status?.officer && token) {
          // The token was rejected — expired, revoked, or the server restarted
          // without a configured signing secret. Drop it rather than keep
          // sending something that will never work.
          write(null);
          setToken(null);
          setAuthToken(null);
        }
      })
      .catch(() => { if (!cancelled) setOfficer(null); })
      .finally(() => { if (!cancelled) setLoading(false); });

    return () => { cancelled = true; };
  }, [token]);

  const signIn = useCallback(async (badge, password) => {
    const body = await apiLogin(badge, password);
    write(body.token);
    setAuthToken(body.token);
    setToken(body.token);
    setOfficer(body.officer);
    return body.officer;
  }, []);

  const signOut = useCallback(() => {
    write(null);
    setAuthToken(null);
    setToken(null);
    setOfficer(null);
  }, []);

  const value = useMemo(
    () => ({ officer, token, loading, authRequired, signIn, signOut }),
    [officer, token, loading, authRequired, signIn, signOut],
  );

  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

export const useSession = () => useContext(SessionContext);
